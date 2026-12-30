"""기억이 있는 정책(GRU)과 그것을 학습하는 MaskablePPO. 콜백, 기록, 저장은 Stable-Baselines3의 것을 그대로 쓴다."""

from __future__ import annotations

import copy
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor
from torch import nn

# 물체마다 관측에서 차지하는 자리: 앞쪽 가까운 것, 뒤쪽 나머지, 물체 하나의 칸 수. 첫 칸은 존재 여부다
OBJECTS = {
    "threads": ("threads", "threads_far", 4),
    "zones": ("zones", "zones_far", 6),
    "minions": ("minions_more", None, 13),
    "projectiles": ("projectiles", "projectiles_far", 5),
    "mists": ("mists", "mists_far", 4),
}


def object_slots(layout) -> dict[str, list[list[int]]]:
    """`maple_sim.obs_layout()`에서 물체마다 읽을 칸의 번호를 만든다."""
    at = {name: range(start, start + size) for name, start, size in layout}
    out = {}
    for kind, (near, far, size) in OBJECTS.items():
        cells = [*at[near], *(at[far] if far else [])]
        out[kind] = [cells[i : i + size] for i in range(0, len(cells), size)]
    return out


class ObjectView(nn.Module):
    """실, 공격 범위, 소환수, 투사체, 안개를 하나씩의 대상으로 보는 작은 트랜스포머. 순서가 바뀌어도 결과가 같다."""

    HEADS = 4

    def __init__(self, inputs: int, size: int, layers: int, slots: dict) -> None:
        super().__init__()
        self.kinds = list(slots)
        for kind, cells in slots.items():
            self.register_buffer(f"at_{kind}", torch.tensor(cells), persistent=False)
        # 거리는 맵 폭으로 나눈 값이라 작다. 가까운 차이를 키운 값을 함께 넣는다
        self.embed = nn.ModuleDict({k: nn.Linear(2 * len(c[0]), size) for k, c in slots.items()})
        self.nothing = nn.Parameter(torch.zeros(size))
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                size, self.HEADS, 2 * size, dropout=0.0, batch_first=True, norm_first=True
            )
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(size)
        self.ask = nn.Linear(inputs, size)
        self.pick = nn.MultiheadAttention(size, self.HEADS, batch_first=True)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        flat = obs.reshape(-1, obs.shape[-1])
        n = len(flat)
        tokens = [self.nothing.expand(n, 1, -1)]
        absent = [torch.zeros(n, 1, dtype=torch.bool, device=flat.device)]
        for kind in self.kinds:
            x = flat[:, getattr(self, f"at_{kind}")]
            tokens.append(self.embed[kind](torch.cat([x, torch.tanh(10 * x)], -1)))
            absent.append(x[..., 0] == 0)
        x, absent = torch.cat(tokens, 1), torch.cat(absent, 1)
        for block in self.blocks:
            x = block(x, src_key_padding_mask=absent)
        x = self.norm(x)
        seen = self.pick(self.ask(flat)[:, None], x, x, key_padding_mask=absent, need_weights=False)
        return seen[0][:, 0].reshape(*obs.shape[:-1], -1)


class MemoryPolicy(MaskableActorCriticPolicy):
    """관측을 요약하고(Tanh), GRU로 지난 일을 기억한 뒤, 요약과 기억을 함께 보고 행동과 가치를 정한다.

    `apart`면 기억이 정책과 가치에 하나씩 따로 있고, 은닉층은 요약 대신 관측 그대로와 기억을 받는다.
    보통의 정책에 기억만 더한 모양이라, 기억이 쓸모 있는지 공정하게 견줄 수 있다.
    """

    def __init__(
        self,
        *args,
        memory: int = 256,
        objects: dict | None = None,
        apart: bool = False,
        **kwargs,
    ) -> None:
        self.memory, self.objects, self.apart = memory, objects, apart
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self) -> dict:
        mine = {"memory": self.memory, "objects": self.objects, "apart": self.apart}
        return {**super()._get_constructor_parameters(), **mine}

    def _build_mlp_extractor(self) -> None:
        size = self.memory
        self.view = ObjectView(self.features_dim, **self.objects) if self.objects else None
        inputs = self.features_dim + (self.objects["size"] if self.objects else 0)
        self.look = nn.Sequential(nn.Linear(inputs, size), nn.Tanh())
        self.gru = nn.GRU(size, size)
        nn.init.orthogonal_(self.look[0].weight, np.sqrt(2))
        for name, p in self.gru.named_parameters():
            nn.init.zeros_(p) if "bias" in name else nn.init.orthogonal_(p)
        if self.apart:
            self.look_value, self.gru_value = copy.deepcopy(self.look), copy.deepcopy(self.gru)
        self.mlp_extractor = MlpExtractor(
            inputs + size if self.apart else 2 * size,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
        )

    def blank(self, n: int) -> torch.Tensor:
        return torch.zeros(1, n, (1 + self.apart) * self.memory, device=self.device)

    def unroll(self, obs, state, starts):
        """`obs`는 (시간, 전투, 관측). 새 전투가 시작되는 시점(`starts`)마다 기억을 비운다."""
        inputs = obs if self.view is None else torch.cat([obs, self.view(obs)], -1)
        if self.apart:
            mine, other = state.split(self.memory, -1)
            pi, mine = self.remember(self.gru, self.look(inputs), mine, starts)
            vf, other = self.remember(self.gru_value, self.look_value(inputs), other, starts)
            pi = self.mlp_extractor.forward_actor(torch.cat([inputs, pi], -1))
            vf = self.mlp_extractor.forward_critic(torch.cat([inputs, vf], -1))
            state = torch.cat([mine, other], -1)
        else:
            seen = self.look(inputs)
            out, state = self.remember(self.gru, seen, state, starts)
            pi, vf = self.mlp_extractor(torch.cat([seen, out], -1))
        return self.action_net(pi), self.value_net(vf).squeeze(-1), state

    @staticmethod
    def remember(gru, seen, state, starts):
        """기억을 이어 가며 읽는다. 새 전투에서 시작하는 토막들을 나란히 놓고 한 번에 계산한다."""
        steps, n = seen.shape[:2]
        state = state * (~starts[0])[None, :, None]
        if not starts[1:].any():
            return gru(seen, state)
        first = starts.clone()
        first[0] = True
        first = first.T.flatten()  # 전투마다 시간 순서로 늘어놓는다
        piece = first.cumsum(0) - 1
        begin = first.nonzero()[:, 0]
        at = torch.arange(steps * n, device=seen.device) - begin[piece]
        rows = seen.new_zeros(int(at.max()) + 1, len(begin), seen.shape[2])
        rows[at, piece] = seen.transpose(0, 1).flatten(0, 1)
        blank = state.new_zeros(1, len(begin), state.shape[2])
        blank = blank.index_copy(1, piece[::steps], state)
        out = gru(rows, blank)[0][at, piece].unflatten(0, (n, steps)).transpose(0, 1)
        return out, out[-1:].contiguous()  # 한 층이라 마지막 출력이 곧 기억이다


def log_probs(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.masked_fill(~masks, -1e8), -1)


class MemoryPPO(MaskablePPO):
    """`batch_size`는 스텝 수다. 순서가 있어야 하므로 전투 단위로 나눠 `n_steps`씩 이어서 배운다."""

    def _setup_model(self) -> None:
        super()._setup_model()
        if self.batch_size % self.n_steps:
            raise ValueError("batch_size는 n_steps의 배수여야 한다")
        if self.target_kl is not None or self.clip_range_vf is not None:
            raise ValueError("target_kl과 clip_range_vf는 지원하지 않는다")
        self.state = None

    def collect_rollouts(
        self, env, callback, rollout_buffer, n_rollout_steps, use_masking=True
    ) -> bool:
        policy, n = self.policy, env.num_envs
        policy.set_training_mode(False)
        if self.state is None or self.state.shape[1] != n:
            self.state = policy.blank(n)

        def room(*shape, dtype=torch.float32):
            return torch.zeros(n_rollout_steps, n, *shape, dtype=dtype, device=self.device)

        d = {
            "obs": room(self.observation_space.shape[0]),
            "masks": room(self.action_space.n, dtype=torch.bool),
            "starts": room(dtype=torch.bool),
            "actions": room(dtype=torch.int64),
            "logp": room(),
            "values": room(),
            "rewards": room(),
        }
        first = self.state
        callback.on_rollout_start()
        for t in range(n_rollout_steps):
            d["obs"][t] = torch.as_tensor(self._last_obs, device=self.device)
            d["masks"][t] = torch.as_tensor(
                np.stack(env.env_method("action_masks")), device=self.device
            )
            d["starts"][t] = torch.as_tensor(
                self._last_episode_starts, dtype=torch.bool, device=self.device
            )
            with torch.no_grad():
                logits, value, self.state = policy.unroll(
                    d["obs"][t : t + 1], self.state, d["starts"][t : t + 1]
                )
                logp = log_probs(logits[0], d["masks"][t])
                action = torch.multinomial(logp.exp(), 1)
            d["actions"][t] = action[:, 0]
            d["logp"][t] = logp.gather(1, action)[:, 0]
            d["values"][t] = value[0]
            new_obs, rewards, dones, infos = env.step(action[:, 0].cpu().numpy())
            if any(i.get("TimeLimit.truncated") for i in infos if i):
                raise NotImplementedError("중간에 끊는 전투(--retry-share)는 지원하지 않는다")
            self.num_timesteps += n
            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)
            d["rewards"][t] = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
            self._last_obs, self._last_episode_starts = new_obs, dones

        ended = torch.as_tensor(self._last_episode_starts, dtype=torch.bool, device=self.device)
        with torch.no_grad():
            obs = torch.as_tensor(new_obs, dtype=torch.float32, device=self.device)[None]
            after = policy.unroll(obs, self.state, ended[None])[1][0]
        d["advantages"] = advantages(
            d["rewards"], d["values"], d["starts"], after, ended, self.gamma, self.gae_lambda
        )
        d["returns"] = d["advantages"] + d["values"]
        self.data, self.first_state = d, first
        callback.update_locals(locals())
        callback.on_rollout_end()
        return True

    def train(self) -> None:
        policy, d = self.policy, self.data
        policy.set_training_mode(True)
        self._update_learning_rate(policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        n = d["obs"].shape[1]
        logs: dict[str, list[torch.Tensor]] = {}
        for _ in range(self.n_epochs):
            for idx in torch.randperm(n, device=self.device).split(self.batch_size // self.n_steps):
                b = {k: v[:, idx] for k, v in d.items()}
                logits, values, _ = policy.unroll(b["obs"], self.first_state[:, idx], b["starts"])
                lp = log_probs(logits, b["masks"])
                logp = lp.gather(2, b["actions"][..., None])[..., 0]
                adv = b["advantages"]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                change = logp - b["logp"]
                ratio = change.exp()
                gain = torch.min(adv * ratio, adv * ratio.clamp(1 - clip, 1 + clip)).mean()
                value_loss = (b["returns"] - values).square().mean()
                entropy = -(lp.exp() * lp.masked_fill(~b["masks"], 0.0)).sum(-1).mean()
                loss = -gain + self.vf_coef * value_loss - self.ent_coef * entropy
                policy.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), self.max_grad_norm)
                policy.optimizer.step()
                with torch.no_grad():
                    for key, v in {
                        "approx_kl": (ratio - 1 - change).mean(),
                        "clip_fraction": ((ratio - 1).abs() > clip).float().mean(),
                        "entropy_loss": -entropy,
                        "policy_gradient_loss": -gain,
                        "value_loss": value_loss,
                    }.items():
                        logs.setdefault(key, []).append(v)
        self._n_updates += self.n_epochs
        for key, v in logs.items():
            self.logger.record(f"train/{key}", torch.stack(v).mean().item())
        left = (d["returns"] - d["values"]).var() / d["returns"].var()
        self.logger.record("train/explained_variance", 1 - left.item())
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "data", "state", "first_state"]


def advantages(rewards, values, starts, after, ended, gamma: float, lam: float) -> torch.Tensor:
    """GAE. `starts[t + 1]`이면 t에서 전투가 끝났으므로 다음 가치를 이어 붙이지 않는다."""
    out = torch.zeros_like(rewards)
    run = torch.zeros_like(after)
    for t in reversed(range(len(rewards))):
        last = t == len(rewards) - 1
        going = (~(ended if last else starts[t + 1])).float()
        following = after if last else values[t + 1]
        delta = rewards[t] + gamma * following * going - values[t]
        run = delta + gamma * lam * going * run
        out[t] = run
    return out


def play(model: MemoryPPO, deterministic: bool = True):
    """전투마다 기억을 이어 간다. `starts`를 주지 않으면 기억을 비우지 않는다(평가는 한 판씩만 센다)."""
    policy, state = model.policy, None
    size = model.observation_space.shape[0]

    def act(sim, obs, mask, starts=None):
        nonlocal state
        if state is None:
            policy.set_training_mode(False)
            state = policy.blank(len(obs))
        o = torch.as_tensor(np.ascontiguousarray(obs[:, :size]), device=policy.device)[None]
        m = torch.as_tensor(np.ascontiguousarray(mask), device=policy.device)
        with torch.no_grad():
            fresh = np.zeros(len(obs), bool) if starts is None else starts
            fresh = torch.as_tensor(fresh, device=policy.device)[None]
            logits, _, state = policy.unroll(o, state, fresh)
            lp = log_probs(logits[0], m)
            a = lp.argmax(1) if deterministic else torch.multinomial(lp.exp(), 1)[:, 0]
        return a.cpu().numpy()

    return act


def load_model(path: str | Path, **kwargs):
    """저장된 모델을 종류에 맞게 연다."""
    with zipfile.ZipFile(path) as z:
        data = json.loads(z.read("data"))
    kind = MemoryPPO if "MemoryPolicy" in str(data["policy_class"]) else MaskablePPO
    return kind.load(path, **kwargs)
