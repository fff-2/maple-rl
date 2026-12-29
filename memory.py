"""기억이 있는 정책(GRU)과 그것을 학습하는 MaskablePPO. 콜백, 기록, 저장은 Stable-Baselines3의 것을 그대로 쓴다."""

from __future__ import annotations

import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor
from torch import nn


class MemoryPolicy(MaskableActorCriticPolicy):
    """관측을 요약하고(Tanh), GRU로 지난 일을 기억한 뒤, 요약과 기억을 함께 보고 행동과 가치를 정한다."""

    def __init__(self, *args, memory: int = 256, **kwargs) -> None:
        self.memory = memory
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self) -> dict:
        return {**super()._get_constructor_parameters(), "memory": self.memory}

    def _build_mlp_extractor(self) -> None:
        size = self.memory
        self.look = nn.Sequential(nn.Linear(self.features_dim, size), nn.Tanh())
        self.gru = nn.GRU(size, size)
        nn.init.orthogonal_(self.look[0].weight, np.sqrt(2))
        for name, p in self.gru.named_parameters():
            nn.init.zeros_(p) if "bias" in name else nn.init.orthogonal_(p)
        self.mlp_extractor = MlpExtractor(
            2 * size, net_arch=self.net_arch, activation_fn=self.activation_fn, device=self.device
        )

    def blank(self, n: int) -> torch.Tensor:
        return torch.zeros(1, n, self.memory, device=self.device)

    def unroll(self, obs, state, starts):
        """`obs`는 (시간, 전투, 관측). 새 전투가 시작되는 시점(`starts`)마다 기억을 비운다."""
        seen = self.look(obs)
        # 새 전투가 없는 구간은 한 번에 계산한다
        cuts = [0, *(torch.where(starts[1:].any(1))[0] + 1).tolist(), len(obs)]
        parts = []
        for a, b in itertools.pairwise(cuts):
            state = state * (~starts[a])[None, :, None]
            out, state = self.gru(seen[a:b], state)
            parts.append(out)
        both = torch.cat([seen, torch.cat(parts)], -1)
        pi, vf = self.mlp_extractor(both)
        return self.action_net(pi), self.value_net(vf).squeeze(-1), state


def log_probs(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.masked_fill(~masks, -1e8), -1)


class MemoryPPO(MaskablePPO):
    """`batch_size`는 스텝 수다. 순서가 있어야 하므로 전투 단위로 나눠 `n_steps`씩 이어서 배운다."""

    def _setup_model(self) -> None:
        super()._setup_model()
        if self.batch_size % self.n_steps:
            raise ValueError("batch_size는 n_steps의 배수여야 한다")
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
    """평가용. 전투마다 기억을 이어 간다. 끝난 전투의 다음 판은 세지 않으므로 기억을 비우지 않는다."""
    policy, state = model.policy, None
    size = model.observation_space.shape[0]

    def act(sim, obs, mask):
        nonlocal state
        if state is None:
            policy.set_training_mode(False)
            state = policy.blank(len(obs))
        o = torch.as_tensor(np.ascontiguousarray(obs[:, :size]), device=policy.device)[None]
        m = torch.as_tensor(np.ascontiguousarray(mask), device=policy.device)
        with torch.no_grad():
            starts = torch.zeros(1, len(obs), dtype=torch.bool, device=policy.device)
            logits, _, state = policy.unroll(o, state, starts)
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
