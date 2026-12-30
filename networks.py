"""정책망에 넣기 전에 관측을 바꾸는 층."""

import maple_sim
import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from memory import ObjectView, object_slots


class NearZoom(BaseFeaturesExtractor):
    """관측에 `tanh(배율 × 관측)`을 이어 붙인다.

    거리는 맵 폭(1792px)으로 나눈 값이라, 피할 때 중요한 0~200px 차이가 0~0.1로 들어온다.
    원래 값은 그대로 두고 0 근처를 확대한 값을 함께 준다.
    """

    def __init__(self, space: spaces.Box, zoom: float = 10.0) -> None:
        super().__init__(space, 2 * space.shape[0])
        self.zoom = zoom

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.cat([obs, torch.tanh(self.zoom * obs)], dim=1)


class ObjectSummary(BaseFeaturesExtractor):
    """실, 공격 범위, 소환수, 투사체, 안개를 얇은 트랜스포머로 요약해 관측 뒤에 붙인다."""

    def __init__(self, space: spaces.Box, size: int = 64, layers: int = 1) -> None:
        super().__init__(space, space.shape[0] + size)
        slots = object_slots(maple_sim.obs_layout())
        self.view = ObjectView(space.shape[0], size, layers, slots)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.cat([obs, self.view(obs)], 1)


class PictureSummary(BaseFeaturesExtractor):
    """앞으로 2초의 실, 공격 범위, 안개를 (시간 8칸 × 자리 65칸) 그림으로 그려 CNN으로 요약해 관측 뒤에 붙인다.

    자리는 플레이어를 가운데 두고 28px 간격이다. 그림에는 관측에 이미 있는 것만 그린다.
    """

    CELLS, TIMES = 65, 8

    def __init__(self, space: spaces.Box, size: int = 64) -> None:
        super().__init__(space, space.shape[0] + size)
        slots = object_slots(maple_sim.obs_layout())
        for kind in ("threads", "zones", "mists"):
            self.register_buffer(f"at_{kind}", torch.tensor(slots[kind]), persistent=False)
        places = (torch.arange(self.CELLS) - self.CELLS // 2) * 28.0 / 1792
        self.register_buffer("place", places, persistent=False)
        self.register_buffer("when", torch.arange(self.TIMES) / self.TIMES, persistent=False)
        self.see = nn.Sequential(
            nn.Conv2d(3, 16, (3, 5), padding=(1, 2)),
            nn.ReLU(),
            nn.Conv2d(16, 32, (3, 5), stride=2, padding=(1, 2)),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 2 * 17, size),
            nn.Tanh(),
        )

    def paint(self, obs: torch.Tensor) -> torch.Tensor:
        def draw(there, left, right, at):  # (판, 물체) → (판, 시간, 자리)
            wide = (self.place >= left[..., None]) & (self.place <= right[..., None])
            step = (at.clamp(0, 1) * self.TIMES).long().clamp(max=self.TIMES - 1)
            now = step[..., None] == torch.arange(self.TIMES, device=obs.device)
            return ((there > 0)[..., None, None] & now[..., None] & wide[..., None, :]).any(1)

        t, z, m = (obs[:, getattr(self, f"at_{k}")] for k in ("threads", "zones", "mists"))
        body, thread, mist = 20 / 1792, 26 / 1792, 138 / 1792  # 몸의 반 폭을 더한 반 폭
        return torch.stack(
            [
                draw(t[..., 0], t[..., 1] - thread, t[..., 1] + thread, t[..., 3] * 0.66),
                draw(z[..., 0], z[..., 1] - body, z[..., 2] + body, z[..., 5]),
                draw(m[..., 0], m[..., 1] - mist, m[..., 1] + mist, m[..., 3]),
            ],
            1,
        ).float()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            picture = self.paint(obs)
        return torch.cat([obs, self.see(picture)], 1)


SUMMARIES = {"objects": ObjectSummary, "picture": PictureSummary}


def policy_kwargs(
    net: list[int],
    zoom: float | None = None,
    value_net: list[int] | None = None,
    summary: str | None = None,
) -> dict:
    """정책망과 가치망의 은닉층 크기, 관측 확대, 요약하는 층을 Stable-Baselines3 형식으로 만든다."""
    kwargs: dict = {"net_arch": {"pi": list(net), "vf": list(value_net or net)}}
    if summary:  # 은닉층처럼 요약하는 층도 정책과 가치에 따로 둔다
        kwargs |= {
            "features_extractor_class": SUMMARIES[summary],
            "share_features_extractor": False,
        }
    if zoom:
        kwargs |= {
            "features_extractor_class": NearZoom,
            "features_extractor_kwargs": {"zoom": zoom},
        }
    return kwargs
