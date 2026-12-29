"""정책망에 넣기 전에 관측을 바꾸는 층."""

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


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


def policy_kwargs(
    net: list[int], zoom: float | None = None, value_net: list[int] | None = None
) -> dict:
    """정책망과 가치망의 은닉층 크기, 관측 확대를 Stable-Baselines3 형식으로 만든다."""
    kwargs: dict = {"net_arch": {"pi": list(net), "vf": list(value_net or net)}}
    if zoom:
        kwargs |= {
            "features_extractor_class": NearZoom,
            "features_extractor_kwargs": {"zoom": zoom},
        }
    return kwargs
