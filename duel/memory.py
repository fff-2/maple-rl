"""기억이 있는 망: 앞단 층 → GRU → 출력. 기억은 경기 동안 이어지고 새 경기에서 지운다.

출력의 입력이 기억보다 넓으면, 앞단의 값을 기억과 나란히 읽는 망이다.
"""

from __future__ import annotations

import torch
from torch import nn

# 이 칸이 있으면 GRU 모델이다
MARK = "pi.gru.weight_ih_l0"


class Recurrent(nn.Module):
    def __init__(self, front: nn.Module, inputs: int, size: int, head: nn.Module) -> None:
        super().__init__()
        self.front, self.gru, self.head = front, nn.GRU(inputs, size), head
        for name, p in self.gru.named_parameters():
            if "bias" in name:
                nn.init.zeros_(p)
            else:
                for gate in p.chunk(3):
                    nn.init.orthogonal_(gate)

    def forward(self, x, h=None, fresh=None) -> tuple[torch.Tensor, torch.Tensor]:
        """x는 [스텝, 행, 칸], h는 첫 스텝 전의 기억 [행, 크기].

        fresh가 참인 스텝은 기억을 지우고 읽는다. 출력과, 스텝마다 읽고 난 뒤의 기억을 돌려준다.
        """
        x = self.front(x)
        steps, rows = x.shape[:2]
        if h is None:
            h = x.new_zeros(rows, self.gru.hidden_size)
        if fresh is not None:
            h = h * ~fresh[0, :, None]
        if steps == 1 or fresh is None or not fresh[1:].any():
            out = self.gru(x, h[None].contiguous())[0]
        else:
            out = self.pieces(x, h, fresh)
        return self.head(beside(x, out, self.head[0].in_features)), out

    def pieces(self, x, h, fresh) -> torch.Tensor:
        """지우는 지점에서 행을 잘라 조각마다 한 줄로 세운다. 그래야 cudnn으로 한 번에 계산한다."""
        cut = fresh.T.clone()
        cut[:, 0] = True
        row, begin = cut.nonzero(as_tuple=True)
        piece = (cut.flatten().cumsum(0) - 1).view_as(cut)
        at = torch.arange(len(x), device=x.device) - begin[piece]
        # 짧은 조각의 뒤는 0으로 채운다. 앞의 계산에는 닿지 않는다
        # 크기가 매번 다르면 그래픽 메모리가 조각나 몇 배로 늘어 64줄 단위로 맞춘다
        count = -(-len(row) // 64) * 64
        lines = x.new_zeros(len(x), count, x.shape[-1]).index_put((at, piece), x.transpose(0, 1))
        start = h.new_zeros(count, h.shape[-1]).index_put((piece[:, 0],), h)
        return self.gru(lines, start[None])[0][at, piece].transpose(0, 1)


def beside(x: torch.Tensor, h: torch.Tensor, width: int) -> torch.Tensor:
    """출력이 읽을 값. 기억만, 또는 앞단의 값과 기억"""
    return torch.cat([x, h], -1) if width > h.shape[-1] else h


def gru_step(x, h, w_x, b_x, w_h, b_h) -> torch.Tensor:
    """모델 여럿의 한 스텝. x와 h는 [모델, 행, 칸]이고 가중치는 [모델, 칸, 3 × 크기]다."""
    reset, keep, new = torch.baddbmm(b_x, x, w_x).chunk(3, -1)
    reset_h, keep_h, new_h = torch.baddbmm(b_h, h, w_h).chunk(3, -1)
    keep = (keep + keep_h).sigmoid()
    new = (new + (reset + reset_h).sigmoid() * new_h).tanh()
    return (1 - keep) * new + keep * h
