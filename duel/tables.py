"""단순한 방법: 거리 4칸 × 상대가 하는 것 6가지마다 할 행동을 적은 표.

사람이 몇 판 만에 익힐 만한 방법이다. 학습하는 동안에는 AI가 강해지는 만큼 표도 조금씩 고쳐 상대로 세운다.
"""

from __future__ import annotations

import numpy as np

# 행동 번호는 duel_env.rs의 차례다
ATTACK = 10
NEAR = np.array([160, 250, 450]) / 1000
FOE = ["보통", "공격", "강공격", "막기", "맞음·쓰러짐", "공중"]
CELLS = 4 * len(FOE)
WAKE, CHAIN = CELLS, CELLS + 1
GENES = CELLS + 2
# 1타가 닿은 뒤: 늘 2타, 하지 않음, 맞은 것을 보고 2타
SIDE = 29


def moves(genes: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """표마다 지금 할 행동. 사람처럼 AI와 똑같이 늦은 화면만 본다."""
    me, foe = obs[:, :SIDE], obs[:, SIDE : 2 * SIDE]
    far = np.searchsorted(NEAR, obs[:, 2 * SIDE])
    state = np.zeros(len(obs), int)
    state[foe[:, 7] < 0.5] = 5
    state[foe[:, 13] > 0.5] = 3
    state[(foe[:, 9] > 0.5) | (foe[:, 10] > 0.5)] = 1
    state[foe[:, 11] > 0.5] = 2
    hurt = (foe[:, 20] > 0) | (foe[:, 21] > 0)
    state[hurt] = 4
    rows = np.arange(len(obs))
    out = genes[rows, far * len(FOE) + state]
    down = (me[:, 20] > 0) & (me[:, 21] > 0)
    out = np.where(down, genes[:, WAKE], out)
    chain, after = me[:, 25] > 0, genes[:, CHAIN] % 3
    follow = chain & ((after == 0) | ((after == 2) & hurt))
    return np.where(follow, ATTACK, np.where(chain, 0, out))


def children(best: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """좋은 표 둘을 섞고 몇 칸을 바꾼다."""
    a, b = (best[rng.integers(len(best), size=n)] for _ in range(2))
    new = np.where(rng.random((n, GENES)) < 0.5, a, b)
    return np.where(rng.random(new.shape) < 0.08, rng.integers(12, size=new.shape), new)


class Breed:
    """학습 상대로 쓰는 표들. 환경 하나가 표 하나를 맡는다.

    known은 멈춰 둔 AI를 상대로 찾은 강한 표들이다. 배우는 중의 AI는 계속 바뀌어 새로 고친 표만으로는
    약점을 찾지 못하므로, 셋 중 둘은 known에서 지는 만큼 자주 뽑는다.
    """

    LEAST = 4  # 이보다 적게 싸운 표는 아직 고르지 않는다

    def __init__(self, n: int, seed: int, known: np.ndarray | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.genes = self.rng.integers(12, size=(n, GENES))
        self.won, self.played = np.zeros(n), np.zeros(n)
        self.known = np.zeros((0, GENES), int) if known is None else known
        self.taken = n * 2 // 3 if len(self.known) else 0
        # 아는 표마다 최근에 AI를 이긴 비율
        self.rate = np.full(len(self.known), 0.5)
        self.recall()

    def recall(self) -> None:
        """앞쪽 자리에 아는 표를 앉힌다."""
        if self.taken:
            weight = self.rate + 0.05
            self.who = self.rng.choice(len(self.known), self.taken, p=weight / weight.sum())
            self.genes[: self.taken] = self.known[self.who]

    def act(self, obs: np.ndarray) -> np.ndarray:
        return moves(self.genes, obs)

    def add(self, i: int, won: float) -> None:
        self.won[i] += won
        self.played[i] += 1

    def breed(self) -> None:
        """잘 이긴 셋 중 하나는 두고, 나머지는 그것을 섞어 바꾼다. 열 중 하나는 새로 뽑는다."""
        k = self.taken
        for i in np.unique(self.who) if k else []:
            seats = np.flatnonzero(self.who == i)
            if played := self.played[seats].sum():
                self.rate[i] += 0.5 * (self.won[seats].sum() / played - self.rate[i])
        self.genes[k:] = self.better(self.genes[k:], self.won[k:], self.played[k:])
        self.recall()
        self.won[:], self.played[:] = 0, 0

    def better(self, genes: np.ndarray, won: np.ndarray, played: np.ndarray) -> np.ndarray:
        n = len(genes)
        rate = np.where(played >= self.LEAST, won / np.maximum(played, 1), 0.25)
        order = np.argsort(-rate, kind="stable")
        best, rest = order[: max(n // 3, 1)], order[max(n // 3, 1) :]
        new = children(genes[best], len(rest), self.rng)
        fresh = len(rest) * 3 // 20
        new[:fresh] = self.rng.integers(12, size=(fresh, GENES))
        out = genes.copy()
        out[rest] = new
        return out
