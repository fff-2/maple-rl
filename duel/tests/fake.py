"""`DuelVecSim`을 흉내 낸 작은 놀이. 관측이 알려 주는 정답을 더 많이 고른 쪽이 라운드를 이긴다."""

import numpy as np

OBS, FULL, ACTS = 175, 238, 12


class FakeSim:
    def __init__(self, num_envs, seed=0, bots=0, gamma=0.995, late=(16, 16), varied=0.4, threads=0):
        self.n, self.bots, self.gamma, self.varied = num_envs, bots, gamma, varied
        self.rng = np.random.default_rng(seed)
        self.foes = []
        self.last = None

    def set_foes(self, foes):
        assert all(lo <= hi and w > 0 for _, lo, hi, w in foes)
        self.foes = foes

    def reset_batch(self):
        self.left = self.rng.integers(4, 12, self.n)
        self.score = np.zeros(self.n)
        self.start = self.rng.random(self.n) < self.varied
        return self.look()

    def look(self):
        """정책의 칸 맨 앞 12개가 정답이다. 봇이 맡은 행은 0."""
        self.answer = self.rng.integers(0, ACTS, 2 * self.n)
        self.live = self.rng.random(2 * self.n) < 0.8
        obs = np.zeros((2 * self.n, FULL), np.float32)
        obs[np.arange(2 * self.n), self.answer] = 1
        obs[:, OBS] = np.stack([self.score, -self.score], 1).ravel() / 10
        obs[1 : 2 * self.bots : 2] = 0
        return obs, self.live.copy()

    def step_batch(self, actions):
        assert actions.shape == (2 * self.n,) and actions.dtype == np.int64
        assert ((actions >= 0) & (actions < ACTS)).all()
        # 배우는 쪽이 봇의 행에 행동을 보내지 않는다
        assert (actions[1 : 2 * self.bots : 2] == 0).all()
        self.last = actions.copy()
        actions = actions.copy()
        actions[1 : 2 * self.bots : 2] = self.rng.integers(0, ACTS, self.bots)
        right = ((actions == self.answer) & self.live).reshape(-1, 2)
        was = self.score.copy()
        self.score += right[:, 0].astype(float) - right[:, 1]
        self.left -= 1
        done = self.left == 0
        rewards = self.gamma * self.score * ~done / 10 - was / 10 + np.sign(self.score) * done
        episodes = [self.end(i) for i in np.flatnonzero(done)]
        self.left[done] = self.rng.integers(4, 12, done.sum())
        self.score[done] = 0
        self.start[done] = self.rng.random(done.sum()) < self.varied
        rows = np.stack([rewards, -rewards], 1).ravel().astype(np.float32)
        obs, live = self.look()
        return obs, rows, np.repeat(done, 2), live, episodes

    def end(self, i):
        winner = {1: 0, -1: 1, 0: 2}[int(np.sign(self.score[i]))]
        foe = self.foes[i % len(self.foes)][0] if i < self.bots else None
        hp = (50.0, 50.0) if winner == 2 else (50.0 * (winner == 0), 50.0 * (winner == 1))
        return {
            "env": int(i),
            "winner": winner,
            "frames": 600,
            "hp": hp,
            "timeout": winner == 2,
            "foe": foe,
            "varied": bool(self.start[i]),
            "match_over": False,
        }
