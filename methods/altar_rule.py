"""실에 미리 맞아 제단을 띄워 두고, HP가 낮아지면 가서 회복하는 손 규칙. 정책에게 제단 쓰는 법을 보여 주는 데 쓴다.

화면에 보이는 관측과 마스크, 정책이 고른 행동만 본다. 정책이 피하는 동작(점프, 대시, 무적)을 고르면 건드리지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import maple_sim
import torch

AT = {name: start for name, start, _ in maple_sim.obs_layout()}
CELLS, MID, CELL_PX = 33, 16, 28.0
NEAR, NEAR_MID, NEAR_PX = 17, 8, 8.0
ARENA, SKULLS, SCYTHE_SECONDS = 1792.0, 5, 150.0
IDLE, LEFT, RIGHT, ATTACK, DASH, INTERACT = 0, 1, 2, 5, 6, 9


@dataclass(frozen=True)
class AltarRule:
    """값은 `experiments/probes/win_rate/two_skulls.py`로 고른다."""

    hit_hp: float = 0.0  # HP가 이보다 많을 때만 일부러 맞는다
    hit_below: float = 2.0  # HP가 이보다 적을 때만 일부러 맞는다
    lives: int = (
        SKULLS  # 남은 해골이 이 수 이하일 때만 일부러 맞는다. 2개면 한 번만 맞아도 제단이 나온다
    )
    boss_above: float = (
        0.0  # 보스 HP가 이보다 많을 때만 일부러 맞는다. 거의 잡았으면 맞는 위험이 더 크다
    )
    bank: float | None = (
        None  # HP가 이보다 많으면 촛불이 하나만 모자랄 때까지 미리 맞아 둔다. 비우면 미리 맞지 않는다
    )
    bank_scythe: float = (
        60.0  # 낫이 이보다 가까우면 미리 맞지 않는다. 빨간 해골은 낫이 오면 사라진다
    )
    bank_far: float = 0.0  # 보스가 이 거리(px)보다 멀 때만 미리 맞는다. HP가 4초 넘게 고정돼 있으면 거리와 HP를 보지 않는다
    flush: float = 0.0  # 미리 맞아 둔 채 낫이 이보다 가까워지면 HP가 많아도 마지막 한 번을 맞는다
    free_hit: bool = True  # 보스가 사라졌거나 HP가 고정된 동안에는 HP와 상관없이 맞는다
    go_hp: float = 0.5  # HP가 이보다 적으면 제단으로 간다
    near: float = 0.0  # 제단이 이 거리(px) 안에 뜨면 HP가 80% 아래이기만 해도 간다
    seek: int = 8  # 이 칸 안에 있는 실만 맞으러 간다
    scythe: float = 25.0  # 낫이 이보다 가까우면 새로 맞지 않고, 빨간 해골이 있으면 정화하러 간다
    dodge: bool = False  # 서 있는 자리에 실이 떨어지면 가장 가까운 안전한 자리로 걷는다
    rush: bool = False  # 정책이 피하는 동작을 골라도 제단으로 간다

    def __call__(self, obs, mask, base) -> tuple[torch.Tensor, torch.Tensor]:
        """(행동, 규칙이 정했는지)"""

        def see(name: str, size: int = 1):
            at = AT[name]
            return obs[:, at] if size == 1 else obs[:, at : at + size]

        rows = torch.arange(len(obs), device=obs.device)
        hp, rel = see("hp_ratio"), see("altar_rel_x")
        green, red = (see("green_skulls") * SKULLS).round(), (see("red_skulls") * SKULLS).round()
        need = ((green + red) / 2).ceil()
        missing = need - (see("candle_ratio") * need).round()
        scythe = see("scythe_timer") * SCYTHE_SECONDS
        threads = see("thread_danger", CELLS)
        hurt = (see("attack_danger", CELLS) > 0) | (see("mist_danger", CELLS) > 0)
        calm = (base == IDLE) | (base == LEFT) | (base == RIGHT) | (base == ATTACK)
        action, used = base.clone(), torch.zeros_like(base, dtype=torch.bool)

        up = see("altar_active") > 0
        close = (rel.abs() * ARENA < self.near) & (hp < 0.8)
        go = up & ((hp < self.go_hp) | close | ((red > 0) & (scythe < self.scythe)))
        tap = go & mask[:, INTERACT]
        side = torch.where(rel > 0, 1, -1)
        ahead = (threads[rows, MID + side] > 0) | (threads[rows, MID + 2 * side] > 0)
        ahead |= hurt[rows, MID + 2 * side] & ~hurt[:, MID]
        here = threads[:, MID] > 0
        walk = go & ~tap & (calm | self.rush)
        step = torch.where(rel > 0, RIGHT, LEFT)
        facing = (see("player_facing") > 0) == (rel > 0)
        far = threads[rows, MID + 7 * side] <= 0
        dash = (
            walk
            & facing
            & (rel.abs() * ARENA > 300)
            & mask[:, DASH]
            & far
            & ~hurt[rows, MID + 7 * side]
        )
        # 앞에 실이 있고 지금 자리가 안전하면 기다린다. 지금 자리도 위험하면 정책이 피하게 둔다
        action = torch.where(walk & ~ahead, step, action)
        action = torch.where(walk & ahead & ~here, torch.full_like(base, IDLE), action)
        action = torch.where(dash, torch.full_like(base, DASH), action)
        action = torch.where(tap, torch.full_like(base, INTERACT), action)
        used |= tap | dash | (walk & ~(ahead & here))

        locked = see("hp_lock") > 0
        away = see("boss_away") > 0
        low = (hp > self.hit_hp) & (hp < self.hit_below)
        if self.bank is not None:
            last = (missing == 1) & (low | ((red > 0) & (scythe < self.flush)))
            apart = see("boss_rel_x").abs() * ARENA >= self.bank_far
            cheap = ((hp > self.bank) & apart) | (see("hp_lock") * 10 > 4)
            early = (missing > 1) & cheap & (scythe > self.bank_scythe)
            low = last | early
        safe = low & ~hurt[:, MID]
        if self.free_hit:
            safe |= locked | away
        want = ~up & (missing > 0) & (green > missing) & (scythe > self.scythe) & safe & calm
        want &= (green + red <= self.lives) & (see("boss_hp_ratio") > self.boss_above)
        want &= (see("thread_immunity") <= 0) & (see("is_grounded") > 0)
        order = (torch.arange(CELLS, device=obs.device) - MID).abs()
        distance = torch.where(threads > 0, order, CELLS)
        near, cell = distance.min(1)
        hit = want & (near <= self.seek)
        toward = torch.where(cell > MID, RIGHT, LEFT)
        action = torch.where(hit, torch.where(here, torch.full_like(base, IDLE), toward), action)
        used |= hit
        if self.dodge:
            action, used = self.sidestep(see, rows, base, action, used, calm, tap | hit)
        used &= mask[rows, action]
        return torch.where(used, action, base), used

    @staticmethod
    def sidestep(see, rows, base, action, used, calm, busy):
        """지금 자리에 실이 떨어지면 안전한 자리로 걷고, 안전한데 위험한 쪽으로 걸으려 하면 멈춘다."""
        near, wide = see("thread_near", NEAR), see("thread_danger", CELLS)
        steps = torch.arange(NEAR, device=near.device) - NEAR_MID
        far = torch.arange(CELLS, device=near.device) - MID
        # 8px 간격으로 먼저 찾고, 그 안에 없으면 28px 간격으로 찾는다. 벽 너머(-1)는 안전하지 않다
        gap = torch.cat([steps * NEAR_PX, far * CELL_PX])
        close = far.abs() * CELL_PX <= NEAR_MID * NEAR_PX
        safe = torch.cat([near == 0, (wide == 0) & ~close], 1)
        cost = torch.where(safe, gap.abs(), 1e6)
        best, cell = cost.min(1)
        here = near[:, NEAR_MID] > 0
        flee = here & (best < 1e6) & (calm | used) & ~busy
        way = torch.where(gap[cell] > 0, RIGHT, LEFT)
        moving = torch.where(action == RIGHT, 2, torch.where(action == LEFT, -2, 0))
        into = ~here & (moving != 0) & (near[rows, NEAR_MID + moving] > 0) & ~busy
        action = torch.where(flee, way, torch.where(into, torch.full_like(base, IDLE), action))
        return action, used | flee | into
