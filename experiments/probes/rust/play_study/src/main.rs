//! 학습된 AI의 싸우는 방식을 잰다: 목숨 수, 조심성, 맵에서의 위치. 사용법: play_study <정책 파일> <전투 수> [lives|side]
use sim_core::{
    policy_mlp::MlpPolicy, ActionId, Config, EnvDef, GimmickDef, Outcome, SimEnv, WornStart,
    OBS_DIM,
};
use std::{sync::Arc, thread};

const SEED: u64 = 3_000_000_000;
const BINS: usize = 8;

/// 좌우를 뒤집은 관측. 자리는 `obs_layout()`을 따른다.
fn mirror(o: &mut [f32; OBS_DIM]) {
    let flip = [0, 2, 4, 31, 33, 59];
    let threads = (0..4).flat_map(|k| [63 + k * 4 + 1, 63 + k * 4 + 2]);
    let minions = (0..2).map(|k| 103 + k * 4 + 1);
    let shots = (0..4).flat_map(|k| [111 + k * 5 + 1, 111 + k * 5 + 3]);
    let mists = (0..2).map(|k| 131 + k * 4 + 1);
    for i in flip
        .into_iter()
        .chain(threads)
        .chain(minions)
        .chain(shots)
        .chain(mists)
    {
        o[i] = -o[i];
    }
    for k in 0..4 {
        let z = 79 + k * 6;
        (o[z + 1], o[z + 2]) = (-o[z + 2], -o[z + 1]);
        o.swap(z + 3, z + 4);
    }
}

#[derive(Clone, Copy)]
struct Setup {
    skulls: u32,
    hp: f32,
    boss_hp: f64,
    mirror_policy: bool,
    swap_start: bool,
    /// 이 초까지만 싸운다
    limit: f32,
}

const NORMAL: Setup = Setup {
    skulls: 5,
    hp: 1.0,
    boss_hp: 1.0,
    mirror_policy: false,
    swap_start: false,
    limit: 1e9,
};

#[derive(Clone, Default)]
struct Sum {
    n: f64,
    clears: f64,
    clear_secs: f64,
    secs: f64,
    damage: f64,
    hp_lost: f64,
    deaths: Vec<f64>,
    /// 칸마다 플레이어의 시간, 보스의 시간, 잃은 HP, 피해량
    at: [[f64; 4]; BINS],
    near: f64,
    attack: f64,
    air: f64,
}

fn fight(cfg: &Arc<Config>, policy: &mut MlpPolicy, s: Setup, seed: u64, out: &mut Sum) {
    let mut env = SimEnv::new(cfg.clone(), seed);
    env.reset_at(seed, s.boss_hp);
    if s.skulls != 5 || s.hp != 1.0 || s.boss_hp != 1.0 {
        // 3배 전투에서 보통 이때 남는 시간
        let time_left = 1.0 - (1.0 - s.boss_hp) * 1.3 / 3.0;
        env.start_worn(WornStart {
            player_hp: s.hp,
            skulls: s.skulls,
            time_left,
            scythe_left: 0.9,
        });
    }
    if s.swap_start {
        let w = cfg.boss.arena_width;
        env.world.player.x = w - env.world.player.x;
        env.world.boss.actor.x = w - env.world.boss.actor.x;
        env.world.player.facing = -env.world.player.facing;
        env.world.boss.actor.facing = -env.world.boss.actor.facing;
    }
    let begin = env.world.frame;
    let bin = |x: f32| ((x / cfg.boss.arena_width * BINS as f32) as usize).min(BINS - 1);
    out.n += 1.0;
    while env.outcome == Outcome::Running && ((env.world.frame - begin) as f32) < s.limit * 60.0 {
        let mut obs = env.obs();
        if s.mirror_policy {
            mirror(&mut obs);
        }
        let mut mask = env.action_mask();
        let mut action = if s.mirror_policy {
            mask.swap(1, 2);
            policy.act(&obs, &mask)
        } else {
            policy.act(&obs, &mask)
        };
        if s.mirror_policy {
            action = match action {
                ActionId::MoveLeft => ActionId::MoveRight,
                ActionId::MoveRight => ActionId::MoveLeft,
                a => a,
            };
        }
        let w = &env.world;
        let (hp, dead, frame, px, bx) = (
            w.player.hp,
            w.player.respawn > 0,
            w.frame,
            w.player.x,
            w.boss.actor.x,
        );
        out.attack += f64::from(w.player.act.is_some());
        out.air += f64::from(!w.player.grounded);
        out.near += f64::from((px - bx).abs() < 220.0);
        env.step(action);
        let w = &env.world;
        let dt = (w.frame - frame) as f64 / 60.0;
        let died = !dead
            && (w.player.respawn > 0 || env.outcome == Outcome::DecaOut && w.player.hp <= 0.0);
        let lost = if dead {
            0.0
        } else if died {
            hp
        } else {
            (hp - w.player.hp).max(0.0)
        } as f64;
        if died {
            out.deaths.push((w.frame - begin) as f64 / 60.0);
        }
        let dealt = w.stats.damage;
        out.secs += dt;
        out.damage += dealt;
        out.hp_lost += lost;
        let a = &mut out.at[bin(px)];
        a[0] += dt;
        a[2] += lost;
        a[3] += dealt;
        out.at[bin(bx)][1] += dt;
    }
    if env.outcome == Outcome::Clear {
        out.clears += 1.0;
        out.clear_secs += (env.world.frame - begin) as f64 / 60.0;
    }
}

fn run(cfg: &Arc<Config>, bytes: &[u8], s: Setup, n: u64) -> Sum {
    thread::scope(|scope| {
        let work: Vec<_> = (0..4)
            .map(|t| {
                scope.spawn(move || {
                    let mut policy = MlpPolicy::from_bytes(bytes).unwrap();
                    let mut sum = Sum::default();
                    for i in (t..n).step_by(4) {
                        fight(cfg, &mut policy, s, SEED + i, &mut sum);
                    }
                    sum
                })
            })
            .collect();
        let mut all = Sum::default();
        for s in work.into_iter().map(|w| w.join().unwrap()) {
            all.n += s.n;
            all.clears += s.clears;
            all.clear_secs += s.clear_secs;
            all.secs += s.secs;
            all.damage += s.damage;
            all.hp_lost += s.hp_lost;
            all.deaths.extend(s.deaths);
            all.near += s.near;
            all.attack += s.attack;
            all.air += s.air;
            for (a, b) in all.at.iter_mut().zip(s.at) {
                for k in 0..4 {
                    a[k] += b[k];
                }
            }
        }
        all
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let bytes = std::fs::read(&args[0]).unwrap();
    let n: u64 = args[1].parse().unwrap();
    let env = EnvDef {
        damage_mult: 3.0,
        ..EnvDef::default()
    };
    let cfg = Arc::new(Config::builtin("basic", None, env).unwrap());
    // 실의 배치까지 좌우를 뒤집은 맵
    let mut flipped = (*cfg).clone();
    if let GimmickDef::VerusHilla(d) = &mut flipped.boss.gimmick {
        let w = flipped.boss.arena_width;
        d.threads.hands.iter_mut().for_each(|h| *h = w - *h);
        for v in d.threads.configs.iter_mut().flatten() {
            *v = [-v[0], -v[1]];
        }
    }
    let flipped = Arc::new(flipped);
    let part = args.get(2).map_or("", |s| s.as_str());
    let full = cfg.boss.hp / 585.0 * 3.0;
    let line = |name: &str, s: &Sum| {
        let steps = s.secs * 15.0;
        println!(
            "{name:22} 클리어 {:5.1}% ({:3.0}초) | 판당 {:3.0}초 사망 {:.2} | 화력 {:3.0}% | 분당 잃은 HP {:3.0}% | 보스 옆 {:2.0}% 공격 중 {:2.0}% 공중 {:2.0}%",
            100.0 * s.clears / s.n, s.clear_secs / s.clears.max(1.0), s.secs / s.n, s.deaths.len() as f64 / s.n,
            100.0 * s.damage / s.secs / full, 100.0 * s.hp_lost / s.secs * 60.0,
            100.0 * s.near / steps, 100.0 * s.attack / steps, 100.0 * s.air / steps,
        );
    };
    if part != "side" {
        println!("== 시작 목숨 수");
        for skulls in 1..=5 {
            line(
                &format!("목숨 {skulls}"),
                &run(&cfg, &bytes, Setup { skulls, ..NORMAL }, n),
            );
        }
        println!("== 보스 HP 50%에서 20초 동안의 조심성");
        for (skulls, hp) in [(5, 1.0), (1, 1.0), (5, 0.2), (1, 0.2)] {
            let s = Setup {
                skulls,
                hp,
                boss_hp: 0.5,
                limit: 20.0,
                ..NORMAL
            };
            line(
                &format!("목숨 {skulls}, HP {:.0}%", hp * 100.0),
                &run(&cfg, &bytes, s, 2 * n),
            );
        }
    }
    if part == "lives" {
        return;
    }
    println!("== 좌우");
    for (name, mirror_policy, swap_start, map) in [
        ("그대로", false, false, &cfg),
        ("시작 자리만 뒤집음", false, true, &cfg),
        ("AI와 시작 자리를 뒤집음", true, true, &cfg),
        ("실 배치까지 모두 뒤집음", true, true, &flipped),
        ("실 배치만 뒤집음", false, false, &flipped),
    ] {
        let s = run(
            map,
            &bytes,
            Setup {
                mirror_policy,
                swap_start,
                ..NORMAL
            },
            n,
        );
        line(name, &s);
        for (k, what) in ["AI 위치 %", "보스 위치 %"].iter().enumerate() {
            let v: Vec<_> =
                s.at.iter()
                    .map(|a| format!("{:4.0}", 100.0 * a[k] / s.secs))
                    .collect();
            println!("   {what:10} {}", v.join(" "));
        }
        let rate = |k: usize, f: f64| {
            s.at.iter()
                .map(|a| {
                    if a[0] < 20.0 {
                        "   -".into()
                    } else {
                        format!("{:4.0}", f * a[k] / a[0])
                    }
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        println!(
            "   분당 잃은 HP % {}\n   화력 %         {}",
            rate(2, 6000.0),
            rate(3, 100.0 / full)
        );
        if !mirror_policy && !swap_start {
            let mut d = s.deaths.clone();
            d.sort_by(f64::total_cmp);
            println!(
                "   죽는 시각(초) 10/50/90%: {:.0} {:.0} {:.0}",
                d[d.len() / 10],
                d[d.len() / 2],
                d[d.len() * 9 / 10]
            );
        }
    }
}
