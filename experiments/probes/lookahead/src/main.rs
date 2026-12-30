//! 판단할 때마다 시뮬레이터로 몇 초 앞을 미리 해 보고 고르면 얼마나 잘하는지 잰다. 이 보스전에서 가능한 성적의 어림값이다.
//! 사용법: lookahead <정책 파일> <전투 수> <배율> <내다볼 스텝> <미래 표본 수> [-|peek|seen] [문턱] [켜는 때] [이어 하기]
//! 켜는 때: `hp0.5`는 HP가 절반 이하일 때만, `rand0.3`은 30% 확률로 1초씩 미리 해 본다. `hp1`이면 늘 한다.
//! 이어 하기: `1`이면 행동을 한 번만 해 본다. 없으면 한 번과 6번 가운데 좋은 쪽을 고른다.
//! 환경 변수 SKULLS=2면 그 해골 수와 HP 100%로 시작하고, RANDOM=1이면 실의 배치를 무작위로 한다.
//! 표본마다 난수와 숨은 시각을 새로 뽑아 앞으로 나올 패턴을 모르게 한다. `seen`이면 진짜 미래를 본다(속임수, 상한).
//! `peek`는 난수만 새로 뽑아, 다음 공격과 실이 나오는 시각은 엿본다.
use sim_core::{
    policy_mlp::MlpPolicy, world::SimRng, ActionId, Config, EnvDef, Outcome, SimEnv, WornStart,
};
use std::{sync::Arc, thread};

const SEED: u64 = 3_000_000_000;
const THREADS: u64 = 9;
/// 같은 행동을 이만큼 이어 하는 후보도 본다. 걷기는 한 번만으로는 차이가 나지 않는다
const REPEATS: [u32; 2] = [1, 6];

struct Plan {
    depth: u32,
    samples: u64,
    seen: bool,
    /// 난수만 새로 뽑고, 이미 정해진 숨은 시각(다음 공격과 다발)은 그대로 둔다
    peek: bool,
    /// 평균이 이만큼은 나아야 원래 행동을 바꾼다
    margin: f64,
    gate: Gate,
    repeats: &'static [u32],
}

#[derive(Clone, Copy)]
enum Gate {
    Always,
    Hp(f32),
    Random(f64),
}

impl Gate {
    fn parse(s: Option<&String>) -> Self {
        let Some(s) = s else { return Gate::Always };
        match s.strip_prefix("hp") {
            Some(v) => Gate::Hp(v.parse().unwrap()),
            None => Gate::Random(s.strip_prefix("rand").unwrap().parse().unwrap()),
        }
    }

    fn open(self, env: &SimEnv, seed: u64) -> bool {
        match self {
            Gate::Always => true,
            Gate::Hp(h) => env.world.player.hp <= h,
            Gate::Random(p) => {
                let second = u64::from(env.world.frame / 60);
                SimRng::new(seed * 100_003 + second).unit() as f64 <= p
            }
        }
    }
}

fn value(env: &SimEnv, policy: &mut MlpPolicy, first: ActionId, repeat: u32, depth: u32) -> f64 {
    let mut e = env.clone();
    let mut total = 0.0;
    for t in 0..depth {
        if e.outcome != Outcome::Running {
            break;
        }
        let mask = e.action_mask();
        let a = if t < repeat && mask[first as usize] {
            first
        } else {
            policy.act(&e.obs(), &mask)
        };
        total += e.step(a).reward;
    }
    total
}

fn choose(env: &SimEnv, policy: &mut MlpPolicy, plan: &Plan) -> ActionId {
    let mask = env.action_mask();
    let usual = policy.act(&env.obs(), &mask);
    if mask.iter().filter(|ok| **ok).count() < 2 {
        return usual;
    }
    let futures: Vec<SimEnv> = (0..plan.samples)
        .map(|k| {
            let mut e = env.clone();
            let seed = k * 1_000_003 + u64::from(env.world.frame);
            if plan.peek {
                e.world.rng = SimRng::new(seed);
            } else if !plan.seen {
                e.imagine(seed);
            }
            e
        })
        .collect();
    let mut score = |a, repeat| -> f64 {
        futures
            .iter()
            .map(|e| value(e, policy, a, repeat, plan.depth))
            .sum()
    };
    let bar = plan.margin * plan.samples as f64;
    let mut best = (score(usual, 1) + bar, usual);
    for a in ActionId::ALL.into_iter().filter(|a| mask[*a as usize]) {
        for &repeat in plan.repeats {
            if a == usual && repeat == 1 {
                continue;
            }
            let v = score(a, repeat);
            if v > best.0 + 1e-6 {
                best = (v, a);
            }
        }
    }
    best.1
}

fn setting(name: &str) -> Option<f64> {
    std::env::var(name).ok()?.parse().ok()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let bytes = std::fs::read(&args[0]).unwrap();
    let num = |i: usize| args[i].parse::<f64>().unwrap();
    let n = num(1) as u64;
    let plan = Plan {
        depth: num(3) as u32,
        samples: num(4) as u64,
        seen: args.get(5).is_some_and(|s| s == "seen"),
        peek: args.get(5).is_some_and(|s| s == "peek"),
        margin: args.get(6).map_or(0.0, |s| s.parse().unwrap()),
        gate: Gate::parse(args.get(7)),
        repeats: if args.get(8).is_some() {
            &REPEATS[..1]
        } else {
            &REPEATS
        },
    };
    let mut def = EnvDef {
        damage_mult: num(2),
        random_threads: setting("RANDOM").unwrap_or(0.0),
        ..EnvDef::default()
    };
    def.reward.skull_lost = -16.0;
    let skulls = setting("SKULLS").map(|v| v as u32);
    if skulls.is_some() {
        (def.reward.death, def.reward.timeout) = (-120.0, -120.0);
    }
    let cfg = Arc::new(Config::builtin("basic", None, def).unwrap());
    let rows: Vec<_> = thread::scope(|s| {
        let work: Vec<_> = (0..THREADS)
            .map(|t| {
                let (cfg, bytes, plan) = (&cfg, &bytes, &plan);
                s.spawn(move || {
                    let mut policy = MlpPolicy::from_bytes(bytes).unwrap();
                    let mut rows = Vec::new();
                    for i in (t..n).step_by(THREADS as usize) {
                        let mut env = SimEnv::new(cfg.clone(), SEED + i);
                        if let Some(skulls) = skulls {
                            env.start_worn(WornStart {
                                player_hp: 1.0,
                                skulls,
                                time_left: 1.0,
                                scythe_left: 1.0,
                            });
                        }
                        let (mut deaths, mut down, mut heals) = (0, false, 0);
                        let (mut on, mut steps) = (0, 0);
                        while env.outcome == Outcome::Running {
                            steps += 1;
                            let open = plan.depth > 0 && plan.gate.open(&env, i);
                            on += u32::from(open);
                            let a = if !open {
                                policy.act(&env.obs(), &env.action_mask())
                            } else {
                                choose(&env, &mut policy, plan)
                            };
                            env.step(a);
                            let now = env.world.player.respawn > 0;
                            deaths += u32::from(now && !down);
                            heals += u32::from(env.world.stats.healed > 0.0);
                            down = now;
                        }
                        let w = &env.world;
                        eprintln!(
                            "{i}: {:?} {:.0}초 보스 HP {:.0}%",
                            env.outcome,
                            f64::from(w.frame) / 60.0,
                            100.0 * w.boss.hp.max(0.0) / cfg.boss.hp
                        );
                        rows.push([
                            f64::from(env.outcome == Outcome::Clear),
                            1.0 - w.boss.hp.max(0.0) / cfg.boss.hp,
                            f64::from(w.frame) / 60.0,
                            f64::from(deaths),
                            f64::from(heals),
                            f64::from(on) / f64::from(steps),
                        ]);
                    }
                    rows
                })
            })
            .collect();
        work.into_iter().flat_map(|w| w.join().unwrap()).collect()
    });
    let mean = |k: usize| rows.iter().map(|r| r[k]).sum::<f64>() / rows.len() as f64;
    println!(
        "배율 {} | {}스텝 앞 × {} {} 문턱 {} | {n}판 클리어 {:.0}% 깎은 HP {:.0}% 버틴 {:.0}초 사망 {:.1} 제단 {:.1} | 켠 비율 {:.0}% ({})",
        args[2],
        plan.depth,
        plan.samples,
        args.get(5).map_or("-", |s| s.as_str()),
        plan.margin,
        100.0 * mean(0),
        100.0 * mean(1),
        mean(2),
        mean(3),
        mean(4),
        100.0 * mean(5),
        args[7.min(args.len())..].join(" "),
    );
}
