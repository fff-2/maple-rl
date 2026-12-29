//! 죽음마다 "어디를 고쳤으면 살았는가"를 잰다. 되감을 지점을 고르는 신호가 맞는지 비교하는 데 쓴다.
//! 사용법: cliff <정책 파일> <죽음 수> <배율> <고친 뒤 표본 수> <출력 파일> [더 살아야 하는 초, 기본 5]
//! 죽기 30초 전부터 2초 구간 15개마다 두 가지 생존율을 구한다. 산다는 것은 원래 죽은 시점보다 정해진 시간만큼 더 사는 것이다.
//!   그대로: 구간의 시작부터 정책대로 싸운다. 고침: 구간 2초만 미리 해 보기로 고르고 그 뒤는 정책대로 싸운다.
//! 출력(f32): 죽음마다 [스텝 450개 × (관측, 보상, 더 나은 행동의 이득)], [구간 15개 × (그대로 두 번, 고침 앞 절반, 뒤 절반)]
use sim_core::{
    lookahead::Lookahead, policy_mlp::MlpPolicy, ActionId, Config, EnvDef, Outcome, SimEnv,
};
use std::{collections::VecDeque, io::Write, sync::Arc, thread};

const SEED: u64 = 3_000_000_000;
const THREADS: u64 = 9;
const BACK: usize = 450;
const WINDOW: usize = 30;
const PLAIN: u64 = 32;
const MARGIN: f32 = 0.1;

/// 가장 나은 행동과 평소 행동보다 나은 정도
fn better(env: &SimEnv, p: &mut MlpPolicy, samples: u32, seed: u64) -> (ActionId, f32) {
    let mask = env.action_mask();
    let usual = p.act(&env.obs(), &mask);
    if mask.iter().filter(|ok| **ok).count() < 2 {
        return (usual, 0.0);
    }
    let s = Lookahead { depth: 45, samples }.scores(env, p, seed);
    let best = ActionId::ALL
        .into_iter()
        .max_by(|a, b| s[*a as usize].total_cmp(&s[*b as usize]))
        .unwrap();
    let gain = s[best as usize] - s[usual as usize];
    (if gain > MARGIN { best } else { usual }, gain)
}

fn survives(start: &SimEnv, p: &mut MlpPolicy, fix: usize, until: u32, seed: u64) -> bool {
    let mut e = start.clone();
    e.imagine(seed);
    let mut t = 0;
    while e.world.frame < until && e.outcome == Outcome::Running {
        let a = if t < fix {
            better(&e, p, 1, seed ^ ((t as u64 + 1) << 32)).0
        } else {
            p.act(&e.obs(), &e.action_mask())
        };
        e.step(a);
        t += 1;
        if e.world.player.respawn > 0 {
            return false;
        }
    }
    e.outcome != Outcome::DecaOut
}

/// 전투 하나에서 `nth`번째 죽음의 앞 30초. 그 사이에 부활이 끼어 있으면 버린다.
fn death(cfg: &Arc<Config>, p: &mut MlpPolicy, seed: u64, nth: u64) -> Option<(Vec<SimEnv>, u32)> {
    let mut e = SimEnv::new(cfg.clone(), seed);
    let (mut past, mut seen) = (VecDeque::new(), 0);
    while e.outcome == Outcome::Running {
        if past.len() == BACK {
            past.pop_front();
        }
        past.push_back(e.clone());
        e.step(p.act(&e.obs(), &e.action_mask()));
        if e.world.player.respawn > 0 && past.back().unwrap().world.player.respawn == 0 {
            if seen == nth {
                let alive = past.iter().all(|e| e.world.player.respawn == 0);
                return (past.len() == BACK && alive).then(|| (past.into(), e.world.frame));
            }
            seen += 1;
        }
    }
    None
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let bytes = std::fs::read(&args[0]).unwrap();
    let n: u64 = args[1].parse().unwrap();
    let fixed: u64 = args[3].parse().unwrap();
    let grace: u32 = args.get(5).map_or(5, |s| s.parse().unwrap()) * 60;
    let mut def = EnvDef {
        damage_mult: args[2].parse().unwrap(),
        ..EnvDef::default()
    };
    def.reward.skull_lost = -16.0;
    let cfg = Arc::new(Config::builtin("basic", None, def).unwrap());
    let rows: Vec<Vec<f32>> = thread::scope(|s| {
        let work: Vec<_> = (0..THREADS)
            .map(|t| {
                let (cfg, bytes) = (&cfg, &bytes);
                s.spawn(move || {
                    let mut p = MlpPolicy::from_bytes(bytes).unwrap();
                    let want = n / THREADS + u64::from(t < n % THREADS);
                    let (mut rows, mut i) = (Vec::new(), t);
                    while (rows.len() as u64) < want {
                        let found = death(cfg, &mut p, SEED + i, i / THREADS % 3);
                        i += THREADS;
                        let Some((scenes, died)) = found else {
                            continue;
                        };
                        let mut row = Vec::new();
                        for (k, e) in scenes.iter().enumerate() {
                            let gain = better(e, &mut p, 2, i << 40 | k as u64).1;
                            let mut next = e.clone();
                            let a = p.act(&e.obs(), &e.action_mask());
                            row.extend(e.obs());
                            row.extend([next.step(a).reward as f32, gain]);
                        }
                        let until = died + grace;
                        for (k, e) in scenes.iter().enumerate().step_by(WINDOW) {
                            let mut rate = |fix, from: u64, count: u64| {
                                let won = (from..from + count).filter(|r| {
                                    survives(e, &mut p, fix, until, i << 40 | (k as u64) << 20 | r)
                                });
                                won.count() as f32 / count as f32
                            };
                            let seen = rate(0, 0, PLAIN); // 급락을 찾는 데만 쓴다
                            let plain = rate(0, 1000, PLAIN);
                            let half = fixed / 2;
                            row.extend([
                                seen,
                                plain,
                                rate(WINDOW, 100, half),
                                rate(WINDOW, 200, half),
                            ]);
                        }
                        eprintln!("{} {:.0}초에 죽음", i - THREADS, f64::from(died) / 60.0);
                        rows.push(row);
                    }
                    rows
                })
            })
            .collect();
        work.into_iter().flat_map(|w| w.join().unwrap()).collect()
    });
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args[4]).unwrap());
    for v in rows.iter().flatten() {
        out.write_all(&v.to_le_bytes()).unwrap();
    }
}
