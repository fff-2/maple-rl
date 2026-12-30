//! 길잡이가 공격할 장면에서 다른 행동을 하면 점수가 얼마나 달라지는지 잰다. 미리 해 보기의 점수가 한쪽으로 치우쳤는지 본다.
//! 사용법: delay <정책 파일> <장면 수> <배율> <표본 수>
//! 줄마다 내다보는 길이, 열마다 재는 방법: 한 번만, 6번 이어서, 둘 중 좋은 쪽(표본마다 고름)
use sim_core::{policy_mlp::MlpPolicy, ActionId, Config, EnvDef, Outcome, SimEnv};
use std::{sync::Arc, thread};

const THREADS: u64 = 9;
const DEPTHS: [usize; 5] = [15, 45, 150, 450, 900];
const ATTACK: ActionId = ActionId::MainAttack;

/// 내다보는 길이마다의 보상 합
fn play(env: &SimEnv, p: &mut MlpPolicy, first: ActionId, repeat: usize, seed: u64) -> [f64; 5] {
    let mut e = env.clone();
    e.imagine(seed);
    let (mut total, mut out) = (0.0, [0.0; 5]);
    for t in 0..DEPTHS[4] {
        if e.outcome == Outcome::Running {
            let mask = e.action_mask();
            let a = if t < repeat && mask[first as usize] {
                first
            } else {
                p.act(&e.obs(), &mask)
            };
            total += e.step(a).reward;
        }
        for (d, o) in DEPTHS.iter().zip(&mut out) {
            if t < *d {
                *o = total;
            }
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let bytes = std::fs::read(&args[0]).unwrap();
    let n: u64 = args[1].parse().unwrap();
    let samples: u64 = args[3].parse().unwrap();
    let mut def = EnvDef {
        damage_mult: args[2].parse().unwrap(),
        ..EnvDef::default()
    };
    def.reward.skull_lost = -16.0;
    let cfg = Arc::new(Config::builtin("basic", None, def).unwrap());
    // 장면마다 [길이][방법]의 평균 차이. 행동은 움직이는 것만 본다
    let rows: Vec<[[f64; 3]; 5]> = thread::scope(|s| {
        let work: Vec<_> = (0..THREADS)
            .map(|t| {
                let (cfg, bytes) = (&cfg, &bytes);
                s.spawn(move || {
                    let mut p = MlpPolicy::from_bytes(bytes).unwrap();
                    let mut e = SimEnv::new(cfg.clone(), 3_500_000_000 + t);
                    let (mut rows, mut k) = (Vec::new(), 0_u64);
                    while (rows.len() as u64) < n / THREADS {
                        if e.outcome != Outcome::Running {
                            k += 1;
                            e.reset(3_500_000_000 + t + k * THREADS);
                        }
                        let mask = e.action_mask();
                        let usual = p.act(&e.obs(), &mask);
                        let moves = [ActionId::MoveLeft, ActionId::MoveRight];
                        if usual == ATTACK && moves.iter().all(|a| mask[*a as usize]) {
                            k += 1;
                            if k % 10 == 0 {
                                let mut row = [[0.0; 3]; 5];
                                for i in 0..samples {
                                    let seed = k << 20 | i << 8 | t;
                                    let base = play(&e, &mut p, ATTACK, 1, seed);
                                    let held = play(&e, &mut p, ATTACK, 6, seed);
                                    for a in moves {
                                        let one = play(&e, &mut p, a, 1, seed);
                                        let six = play(&e, &mut p, a, 6, seed);
                                        for d in 0..5 {
                                            let best = one[d].max(six[d]) - base[d].max(held[d]);
                                            let all = [one[d] - base[d], six[d] - base[d], best];
                                            for (r, v) in row[d].iter_mut().zip(all) {
                                                *r += v / (2 * samples) as f64;
                                            }
                                        }
                                    }
                                }
                                rows.push(row);
                            }
                        }
                        e.step(usual);
                    }
                    rows
                })
            })
            .collect();
        work.into_iter().flat_map(|w| w.join().unwrap()).collect()
    });
    let count = rows.len() as f64;
    println!("장면 {count}개 × 미래 {samples}개. 공격 대신 걸을 때의 점수 차이 (평균 ± 표준오차, 중앙값)");
    println!("내다보는 길이 | 한 번 | 6번 이어서 | 둘 중 좋은 쪽");
    for (d, depth) in DEPTHS.iter().enumerate() {
        let cells: Vec<String> = (0..3)
            .map(|m| {
                let mut v: Vec<f64> = rows.iter().map(|r| r[d][m]).collect();
                v.sort_by(f64::total_cmp);
                let mean = v.iter().sum::<f64>() / count;
                let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / count;
                let se = (var / count).sqrt();
                format!("{mean:+.3} ± {se:.3}, {:+.3}", v[v.len() / 2])
            })
            .collect();
        println!("{:.0}초 | {}", *depth as f64 / 15.0, cells.join(" | "));
    }
}
