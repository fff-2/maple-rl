//! 무엇 때문에 지는지 잰다. 진단용이며 게임 규칙은 그대로다.
//! causes <정책 파일> <전투 수> <배율> causes  피해 원인을 하나씩 없애고 같은 시드로 싸운다
//! causes <정책 파일> <전투 수> <배율> mist    안개에서 나오는 규칙을 정책 위에 얹는다
//! causes <정책 파일> <전투 수> <배율> altar   제단이 막 생길 때부터 제단에 가는 규칙과 정책 그대로를 견준다
use sim_core::{
    policy_mlp::MlpPolicy, ActionId, AltarStart, Config, EnvDef, GimmickDef, Outcome, SimEnv,
};
use std::{sync::Arc, thread};

const THREADS: u64 = 3;
const SEED: u64 = 3_100_000_000;

#[derive(Clone, Copy, PartialEq)]
enum Altar {
    Policy,
    /// 정책이 공격, 대기, 걷기를 고를 때만 제단으로 간다
    Careful,
    /// 늘 제단으로 간다
    Rush,
}

#[derive(Clone, Copy, PartialEq)]
enum Mist {
    Policy,
    /// 안개 안에서 공격, 대기, 걷기를 고르면 가까운 바깥으로 나간다
    Leave,
    /// 공격을 고른 때에만 나간다. 피하려고 서 있거나 걷는 것은 건드리지 않는다
    WhenFree,
    /// 나가고, 걸어서 들어가지도 않는다
    Avoid,
}

/// 몸이 안개에 닿아 있으면 (안개의 왼쪽 끝, 오른쪽 끝). 겹친 안개는 하나로 본다.
fn mist_at(env: &SimEnv, x: f32) -> Option<(f32, f32)> {
    let cfg = env.config();
    let d = cfg.boss.mist.as_ref()?;
    let (body, y) = (&cfg.class.body, env.world.player.y);
    let half = d.half_width + body.width * 0.5;
    let near =
        |m: &&sim_core::Mist| m.y - d.half_height < y + body.height && y < m.y + d.half_height;
    let mut span: Option<(f32, f32)> = None;
    for _ in 0..2 {
        for m in env.world.mists.iter().flatten().filter(near) {
            let (a, b) = (m.x - half, m.x + half);
            span = match span {
                None if a < x && x < b => Some((a, b)),
                Some((l, r)) if a < r && l < b => Some((l.min(a), r.max(b))),
                other => other,
            };
        }
    }
    span
}

/// 전투 하나의 [클리어, 깎은 HP, 버틴 초, 제단, 목숨 손실, 안개 속 초]
fn fight(env: &mut SimEnv, policy: &mut MlpPolicy, (altar, mist): Rule, at: &At) -> [f64; 6] {
    let from = env.world.frame;
    let boss = env.world.boss_hp_ratio(env.config()) as f64;
    let (mut altars, mut lost, mut inside) = (0, 0, 0u32);
    while env.outcome == Outcome::Running {
        let (obs, mask) = (env.obs(), env.action_mask());
        let mut action = policy.act(&obs, &mask);
        if altar != Altar::Policy && obs[at.active] > 0.5 && (obs[at.hp] < 0.7 || obs[at.red] > 0.0)
        {
            let calm = matches!(
                action,
                ActionId::Idle | ActionId::MainAttack | ActionId::MoveLeft | ActionId::MoveRight
            );
            let away = obs[at.rel_x];
            let go = if away > 0.0 {
                ActionId::MoveRight
            } else {
                ActionId::MoveLeft
            };
            if mask[ActionId::Interact as usize] {
                action = ActionId::Interact;
            } else if altar == Altar::Rush || calm {
                let ahead = (env.world.player.facing > 0.0) == (away > 0.0);
                let dash = ahead && away.abs() > 0.17 && mask[ActionId::Dash as usize];
                action = match (dash, mask[go as usize]) {
                    (true, _) => ActionId::Dash,
                    (_, true) => go,
                    _ => action,
                };
            }
        }
        let x = env.world.player.x;
        let span = mist_at(env, x);
        inside += u32::from(span.is_some());
        let calm = matches!(
            action,
            ActionId::Idle | ActionId::MainAttack | ActionId::MoveLeft | ActionId::MoveRight
        );
        let free = calm && (mist != Mist::WhenFree || action == ActionId::MainAttack);
        if mist != Mist::Policy && free {
            let width = env.config().boss.arena_width;
            if let Some((l, r)) = span {
                let right = l <= 20.0 || (r < width - 20.0 && r - x < x - l);
                let far = if right { r - x } else { x - l };
                let ahead = (env.world.player.facing > 0.0) == right;
                let go = if right {
                    ActionId::MoveRight
                } else {
                    ActionId::MoveLeft
                };
                if ahead && far > 130.0 && mask[ActionId::Dash as usize] {
                    action = ActionId::Dash;
                } else if mask[go as usize] {
                    action = go;
                }
            } else if mist == Mist::Avoid {
                let side = match action {
                    ActionId::MoveRight => 1.0,
                    ActionId::MoveLeft => -1.0,
                    _ => 0.0,
                };
                if side != 0.0 && mist_at(env, x + side * 25.0).is_some() {
                    action = ActionId::Idle;
                }
            }
        }
        env.step(action);
        altars += env.world.stats.altars;
        lost += env.world.stats.lost;
    }
    let left = env.world.boss_hp_ratio(env.config()) as f64;
    [
        f64::from(env.outcome == Outcome::Clear),
        boss - left,
        f64::from(env.world.frame - from) / 60.0,
        altars as f64,
        lost as f64,
        inside as f64 / 15.0,
    ]
}

type Rule = (Altar, Mist);

struct At {
    active: usize,
    rel_x: usize,
    hp: usize,
    red: usize,
}

fn run(cfg: Arc<Config>, bytes: &[u8], n: u64, near: bool, rule: Rule, at: &At) -> Vec<[f64; 6]> {
    let mut rows = vec![[0.0; 6]; n as usize];
    let chunk = n.div_ceil(THREADS) as usize;
    thread::scope(|s| {
        for (t, part) in rows.chunks_mut(chunk).enumerate() {
            let cfg = cfg.clone();
            s.spawn(move || {
                let mut policy = MlpPolicy::from_bytes(bytes).unwrap();
                for (i, row) in part.iter_mut().enumerate() {
                    let k = (t * chunk + i) as u64;
                    let mut env = SimEnv::new(cfg.clone(), SEED + k);
                    if near {
                        env.reset_at(SEED + k, 0.3 + 0.1 * (k % 6) as f64);
                        env.start_near_altar(AltarStart {
                            player_hp: 0.3 + 0.1 * (k / 6 % 3) as f32,
                            skulls: 2 + (k / 18 % 4) as u32,
                            missing: 0,
                        });
                    }
                    *row = fight(&mut env, &mut policy, rule, at);
                }
            });
        }
    });
    rows
}

fn show(name: &str, rows: &[[f64; 6]], base: Option<&[[f64; 6]]>) {
    let n = rows.len() as f64;
    let mean = |i: usize| rows.iter().map(|r| r[i]).sum::<f64>() / n;
    print!(
        "{name:<18} 클리어 {:5.1}%  깎은 HP {:5.1}%  버틴 {:4.0}초  제단 {:.2}  목숨 손실 {:.2}  안개 속 {:.1}초",
        100.0 * mean(0),
        100.0 * mean(1),
        mean(2),
        mean(3),
        mean(4), mean(5)
    );
    if let Some(base) = base {
        // 같은 시드끼리의 차이와 표준오차
        for (i, unit, scale) in [(1, "%p", 100.0), (2, "초", 1.0)] {
            let d: Vec<f64> = rows
                .iter()
                .zip(base)
                .map(|(a, b)| scale * (a[i] - b[i]))
                .collect();
            let m = d.iter().sum::<f64>() / n;
            let var = d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
            print!("  {m:+.1}±{:.1}{unit}", (var / n).sqrt());
        }
    }
    println!();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let bytes = std::fs::read(&args[0]).expect("정책 파일");
    let n: u64 = args[1].parse().expect("전투 수");
    let env = EnvDef {
        damage_mult: args[2].parse().expect("배율"),
        ..EnvDef::default()
    };
    let cfg = Config::builtin("basic", None, env).unwrap();
    let layout = sim_core::obs_layout(&Arc::new(cfg.clone()));
    let find = |name: &str| {
        let row = layout.iter().find(|r| r.name == name);
        row.expect("관측 이름").start
    };
    let at = At {
        active: find("altar_active"),
        rel_x: find("altar_rel_x"),
        hp: find("hp_ratio"),
        red: find("red_skulls"),
    };
    if args[3] == "altar" {
        let go = |altar| {
            run(
                Arc::new(cfg.clone()),
                &bytes,
                n,
                true,
                (altar, Mist::Policy),
                &at,
            )
        };
        let base = go(Altar::Policy);
        show("정책 그대로", &base, None);
        show("틈날 때 제단으로", &go(Altar::Careful), Some(&base));
        show("바로 제단으로", &go(Altar::Rush), Some(&base));
        return;
    }
    if args[3] == "mist" {
        let go = |rule| run(Arc::new(cfg.clone()), &bytes, n, false, rule, &at);
        let base = go((Altar::Policy, Mist::Policy));
        show("정책 그대로", &base, None);
        for (name, rule) in [
            ("때릴 틈에만 나옴", (Altar::Policy, Mist::WhenFree)),
            ("안개에서 나옴", (Altar::Policy, Mist::Leave)),
            ("들어가지도 않음", (Altar::Policy, Mist::Avoid)),
            ("제단으로 감", (Altar::Rush, Mist::Policy)),
        ] {
            show(name, &go(rule), Some(&base));
        }
        return;
    }
    type Edit = (&'static str, fn(&mut Config));
    let edits: [Edit; 11] = [
        ("그대로", |_| {}),
        ("독 안개", |c| {
            c.boss.mist.as_mut().unwrap().damage_per_second = 0.0
        }),
        ("보스 10% 공격", |c| {
            for p in &mut c.boss.patterns {
                if p.damage < 0.15 {
                    p.damage = 0.0;
                }
            }
        }),
        ("보스 투사체", |c| {
            for p in &mut c.boss.patterns {
                p.shots.iter_mut().for_each(|s| s.damage = 0.0);
            }
        }),
        ("보스 20~50% 공격", |c| {
            for p in &mut c.boss.patterns {
                if p.damage >= 0.15 {
                    p.damage = 0.0;
                }
            }
        }),
        // 피해가 0이면 위험 범위가 관측에서도 사라지므로 아주 작게 남긴다
        ("쓰러진 잔영의 몸", |c| {
            for m in &mut c.boss.minions {
                m.downed_touch_damage = m.downed_touch_damage.min(1e-6);
            }
        }),
        ("쓰러진 잔영의 몸 2배", |c| {
            for m in &mut c.boss.minions {
                m.downed_touch_damage *= 2.0;
            }
        }),
        ("소환수의 공격", |c| {
            for m in &mut c.boss.minions {
                for p in &mut m.patterns {
                    p.damage = 0.0;
                    p.shots.iter_mut().for_each(|s| s.damage = 0.0);
                }
            }
        }),
        ("소환수", |c| {
            for m in &mut c.boss.minions {
                m.downed_touch_damage = m.downed_touch_damage.min(1e-6);
                for p in &mut m.patterns {
                    p.damage = 0.0;
                    p.shots.iter_mut().for_each(|s| s.damage = 0.0);
                }
            }
        }),
        ("영혼 조각", |c| {
            if let GimmickDef::VerusHilla(g) = &mut c.boss.gimmick {
                g.threads.fragments.damage = 0.0;
            }
        }),
        ("붉은 실", |c| {
            if let GimmickDef::VerusHilla(g) = &mut c.boss.gimmick {
                g.threads.volley_cooldown = u32::MAX / 4;
            }
        }),
    ];
    let mut base = None;
    // 이름을 더 주면 그 원인만 잰다
    let wanted =
        |name: &str| args.len() == 4 || name == "그대로" || args[4..].iter().any(|a| a == name);
    for (name, edit) in edits.into_iter().filter(|e| wanted(e.0)) {
        let mut c = cfg.clone();
        edit(&mut c);
        let rows = run(
            Arc::new(c),
            &bytes,
            n,
            false,
            (Altar::Policy, Mist::Policy),
            &at,
        );
        show(name, &rows, base.as_deref());
        base.get_or_insert(rows);
    }
}
