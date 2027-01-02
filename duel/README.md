# 대전 AI 학습

기본 캐릭터의 1대1 대전을 배우는 PPO입니다. 명령은 모두 저장소의 최상위 폴더에서 실행합니다.
시뮬레이터는 `sim/`(maple-sim)을 씁니다. 다른 폴더의 것을 쓰면 아래 명령의 `sim`을 그 경로로 바꾸고, 학습할 때 `--sim-repo`로 알립니다.

- 지금까지의 결과와 학습한 순서: [대전 보고서](../experiments/report/08-duel.md)
- 웹에 있는 모델의 전체 설정: [`league_config.json`](../experiments/data/duel/league_config.json)

## 설치

먼저 [저장소의 설치](../README.md#설치)를 마칩니다.

대전이 들어간 `maple_sim`을 `runs/duel/pkg`에 따로 둡니다. 보스전 학습이 쓰는 `.venv`는 바뀌지 않습니다.
Rust 코드나 `data/duel.json`을 고치면 다시 합니다. 학습하는 중에는 하지 않습니다.

```bash
out=$(mktemp -d)
CARGO_BUILD_JOBS=6 uv build --wheel --python .venv/bin/python --out-dir "$out" sim/crates/py_env
uv pip install --python .venv/bin/python --target runs/duel/pkg --no-deps --reinstall "$out"/*.whl
export PYTHONPATH=runs/duel/pkg    # 아래 명령에 모두 필요합니다
.venv/bin/python -m pytest duel/tests
```

## 실행

`uv run`은 `.venv`를 고칠 수 있어 `.venv/bin/python`을 바로 씁니다.

```bash
# 봇만 상대로 (기준선)
.venv/bin/python -m duel.train base --share 0 0 1 --steps 1e7
# 지금의 나 50%, 예전의 나 30%, 봇 20%
.venv/bin/python -m duel.train main --steps 1e8
# 멈춘 곳부터. Ctrl+C나 kill로 멈추면 저장하고 끝납니다
.venv/bin/python -m duel.train main --resume
# 약점을 찾는 사냥꾼. --init을 주면 그 모델에서 시작합니다
.venv/bin/python -m duel.train hunt --hunt runs/duel/main/last.pt --steps 2.5e7
# 사냥꾼을 상대로 더 배우기. 예전의 나가 맡는 환경의 반은 늘 --guests의 모델입니다
.venv/bin/python -m duel.train main --resume --guests runs/duel/hunt/last.pt --steps 1.5e8

# 위의 둘을 번갈아 되풀이합니다. 단순한 방법(tables.py)도 상대로 넣고, AI가 강해지는 만큼 고칩니다
.venv/bin/python -m duel.league main --hunters runs/duel/hunt/last.pt --turns 4
# league를 더 나아지지 않을 때까지 되풀이합니다
.venv/bin/python -m duel.grow main --hunters runs/duel/hunt/last.pt
# 사람이 쓸 만한 단순한 방법으로 얼마나 이길 수 있는지 찾습니다
.venv/bin/python -m duel.simple runs/duel/main/last.pt

# 합격표, 웹에 올릴 파일, 그래프
.venv/bin/python -m duel.evaluate runs/duel/main/last.pt --rounds 2048
.venv/bin/python -m duel.export runs/duel/main/last.pt --out runs/duel/main/duel.bin
.venv/bin/tensorboard --logdir runs/duel
```

`--late`는 상대를 늦게 보는 틱의 범위입니다. `duel.train`은 15틱, `duel.league`는 경기마다 11~20틱에서 뽑는 것이 기본입니다.

결과는 `runs/duel/<이름>/`에 남습니다: `config.json`(설정, 커밋, 시뮬레이터 해시), `eval.jsonl`, `last.pt`, `snaps/`, `foes/`, `tb/`.
`--hunt`와 `--guests`의 모델은 시작할 때 `foes/`에 베껴 둡니다. 원본이 바뀌어도 상대는 그대로입니다.
대전 규칙(`data/duel.json`)이 다른 모델과 싸우면 주의가 나오고 결과의 `other_rules`에 남습니다.

## 예상 승률

자료는 시뮬레이터의 `examples/duel_win_data`가 만듭니다. 방법에는 봇의 이름이나 `duel.export`로 뽑은 파일을 적습니다.

```bash
(cd sim && cargo build --release -p sim_core --example duel_win_data)
data=sim/target/release/examples/duel_win_data
# play <출력> <라운드> <시드> <스레드> <방법>...
$data play train.bin 120000 2000000 6 a.bin b.bin
$data play test.bin 15000 51000000 6 c.bin
.venv/bin/python -m duel.win train.bin --test test.bin --hidden 32 32 --out duel_win.bin
# 정식 라운드에서 실제와 맞는지
$data check duel_win.bin 12000 778000000 6 c.bin
```

`bash duel/compare.sh 0`은 GRU와 MLP를 같은 조건으로 견준 실험입니다(D.2절).

## 속도

RTX 5060 Ti와 Ryzen 5 9600에서 봇만 상대하면 초당 약 34만 스텝, 기본 비율이면 36만~45만 스텝입니다.
메모리는 약 2GB, 그래픽 메모리는 1GB 안팎을 씁니다. 다른 작업이 CPU를 쓰면 초당 10만까지 떨어집니다.
시뮬레이터의 스레드(`--threads`)는 4개가 가장 빨랐고 12개는 오히려 느렸습니다.
