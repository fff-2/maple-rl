# maple-rl

메이플스토리 보스 "진 힐라"를 2D로 옮긴 시뮬레이터 [maple-sim](https://github.com/fff-2/maple-sim)에서, 보스를 잡는 AI를 강화학습(MaskablePPO)으로 가르친다. 학습 코드와 실험 기록이 있다.

**[▶ 배운 AI가 싸우는 모습 보기](https://fff-2.github.io/maple-sim/)** (첫 화면에서 **AI 플레이 보기**)

[![AI가 진 힐라와 싸우는 화면](https://raw.githubusercontent.com/fff-2/maple-sim/main/docs/images/battle.webp)](https://fff-2.github.io/maple-sim/)

## 결과

| 시작 해골(목숨) | 5개 | 4개 | 3개 | 2개 |
| --- | --- | --- | --- | --- |
| 익스트림 승률 | **99.9%** | 98.9% | 95.3% | 88.0% |

- 기본 캐릭터, 데미지 1.5배. 학습에 쓰지 않은 시드로 쟀다. 해골 5개는 2,048판, 나머지는 1,024판씩이다. 원래 보스전은 해골 5개로 시작한다.
- 1.5배는 쉬지 않고 때리면 약 390초에 잡는 난도다. 제한시간은 600초다.
- 같은 모델이 1.2배에서는 하드 97.6%, 익스트림 89.1%를 이긴다. 1.1배는 따로 가르쳐도 0.6%였고, 거의 모두 시간 초과로 졌다.
- 화면에 보이는 정보에 더해, 행동마다 위험에 언제 닿는지 시뮬레이터가 계산한 값도 받는다.

무엇이 통했고 무엇이 통하지 않았는지는 **[실험 보고서](experiments/README.md)**에 있다.

## 문서

| 문서 | 내용 |
| --- | --- |
| [실험 보고서](experiments/README.md) | 결과, 통한 것과 통하지 않은 것, 방법, 절 찾아보기 |
| [실험 흐름](experiments/LOG.md) | 왜 했고 무엇이 나왔는지 시간 순서로 |
| [참고 문헌](experiments/REFERENCES.md) | 읽은 논문과 자료 |
| [게임 규칙](https://github.com/fff-2/maple-sim/blob/main/docs/README.md) | 보스와 직업의 규칙, 수치 (maple-sim) |

## 설치

[uv](https://docs.astral.sh/uv/)와 Rust가 필요하다.

```bash
git clone --recurse-submodules https://github.com/fff-2/maple-rl.git
cd maple-rl && uv sync
```

## 사용

```bash
uv run python train_ppo.py --steps 500000 --name smoke          # 학습. 결과는 runs/smoke/
uv run tensorboard --logdir runs                                # 학습 곡선
uv run python evaluate.py runs/smoke/best.zip --damage-mult 3   # 모델, 규칙 봇, 무작위 행동의 성적
uv run pytest tests
```

- 위의 짧은 학습은 설치 확인용이다. 50만 스텝으로는 이기지 못한다.
- `--damage-mult`는 플레이어가 주는 피해의 배율이고 높을수록 쉽다. 기본값이 학습은 3배, 평가는 1배이므로 평가할 때는 학습한 배율을 적는다.
- `--job adele`로 직업을 바꾼다.
- 학습한 모델(`runs/`)은 저장소에 없다. 웹에서 쓰는 가중치는 maple-sim의 [`web/ai/basic.bin`](https://github.com/fff-2/maple-sim/tree/main/web/ai)이다.

## 폴더

```text
train_ppo.py      학습
evaluate.py       정해진 시드로 평가
core/             환경 연결, 신경망, 좌우 뒤집기
tools/            모델 파일을 다루는 도구
methods/          실험에서 써 본 방법
experiments/      보고서, 기록, 원본 수치, 진단 스크립트
tests/
sim/              시뮬레이터 (maple-sim submodule)
```

`tools/`는 `uv run python -m tools.widen`처럼 실행한다.

| 도구 | 하는 일 |
| --- | --- |
| `tools/widen.py` | 관측이나 행동이 늘어난 뒤 예전 모델을 넓히기 |
| `tools/export_actor.py` | 웹에서 읽는 가중치 파일 만들기 |
| `tools/win_chance.py` | 웹에 나오는 예상 승률의 신경망 |
| `tools/grow.py` | 모델의 실력을 크기나 입력이 다른 모델로 옮기기 |

| 방법 | 하는 일 | 보고서의 절 |
| --- | --- | --- |
| `methods/expert.py`, `coach.py`, `taught.py`, `correct.py` | 앞일을 미리 해 보고 찾은 행동을 가르치기 | 3.28, 3.29, 3.33, 3.52 |
| `methods/focus.py` | 예측이 크게 틀린 곳을 골라 연습하기 | 3.48 |
| `methods/altar_rule.py` | 제단을 쓰는 손 규칙 | 3.44~3.47 |

## 시뮬레이터 바꾸기

게임 규칙은 이 저장소에 두지 않는다. `sim/`이 maple-sim을 가리키는 submodule이다.

```bash
git submodule update --remote sim            # maple-sim의 최신 커밋으로
uv sync                                      # 바인딩을 다시 빌드
git add sim && git commit -m "Update simulator"
```

학습에 쓴 시뮬레이터 커밋은 `runs/<이름>/config.json`의 `sim_commit`에 남는다. 관측이나 행동이 맨 뒤에 늘어났으면 `tools/widen.py`로 예전 모델을 넓혀 이어 배운다. 순서나 뜻이 바뀌었으면 쓸 수 없다.
