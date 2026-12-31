# maple-rl

한국어 · [English](README.en.md) · [日本語](README.ja.md)

진 힐라를 잡는 AI를 강화학습으로 키우는 저장소입니다. 게임은 메이플스토리 보스전을 2D로 만든 [maple-sim](https://github.com/fff-2/maple-sim)을 쓰고, 알고리즘은 MaskablePPO입니다.

[![AI가 진 힐라와 싸우는 화면](https://raw.githubusercontent.com/fff-2/maple-sim/main/docs/images/battle.webp)](https://fff-2.github.io/maple-sim/)

학습한 AI는 [웹](https://fff-2.github.io/maple-sim/)에서 `AI 플레이 보기`를 누르면 볼 수 있습니다.

## 지금 성적

| 시작 해골 | 5개 | 4개 | 3개 | 2개 |
| --- | --- | --- | --- | --- |
| 익스트림 승률 | 99.9% | 98.9% | 95.3% | 88.0% |

기본 캐릭터, 데미지 1.5배 기준입니다. 해골은 목숨이고 원래는 5개로 시작합니다. 학습에 쓰지 않은 시드로 5개는 2,048판, 나머지는 1,024판씩 돌렸습니다.

1.5배는 쉬지 않고 때리면 390초쯤 걸리는 난이도입니다(제한시간 600초). 웹에는 이 모델을 1.2배까지 이어서 학습시킨 AI가 있고, 1.2배에서 하드 99.9%, 익스트림 98.9%를 이깁니다. 1.1배는 시간이 모자라 아직 하드 21.1%, 익스트림 3.9%입니다.

AI가 받는 입력에는 화면에 보이는 정보 말고도, 행동마다 언제 맞게 되는지 시뮬레이터가 계산한 값이 들어 있습니다.

그동안 해 본 실험은 [실험 보고서](experiments/README.md)에 정리했습니다. 시간 순서로 보려면 [실험 흐름](experiments/LOG.md), 참고한 논문은 [참고 문헌](experiments/REFERENCES.md)을 보세요.

## 설치

[uv](https://docs.astral.sh/uv/)와 Rust가 필요합니다.

```bash
git clone --recurse-submodules https://github.com/fff-2/maple-rl.git
cd maple-rl && uv sync
```

## 사용법

```bash
# 학습 (결과는 runs/smoke/에 저장)
uv run python train_ppo.py --steps 500000 --name smoke

# 학습 곡선 보기
uv run tensorboard --logdir runs

# 규칙 봇, 무작위 행동과 성적 비교
uv run python evaluate.py runs/smoke/best.zip --damage-mult 3

# 테스트
uv run pytest tests
```

50만 스텝은 설치가 잘 됐는지 보는 정도이고, 이걸로는 못 이깁니다.

`--damage-mult`는 플레이어 데미지 배율이고 높을수록 쉽습니다. 학습은 3배, 평가는 1배가 기본값이라 평가할 때는 학습한 배율을 꼭 적어 주세요. 직업은 `--job adele`처럼 바꿉니다.

학습한 모델은 저장소에 올리지 않습니다. 웹에서 쓰는 가중치만 maple-sim의 [`web/ai`](https://github.com/fff-2/maple-sim/tree/main/web/ai)에 있습니다.

## 폴더

```text
train_ppo.py      학습
evaluate.py       평가
core/             환경 연결, 신경망, 좌우 뒤집기
tools/            모델 변환 도구
methods/          실험에서 써 본 학습 방법들
experiments/      보고서와 실험 데이터
tests/
sim/              maple-sim (submodule)
```

`tools`와 `methods`에 있는 파일은 `uv run python -m tools.widen`처럼 실행합니다.

| 파일 | 하는 일 |
| --- | --- |
| `tools/widen.py` | 관측이나 행동이 늘었을 때 예전 모델을 이어 쓰게 해 줌 |
| `tools/export_actor.py` | 웹용 가중치 파일로 변환 |
| `tools/win_chance.py` | 웹에 표시되는 예상 승률 모델 |
| `tools/grow.py` | 다른 크기의 모델로 옮기기 (증류) |
| `methods/expert.py`, `coach.py`, `taught.py`, `correct.py` | 몇 초 앞을 미리 돌려 보고 찾은 행동을 가르치기 |
| `methods/focus.py` | TD-error가 큰 상황을 골라 연습하기 |
| `methods/altar_rule.py` | 제단을 쓰는 규칙 |

## 시뮬레이터 업데이트

게임 규칙은 전부 maple-sim에 있습니다. 새 버전을 쓰려면 submodule을 올리고 다시 빌드하면 됩니다.

```bash
git submodule update --remote --merge sim   # sim의 main을 최신으로
uv sync
git add sim && git commit -m "Update simulator"
```

모델마다 어떤 버전으로 학습했는지는 `runs/<이름>/config.json`의 `sim_commit`에 남습니다. 관측이나 행동이 뒤에 추가된 정도면 `tools/widen.py`로 예전 모델을 이어서 학습할 수 있지만, 순서나 의미가 바뀌었다면 새로 학습해야 합니다.
