# maple-rl

[maple-sim](https://github.com/fff-2/maple-sim)(메이플 보스 시뮬레이터)에서 보스를 잡는 AI를 MaskablePPO로 학습한다. 직업과 보스의 규칙은 [시뮬레이터 문서](https://github.com/fff-2/maple-sim/blob/main/docs/README.md)에 있다. 시뮬레이터는 `sim/` submodule이며, 이 저장소에는 게임 규칙을 두지 않는다.

## 설치
[uv](https://docs.astral.sh/uv/)와 Rust가 필요하다.
```bash
git clone --recurse-submodules https://github.com/fff-2/maple-rl.git
cd maple-rl && uv sync
```

## 사용
```bash
uv run python train_ppo.py --steps 500000 --name smoke   # 학습. 결과는 runs/smoke/
uv run tensorboard --logdir runs                         # 학습 곡선
uv run python evaluate.py runs/smoke/best.zip            # 무작위, 규칙 봇과 비교
uv run pytest tests
```

`--job adele`로 직업을, `--damage-mult`로 난이도를 바꾼다(높을수록 쉽다).

## 실험 기록
학습 실험의 설정, 결과, 분석은 [실험 보고서](experiments/README.md)에 있다.

## 시뮬레이터 바꾸기
```bash
git submodule update --remote sim            # maple-sim의 최신 커밋으로
uv sync                                      # 바인딩을 다시 빌드
git add sim && git commit -m "Update simulator"
```
학습에 쓴 시뮬레이터 커밋은 `runs/<이름>/config.json`의 `sim_commit`에 남는다. 관측이나 액션이 바뀐 시뮬레이터에서는 예전 모델을 쓸 수 없다.
