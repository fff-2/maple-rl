#!/usr/bin/env bash
# 시간 초과로 끝나면 둘 다 점수를 잃게 하고 이어 배운다 (보고서 D.6)
# 사용법: bash duel/stall.sh <이름> <벌점> <출발 모델> <스텝> <손님 모델...>
set -euo pipefail
name=$1 stall=$2 start=$3 steps=$4; shift 4
exec .venv/bin/python -m duel.train "$name" --init "$start" --stall "$stall" --guests "$@" \
  --steps "$steps" --share .35 .3 .15 .2 --entropy .01 .01 --lr 1.5e-4 1.5e-4 \
  --late 11 20 --varied .4 --eval-every 5e7 --threads 4 --sim-repo ../maple
