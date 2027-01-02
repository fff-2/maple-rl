#!/usr/bin/env bash
# 다 배운 모델에서 갈라져, GRU를 넣은 것과 넣지 않은 것을 같은 조건으로 이어 배운다 (보고서 D.5)
# 사용법: bash duel/compare_memory.sh <gru|mlp> <출발 모델> <스텝> <손님 모델...>
set -euo pipefail
kind=$1 start=$2 steps=$3; shift 3
if [[ $kind == gru ]]; then name=gru_mem shape=(--gru 128 --skip); else name=gru_mem_mlp shape=(--gru 0); fi
exec .venv/bin/python -m duel.train "$name" --init "$start" --hidden 256 256 "${shape[@]}" \
  --guests "$@" --steps "$steps" --share .35 .3 .15 .2 --entropy .01 .01 --lr 1.5e-4 1.5e-4 \
  --late 11 20 --varied .4 --eval-every 5e7 --threads 4 --sim-repo ../maple
