# GRU와 MLP를 같은 조건에서 배운다. 사용법: bash compare.sh <시드> [앞 스텝] [전체 스텝]
# GRU의 중간 평가는 한 번에 2분쯤 걸려 둘 다 5,000만마다만 한다
# 저장소의 최상위에서, PYTHONPATH=runs/duel/pkg를 주고 돌린다
set -e
seed=$1 first=${2:-3e7} all=${3:-1.3e8}
py=.venv/bin/python runs=runs/duel
guests="$runs/hunt_new/last.pt $runs/hunt_copy/last.pt $runs/league_hunt02/last.pt $runs/league_hunt03/last.pt"
# 표의 반은 평가용으로 남긴다. 한 번에 찾은 16개는 서로 닮아 함께 나눈다
[ -f $runs/cmp_seen.npy ] || $py -c "
import numpy as np
t = np.load('$runs/league/tables.npy')
half = np.arange(len(t)) // 16 % 2
np.save('$runs/cmp_seen.npy', t[half == 0])
np.save('$runs/cmp_unseen.npy', t[half == 1])"
for kind in mlp gru; do
  name=cmp_${kind}_s$seed
  shape="--hidden 256 256"
  [ $kind = gru ] && shape="--hidden 256 --gru 128"
  # 봇만
  $py -m duel.train $name --seed $seed --share 0 0 1 --steps $first $shape --eval-every 5e7
  # 봇 + 예전의 나(반은 손님) + 표
  cp $runs/cmp_seen.npy $runs/$name/tables.npy
  $py -m duel.train $name --resume --share 0 0.5 0.25 0.25 --guests $guests --steps $all
done
# 배우지 않은 상대까지 라운드마다 견준다
$py -m duel.arena $runs/cmp_{mlp,gru}_s$seed/last.pt --rounds 4096 --foes Mix:20 Jump Turtle Counter \
  $runs/league_hunt04/last.pt $runs/league_hunt05/last.pt $runs/league/last.pt $runs/cmp_unseen.npy
# 단순한 방법 하나로 얼마나 이길 수 있는지 (낮을수록 좋다)
$py -m duel.simple $runs/cmp_{mlp,gru}_s$seed/last.pt
# 저마다를 노린 사냥꾼. MLP와 GRU 두 모양으로 처음부터
for kind in mlp gru; do
  for shape in "--hidden 256 256" "--hidden 256 --gru 128"; do
    n=cmp_hunt_${kind}_s${seed}_by$(echo $shape | tr -dc 0-9)
    $py -m duel.train $n --hunt $runs/cmp_${kind}_s$seed/last.pt --steps 2.5e7 --seed $seed $shape --eval-every 0
    $py -m duel.arena $runs/$n/last.pt --foes $runs/cmp_${kind}_s$seed/last.pt Mix:20 --rounds 4096
  done
done
