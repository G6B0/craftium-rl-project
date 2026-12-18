#!/bin/bash
# Corridas finales de Room (parte de Kaori y Joaquín), corridas en el PC de Gabriel, una tras otra.
# Usa la misma copia fija del repo que las corridas custom (~/runs/entornos-custom, ba2430d,
# idéntico a main 385af58) y guarda en results/final/room. Relanzarlo es seguro: experiments.py
# salta las corridas con evaluation.json y retoma las interrumpidas desde su checkpoint.
# Recompensas: por defecto sparse y shaped (12 corridas). Para sumar native (18):
#   RECOMPENSAS="native sparse shaped" bash correr_room.sh
REPO=/home/gabriel/projects/craftium-rl-project
WT=/home/gabriel/runs/entornos-custom
OUT=$REPO/results/final/room
LOG=$OUT/corridas.log
RECOMPENSAS=${RECOMPENSAS:-"sparse shaped"}
mkdir -p "$OUT"
exec >> "$LOG" 2>&1
echo "===== inicio $(date '+%F %T') | recompensas: $RECOMPENSAS ====="
if [ ! -d "$WT" ]; then
  git -C "$REPO" worktree add --detach "$WT" 385af58 || exit 1
fi
cd "$WT" || exit 1
source /home/gabriel/rl-navigation/.venv/bin/activate
export PYTHONPATH=$WT/src

lanzar() {  # algoritmo semillas...
  local alg=$1; shift
  for intento in 1 2 3; do
    echo "--- Room $alg semillas $* (intento $intento) $(date '+%F %T')"
    python -m rl_navigation.experiments --algorithm "$alg" --env Room --rewards $RECOMPENSAS \
        --seeds "$@" --output "$OUT" --run --n-envs 8 2>&1 | grep -v "Warning\|Creating Luanti"
    pendientes=$(python -m rl_navigation.experiments --algorithm "$alg" --env Room \
        --rewards $RECOMPENSAS --seeds "$@" --output "$OUT" | grep -c pendiente)
    rm -rf "$WT"/luanti-run-*
    [ "$pendientes" -eq 0 ] && return 0
    echo "quedan $pendientes pendientes; se reintenta"
  done
}

# 1. Semilla 100 de PPO y PPG (una de cada combinación lo antes posible).
for alg in ppo ppg; do lanzar $alg 100; done
# 2. Semillas 200 y 300.
for alg in ppo ppg; do lanzar $alg 200 300; done
echo "===== fin $(date '+%F %T') ====="
ls -d "$OUT"/room-* 2>/dev/null | while read d; do
  [ -f "$d/evaluation.json" ] && echo "lista: $d" || echo "FALTA: $d"; done
