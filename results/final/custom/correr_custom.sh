#!/bin/bash
# Corridas finales de los entornos custom (Gabriel), una tras otra, en orden de prioridad.
# Corre desde una copia fija del repo (~/runs/entornos-custom, commit ba2430d) y guarda en
# el repo principal. Volver a lanzarlo es seguro: experiments.py salta las corridas con
# evaluation.json y retoma las interrumpidas desde su checkpoint.
REPO=/home/gabriel/projects/craftium-rl-project
WT=/home/gabriel/runs/entornos-custom
OUT=$REPO/results/final/custom
LOG=$OUT/corridas.log
mkdir -p "$OUT"
exec >> "$LOG" 2>&1
echo "===== inicio $(date '+%F %T') ====="
if [ ! -d "$WT" ]; then
  git -C "$REPO" worktree add --detach "$WT" ba2430d || exit 1
fi
cd "$WT" || exit 1
source /home/gabriel/rl-navigation/.venv/bin/activate
export PYTHONPATH=$WT/src
# Esperar a que termine el piloto, si sigue corriendo.
while pgrep -f "pilot_ppo.yaml" > /dev/null; do sleep 30; done
echo "piloto terminado $(date '+%F %T')"

lanzar() {  # entorno algoritmo semillas...
  local env=$1 alg=$2; shift 2
  for intento in 1 2 3; do
    echo "--- $env $alg semillas $* (intento $intento) $(date '+%F %T')"
    python -m rl_navigation.experiments --algorithm "$alg" --env "$env" --rewards sparse shaped \
        --seeds "$@" --output "$OUT" --run --n-envs 8 2>&1 | grep -v "Warning\|Creating Luanti"
    pendientes=$(python -m rl_navigation.experiments --algorithm "$alg" --env "$env" \
        --rewards sparse shaped --seeds "$@" --output "$OUT" | grep -c pendiente)
    rm -rf "$WT"/luanti-run-*
    [ "$pendientes" -eq 0 ] && return 0
    echo "quedan $pendientes pendientes; se reintenta"
  done
}

# 1. Semilla 100 de las 8 combinaciones.
for env in RoomObstaculos RoomDistractor; do
  for alg in ppo ppg; do lanzar $env $alg 100; done
done
# 2. Semillas 200 y 300 de RoomObstaculos.  3. Semillas 200 y 300 de RoomDistractor.
for env in RoomObstaculos RoomDistractor; do
  for alg in ppo ppg; do lanzar $env $alg 200 300; done
done
echo "===== fin $(date '+%F %T') ====="
for env in roomobstaculos roomdistractor; do
  ls -d "$OUT"/$env-* 2>/dev/null | while read d; do
    [ -f "$d/evaluation.json" ] && echo "lista: $d" || echo "FALTA: $d"; done
done
