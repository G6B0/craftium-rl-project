#!/usr/bin/env bash
# Copia RUN_DIR/checkpoint.pt a RUN_DIR/snapshots/ cada vez que cambia, hasta que aparece
# RUN_DIR/evaluation.json (fin del entrenamiento). training.py sobrescribe checkpoint.pt,
# así que esto permite hacer videos de progresión con scripts/video_agente.py.
#
# Uso, en otra terminal o en segundo plano mientras corre rl_navigation.training:
#   bash scripts/guardar_snapshots.sh results/<corrida> &
set -u
RUN_DIR=${1:?uso: bash scripts/guardar_snapshots.sh RUN_DIR}
mkdir -p "$RUN_DIR/snapshots"
last=""
while [ ! -f "$RUN_DIR/evaluation.json" ]; do
  if [ -f "$RUN_DIR/checkpoint.pt" ]; then
    m=$(stat -c %Y "$RUN_DIR/checkpoint.pt")
    if [ "$m" != "$last" ]; then
      sleep 3   # dejar terminar la escritura
      cp "$RUN_DIR/checkpoint.pt" "$RUN_DIR/snapshots/ckpt-$m.pt"
      last=$m
    fi
  fi
  sleep 10
done
