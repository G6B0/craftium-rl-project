#!/usr/bin/env bash
# Preparación inicial específica de Gabriel, ejecutada como root dentro de Ubuntu.
# Crea /home/gabriel/rl-navigation solo si no existe; no sincroniza copias posteriores.
# Instala dependencias como root y ejecuta pip/compilación como gabriel.
# No crea las cuentas de compañeros, el grupo rlteam ni configura acceso SSH.
set -euo pipefail
# Ejecutar como root únicamente en la distribución Ubuntu recién instalada.
test "$(id -u)" -eq 0
if ! id gabriel >/dev/null 2>&1; then
  useradd --create-home --shell /bin/bash gabriel
fi
target=/home/gabriel/rl-navigation
source_dir=$(cd "$(dirname "$0")/.." && pwd)
if [ ! -e "$target" ]; then
  cp -a "$source_dir" "$target"
  chown -R gabriel:gabriel "$target"
fi
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y git python3.12-venv python3.12-dev \
  build-essential cmake libpng-dev libjpeg-dev libgl1-mesa-dev libsqlite3-dev \
  libogg-dev libvorbis-dev libopenal-dev libcurl4-gnutls-dev libfreetype6-dev \
  zlib1g-dev libgmp-dev libjsoncpp-dev libzstd-dev libluajit-5.1-dev gettext \
  libsdl2-dev mesa-utils
runuser -u gabriel -- bash -c 'cd /home/gabriel/rl-navigation && python3.12 -m venv .venv && .venv/bin/python -m pip install --upgrade pip setuptools wheel && .venv/bin/python -m pip install -e ".[test]" && bash scripts/build_craftium.sh && .venv/bin/python -m pip freeze --exclude craftium --exclude rl-navigation > requirements.lock.txt && .venv/bin/python -m rl_navigation.smoke --doctor'
