#!/usr/bin/env bash
# Instalación inicial para usuario normal con sudo, Ubuntu 24.04 y Python 3.12.
# Uso: bash scripts/setup_ubuntu.sh. No ejecutar rutinariamente al entrar por SSH.
# Instala paquetes del sistema, prepara .venv, compila Craftium y exporta versiones.
# Requiere red; los rangos de dependencias se resuelven durante esta instalación.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$(id -u)" -eq 0 ]; then
  echo 'Ejecutar como usuario normal; sudo se utiliza solo para apt.' >&2
  exit 1
fi
sudo apt-get update
sudo apt-get install -y git python3.12-venv python3.12-dev build-essential cmake \
  libpng-dev libjpeg-dev libgl1-mesa-dev libsqlite3-dev libogg-dev libvorbis-dev \
  libopenal-dev libcurl4-gnutls-dev libfreetype6-dev zlib1g-dev libgmp-dev \
  libjsoncpp-dev libzstd-dev libluajit-5.1-dev gettext libsdl2-dev mesa-utils
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
# PyTorch publica ruedas con sus bibliotecas CUDA; no instalar un driver Linux.
.venv/bin/python -m pip install 'torch>=2.6,<3'
.venv/bin/python -m pip install -e '.[test]'
bash scripts/build_craftium.sh
# El lock excluye paquetes locales; estos se reconstruyen desde su código/revisión.
.venv/bin/python -m pip freeze --exclude craftium --exclude rl-navigation > requirements.lock.txt
.venv/bin/python -m rl_navigation.smoke --doctor
