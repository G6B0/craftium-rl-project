#!/usr/bin/env bash
# Compilar e instalar Craftium en la revisión fijada, con submódulos y recursos.
# Uso: bash scripts/build_craftium.sh desde un Ubuntu preparado con .venv.
# Descarga en vendor/, compila con cuatro trabajos e instala en la venv del proyecto.
# No tocar sources/. Modifica el empaquetado de la copia local de terceros en vendor/.
# Si vendor/craftium tiene otra revisión, aborta para no sobrescribirla.
set -euo pipefail
cd "$(dirname "$0")/.."
ref=8eb8707cb756df47e76131a0058ab724d2383c76
mkdir -p vendor
if [ ! -d vendor/craftium ]; then
  git init vendor/craftium
  git -C vendor/craftium remote add origin https://github.com/mikelma/craftium.git
  git -C vendor/craftium fetch --depth 1 origin "$ref"
  git -C vendor/craftium checkout --detach "$ref"
fi
test "$(git -C vendor/craftium rev-parse HEAD)" = "$ref" || {
  echo 'La revisión local de Craftium no coincide; no se sobrescribirá.' >&2; exit 1;
}
git -C vendor/craftium submodule update --init --recursive --depth 1
# La receta upstream build_craftium.sh contiene rutas /usr/lib64 de manylinux.
# En Ubuntu usamos el descubrimiento SDL2 de CMake, sin ese parche específico de RPM.
cmake -S vendor/craftium -B vendor/craftium/build \
  -DRUN_IN_PLACE=TRUE -DCMAKE_BUILD_TYPE=Release -DUSE_SDL2_SHARED=TRUE
cmake --build vendor/craftium/build --parallel 4
mkdir -p vendor/craftium/craftium/luanti
# Incluir los recursos del motor en el paquete Python: importar no basta para jugar.
for entry in bin builtin client fonts locale textures; do
  cp -a "vendor/craftium/$entry" vendor/craftium/craftium/luanti/
done
cp -a vendor/craftium/craftium-envs vendor/craftium/craftium/
cat > vendor/craftium/MANIFEST.in <<'MANIFEST'
recursive-include craftium/luanti *
recursive-include craftium/craftium-envs *
MANIFEST
.venv/bin/python -m pip install ./vendor/craftium
# Guardar la revisión efectiva como evidencia de la instalación.
mkdir -p results
git -C vendor/craftium rev-parse HEAD > results/craftium-revision.txt
