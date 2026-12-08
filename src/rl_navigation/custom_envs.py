"""Entornos propios derivados de Craftium Room: RoomObstaculos y RoomDistractor.

El repositorio guarda solo lo que cambia respecto de Room, en
craftium-envs-custom/<entorno>/ (hoy, mods/craftium_env/init.lua). La carpeta completa
que Craftium necesita (games/, mods/, worlds/, ~12 MB) se arma una vez copiando Room
del paquete instalado y poniendo encima los archivos del repositorio. Se guarda en
~/.cache/rl-navigation/craftium-envs/<entorno>-<hash>; el hash cambia si se edita un
archivo del entorno, así que una edición nunca reutiliza una copia vieja.
La variable RL_NAV_ENVS_CACHE cambia esa carpeta.

Los ids usan el prefijo Craftium/ a propósito: training.py y evaluation.py tratan como
entorno de Craftium (entornos en paralelo, evaluación sparse) a todo id que empiece así.
Se registran con los mismos wrappers y kwargs que Craftium/Room-v0, salvo env_dir.

Uso: environments.make_env llama register_custom_envs() después de import craftium.
"""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

import gymnasium as gym

BASE_ENV_ID = "Craftium/Room-v0"
CUSTOM_ENVS = {
    "Craftium/RoomObstaculos-v0": "room-obstaculos",
    "Craftium/RoomDistractor-v0": "room-distractor",
}
OVERLAY_ROOT = Path(__file__).resolve().parents[2] / "craftium-envs-custom"


def cache_root():
    """Carpeta donde se arman los entornos (RL_NAV_ENVS_CACHE o ~/.cache/...)."""
    default = Path.home() / ".cache" / "rl-navigation" / "craftium-envs"
    return Path(os.environ.get("RL_NAV_ENVS_CACHE", default))


def overlay_hash(overlay):
    """Hash corto del contenido y las rutas relativas de los archivos del entorno."""
    digest = hashlib.sha256()
    for path in sorted(p for p in Path(overlay).rglob("*") if p.is_file()):
        digest.update(path.relative_to(overlay).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def build_env_dir(name, base_dir, overlay_root=OVERLAY_ROOT, cache=None):
    """Devolver la carpeta del entorno name; armarla si no existe.

    Copia base_dir (Room instalado) y encima overlay_root/name. Es seguro con varios
    procesos a la vez: cada uno arma en una carpeta temporal y la renombra; si otro
    ganó la carrera, se descarta la copia propia.
    Raises:
        FileNotFoundError: falta la carpeta del entorno o la de Room.
    """
    overlay = Path(overlay_root) / name
    if not overlay.is_dir():
        raise FileNotFoundError(f"No existe {overlay}: ¿PYTHONPATH apunta al src/ de este repositorio?")
    if not Path(base_dir).is_dir():
        raise FileNotFoundError(f"No existe el entorno base {base_dir}")
    cache = Path(cache) if cache is not None else cache_root()
    target = cache / f"{name}-{overlay_hash(overlay)}"
    if target.is_dir():
        return target
    cache.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=cache))
    try:
        built = staging / "env"
        shutil.copytree(base_dir, built, symlinks=False)
        shutil.copytree(overlay, built, dirs_exist_ok=True)
        try:
            built.rename(target)
        except OSError:
            if not target.is_dir():  # otro error, no una carrera con otro proceso
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target


def register_custom_envs():
    """Registrar los entornos propios en Gymnasium (una vez por proceso).

    Requiere que Craftium esté importado: copia el registro de Craftium/Room-v0.
    """
    base = gym.spec(BASE_ENV_ID)
    base_dir = base.kwargs["env_dir"]
    for env_id, name in CUSTOM_ENVS.items():
        if env_id in gym.registry:
            continue
        gym.register(
            id=env_id,
            entry_point=base.entry_point,
            additional_wrappers=base.additional_wrappers,
            kwargs={**base.kwargs, "env_dir": str(build_env_dir(name, base_dir))},
        )
