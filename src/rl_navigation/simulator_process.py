"""Preparar el proceso Luanti de Craftium: parche de reloj y render por GPU en WSL2.

Craftium resta a cada frame el tiempo que Luanti esperó la acción de Python
(``dtime -= m_craftium_lag`` en ``Client::step``). Esa espera se mide con
``CLOCK_MONOTONIC`` (``std::chrono::steady_clock``) y el frame con
``CLOCK_MONOTONIC_RAW`` (``porting::getTimeUs``). En WSL2 ambos relojes avanzan
a ritmos distintos (+1,1 % a +1,4 % medido), así que tras una pausa de más de
~1 s entre ``step`` la resta queda negativa y ``ClientEnvironment::step``
ejecuta ~4e9 subpasos de colisión: el simulador deja de responder.

El parche es una biblioteca ``LD_PRELOAD`` que hace que ``CLOCK_MONOTONIC_RAW``
devuelva ``CLOCK_MONOTONIC`` dentro de Luanti. No modifica Craftium ni el venv.
Consultar docs/CODIGO.md para la evidencia y las mediciones.
"""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


CLOCKFIX_SOURCE = r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <time.h>

typedef int (*clock_gettime_fn)(clockid_t, struct timespec *);

int clock_gettime(clockid_t clk, struct timespec *ts)
{
    static clock_gettime_fn real = 0;
    if (!real)
        real = (clock_gettime_fn)dlsym(RTLD_NEXT, "clock_gettime");
    if (clk == CLOCK_MONOTONIC_RAW)
        clk = CLOCK_MONOTONIC;
    return real(clk, ts);
}
'''

# Variable para volver al render por CPU (llvmpipe) si d3d12 diera problemas.
SOFTWARE_RENDER_VARIABLE = "RL_NAVIGATION_SOFTWARE_RENDER"


def clockfix_library(cache_dir=None):
    """Devolver la ruta de libclockfix.so, compilándola con gcc si falta.

    Args:
        cache_dir: Carpeta de caché; por defecto ~/.cache/rl-navigation.
    Returns:
        Ruta absoluta (str) de la biblioteca compartida.
    Raises:
        RuntimeError: No hay gcc o la compilación falla.
    Notes:
        El nombre incluye un hash del código fuente: un cambio del parche
        genera otra biblioteca. Se compila en un archivo temporal y se
        renombra, para que dos procesos simultáneos no lean una a medias.
    """
    digest = hashlib.sha256(CLOCKFIX_SOURCE.encode()).hexdigest()[:12]
    cache = Path(cache_dir or Path.home() / ".cache" / "rl-navigation")
    library = cache / f"libclockfix-{digest}.so"
    if library.is_file():
        return str(library)
    compiler = shutil.which("gcc")
    if compiler is None:
        raise RuntimeError("Falta gcc para compilar el parche de reloj de Craftium (build-essential)")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as work:
        source = Path(work) / "clockfix.c"
        source.write_text(CLOCKFIX_SOURCE, encoding="utf-8")
        output = Path(work) / library.name
        result = subprocess.run([compiler, "-O2", "-shared", "-fPIC", "-o", str(output), str(source), "-ldl"],
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"No se pudo compilar el parche de reloj:\n{result.stderr}")
        os.replace(output, library)
    return str(library)


def gpu_render_available():
    """Indicar si Luanti puede renderizar con la GPU de Windows mediante Mesa d3d12.

    Requiere WSL2 con /dev/dxg y las bibliotecas D3D12 de /usr/lib/wsl/lib.
    Definir RL_NAVIGATION_SOFTWARE_RENDER=1 fuerza el render por CPU.
    """
    if os.environ.get(SOFTWARE_RENDER_VARIABLE, "") not in {"", "0"}:
        return False
    return Path("/dev/dxg").exists() and Path("/usr/lib/wsl/lib/libd3d12.so").exists()


def prepare_simulator_process(env):
    """Ajustar el entorno del proceso Luanti antes del primer reset.

    Args:
        env: Entorno Craftium recién creado (cualquier wrapper; se usa unwrapped.mt).
    Returns:
        Diccionario con las variables añadidas (vacío fuera de Linux).
    Notes:
        Craftium reemplaza el entorno completo del proceso con ``mt.proc_env``
        (o hereda os.environ si es None), por eso las variables se añaden ahí.
        Solo afecta a procesos que se lancen después: llamar antes de reset().
    """
    if not sys.platform.startswith("linux"):
        return {}
    added = {"LD_PRELOAD": clockfix_library()}
    if gpu_render_available():
        added["GALLIUM_DRIVER"] = "d3d12"
    mt = env.unwrapped.mt
    base = mt.proc_env if mt.proc_env is not None else os.environ
    mt.proc_env = {**base, **added}
    return added
