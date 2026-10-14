"""Pruebas del parche de reloj y del entorno del proceso Luanti; no arrancan Craftium."""
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from rl_navigation import simulator_process
from rl_navigation.simulator_process import clockfix_library, prepare_simulator_process

linux_with_gcc = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("gcc") is None,
    reason="El parche LD_PRELOAD requiere Linux y gcc")


@linux_with_gcc
def test_clockfix_maps_raw_to_monotonic(tmp_path):
    """Con el parche, CLOCK_MONOTONIC_RAW y CLOCK_MONOTONIC dan el mismo instante."""
    library = clockfix_library(tmp_path)
    assert clockfix_library(tmp_path) == library  # la segunda llamada reutiliza la caché
    probe = ("import time; r = time.clock_gettime(time.CLOCK_MONOTONIC_RAW); "
             "m = time.clock_gettime(time.CLOCK_MONOTONIC); print(abs(m - r))")
    output = subprocess.run([sys.executable, "-c", probe], env={**os.environ, "LD_PRELOAD": library},
                            capture_output=True, text=True, check=True)
    assert float(output.stdout) < 0.01


@linux_with_gcc
def test_prepare_keeps_craftium_variables(tmp_path, monkeypatch):
    """Conservar SDL_VIDEODRIVER y añadir LD_PRELOAD; d3d12 solo si se solicita GPU."""
    monkeypatch.setattr(simulator_process, "clockfix_library", lambda: str(tmp_path / "lib.so"))
    monkeypatch.setattr(simulator_process, "gpu_render_available", lambda: False)
    mt = SimpleNamespace(proc_env={"SDL_VIDEODRIVER": "offscreen"})
    added = prepare_simulator_process(SimpleNamespace(unwrapped=SimpleNamespace(mt=mt)))
    assert added == {"LD_PRELOAD": str(tmp_path / "lib.so")}
    assert mt.proc_env == {"SDL_VIDEODRIVER": "offscreen", "LD_PRELOAD": str(tmp_path / "lib.so")}


def test_software_render_variable_disables_gpu(monkeypatch):
    """RL_NAVIGATION_SOFTWARE_RENDER=1 desactiva el render por GPU."""
    monkeypatch.setenv(simulator_process.SOFTWARE_RENDER_VARIABLE, "1")
    assert simulator_process.gpu_render_available() is False
