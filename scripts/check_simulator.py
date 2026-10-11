"""Prueba real: seed explícita, soft reset y dos simuladores con igual seed.

Uso desde el proyecto con .venv activo: python scripts/check_simulator.py.
Lanza dos SmallRoom, comprueba distancia reproducida y puertos diferentes,
y escribe results/simulator-check.json (su carpeta debe existir).
Compara píxeles como diagnóstico, sin exigir identidad exacta de imágenes.
Coordinar su ejecución: consume recursos y no es una prueba unitaria.
"""
from dataclasses import replace
import numpy as np
from rl_navigation.config import Config, seed_everything, write_json
from rl_navigation.environments import make_env

config = Config(env_id="Craftium/SmallRoom-v0", reward_mode="shaped", max_episode_steps=20)
seed_everything(100, 1)
first = make_env(config)
second = None
try:
    obs, info = first.reset(seed=1234)
    distance1 = info["goal_distance"]
    for _ in range(5):
        first.step(1)
    _, soft = first.reset()
    obs2, info2 = first.reset(seed=1234)
    assert abs(info2["goal_distance"] - distance1) < 1e-5
    seed_everything(100, 1)
    second = make_env(config)
    _, info3 = second.reset(seed=1234)
    assert abs(info3["goal_distance"] - distance1) < 1e-5
    assert first.unwrapped.mt.config["port"] != second.unwrapped.mt.config["port"]
    result = {"seed_repeats_goal_distance": True, "two_instances_same_seed": True,
              "image_exactly_repeated": bool(np.array_equal(obs, obs2)),
              "soft_reset_distance": soft["goal_distance"], "initial_distance": distance1}
    write_json("results/simulator-check.json", result)
    print(result)
finally:
    if second is not None:
        second.close()
    first.close()
