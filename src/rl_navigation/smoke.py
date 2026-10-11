"""Diagnóstico de dependencias y prueba corta del entorno con acciones aleatorias."""
import argparse
from dataclasses import replace
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .config import Config, write_json
from .environments import make_env


def doctor():
    """Imprimir y devolver versiones de Python/paquetes y disponibilidad CUDA.

    Los imports de torch y gymnasium deben funcionar para iniciar el módulo;
    el diagnóstico no sustituye una prueba real de renderizado o interacción.
    """
    result = {"python": platform.python_version(), "torch": str(torch.__version__),
              "cuda_available": torch.cuda.is_available(), "cuda_runtime": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for package in ("gymnasium", "craftium"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "NOT INSTALLED"
    print(json.dumps(result, indent=2))
    return result


def main():
    """Procesar CLI y ejecutar episodios aleatorios con horizonte configurable.

    Comprueba observation_space y recompensas finitas; guarda JSON y, si el
    render RGB de Craftium devuelve imagen, un PNG con el mismo nombre base.
    --human selecciona ventana; --onscreen controla el render interno SDL.
    --horizon limita pasos por episodio; por defecto 100, debe ser positivo.
    El retorno registrado usa shaped en Craftium y native en CartPole.
    No escribe métricas de entrenamiento ni valida que una política aprenda.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--doctor", action="store_true")
    parser.add_argument("--env", default="Craftium/SmallRoom-v0")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--human", action="store_true")
    parser.add_argument("--horizon", type=int, default=100,
                        help="Máximo de pasos por episodio (entero positivo; por defecto 100)")
    parser.add_argument("--onscreen", action="store_true")
    parser.add_argument("--output", default="results/smoke.json")
    args = parser.parse_args()
    if args.horizon <= 0:
        parser.error("--horizon debe ser un entero mayor que cero")
    if args.doctor:
        doctor()
        return
    config = Config(env_id=args.env, reward_mode="native" if args.env == "CartPole-v1" else "shaped",
                    max_episode_steps=args.horizon, offscreen=not args.onscreen)
    env = make_env(config, "human" if args.human else "rgb_array")
    start = time.perf_counter()
    rows, total_steps = [], 0
    try:
        env.action_space.seed(31415)
        for episode in range(args.episodes):
            obs, info = env.reset(seed=31415 + episode)
            assert env.observation_space.contains(obs)
            first = obs.copy()
            distance = info.get("goal_distance")
            term = trunc = False
            score, steps = 0.0, 0
            while not (term or trunc):
                obs, reward, term, trunc, info = env.step(env.action_space.sample())
                assert env.observation_space.contains(obs)
                assert np.isfinite(reward)
                score += reward
                steps += 1
            rows.append({"seed": 31415 + episode, "steps": steps, "return": score,
                         "initial_distance": distance, "terminated": bool(term), "truncated": bool(trunc),
                         "image_changed": not np.array_equal(first, obs)})
            total_steps += steps
        frame = env.render()
        if frame is not None and args.env.startswith("Craftium"):
            import imageio.v2 as imageio
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            imageio.imwrite(output.with_suffix(".png"), frame)
    finally:
        env.close()
    result = {"env": args.env, "horizon": args.horizon, "observation_shape": list(env.observation_space.shape),
              "actions": int(env.action_space.n), "episodes": rows,
              "steps_per_second": total_steps / (time.perf_counter() - start)}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
