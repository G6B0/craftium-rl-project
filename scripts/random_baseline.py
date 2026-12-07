"""Referencia aleatoria con evaluación común y episodios reservados.

Uso: python scripts/random_baseline.py --env Room --episodes 10
     --output results/kaori/random-room.json
Crear antes la carpeta padre. El programa se ejecuta al importar este script:
no debe importarse como biblioteca. Usa las cuatro acciones de las habitaciones,
no aprende y sobrescribe el destino si existe.
"""
import argparse
from dataclasses import replace
import numpy as np
from torch import nn
from rl_navigation.config import Config, write_json
from rl_navigation.evaluation import evaluate


class RandomAgent:
    """Referencia sin aprendizaje: elegir uniformemente una de cuatro acciones.

    policy y critic son identidades para satisfacer el contrato de evaluate().
    No contienen redes entrenables; la cantidad de acciones es específica
    de las habitaciones (también las propias) y no se deduce automáticamente del action_space.
    """

    def __init__(self):
        """Crear RNG propio con seed=2026 e identidades para cambiar modo eval/train."""
        self.policy, self.critic = nn.Identity(), nn.Identity()
        self.rng = np.random.default_rng(2026)

    def act(self, observation, deterministic=False):
        """Ignorar imagen y deterministic; devolver acción aleatoria y dos ceros."""
        return int(self.rng.integers(4)), 0.0, 0.0


parser = argparse.ArgumentParser()
parser.add_argument("--env", choices=["SmallRoom", "Room", "RoomObstaculos", "RoomDistractor"],
                    default="SmallRoom")  # los dos últimos: custom_envs.py
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--horizon", type=int)
parser.add_argument("--output", default="results/random-baseline.json")
args = parser.parse_args()
config = replace(Config.load("configs/navigation.yaml"), env_id=f"Craftium/{args.env}-v0",
                 max_episode_steps=args.horizon or (500 if args.env == "SmallRoom" else 1000))
result = evaluate(RandomAgent(), config, args.episodes, config.final_eval_seed)
result["protocol"] = "uniform random actions; base reward; held-out episode seeds"
result["horizon"] = config.max_episode_steps
result["env_id"] = config.env_id
write_json(args.output, result)
print({k: v for k, v in result.items() if k != "episodes"})

