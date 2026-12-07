"""Configuración compartida, semillas y archivos JSON; no implementa algoritmos.

Los campos PPO/PPG son un contrato provisional conservado para los estudiantes.
Los valores por defecto no son hiperparámetros validados para Craftium.
"""
from dataclasses import asdict, dataclass, fields
from pathlib import Path
import json
import random

import numpy as np
import torch
import yaml

from .environments import DISTANCE_SCALE

CRAFTIUM_REVISION = "8eb8707cb756df47e76131a0058ab724d2383c76"


@dataclass
class Config:
    """Parámetros del entorno y borrador de entrenamiento/evaluación.

    load() valida el YAML; construir Config(...) directamente no llama
    validate() automáticamente. Consultar la tabla completa en docs/CODIGO.md.
    """
    algorithm: str = "ppo"
    env_id: str = "CartPole-v1"
    reward_mode: str = "native"
    seed: int = 100
    total_steps: int = 200_000
    rollout_steps: int = 1024
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    hidden_size: int = 64
    # Encoder de imágenes, el mismo para PPO y PPG para que la comparación sea justa:
    # "nature" (CNN de Nature DQN, actor_critic.CNNEncoder) o "impala" (ppg.ImpalaEncoder).
    # Los checkpoints de PPG anteriores al 2026-12-07 usaban impala: cargarlos con encoder: impala.
    encoder: str = "nature"
    stack_frames: int = 4
    aux_interval: int = 8
    aux_epochs: int = 6
    aux_kl_coef: float = 1.0
    aux_memory_mib: int = 1024
    # Rollouts completos por minibatch de la fase auxiliar de PPG; 0 = uno por entorno (n_envs).
    # Con imágenes conviene 2: con 8 entornos, 8 rollouts (4096 imágenes) + Luanti en la GPU
    # desbordan los 8 GB y la fase auxiliar se vuelve ~7 veces más lenta.
    aux_rollouts_per_minibatch: int = 0
    device: str = "auto"
    torch_threads: int = 4
    eval_interval: int = 25_000
    eval_episodes: int = 10
    eval_seed: int = 1_000_000
    final_eval_seed: int = 2_000_000
    final_eval_episodes: int = 100
    max_episode_steps: int = 500
    offscreen: bool = True
    output_dir: str = "results/cartpole-ppo"

    def validate(self):
        """Rechazar opciones no soportadas y rangos inválidos; devolver self.

        Separa rangos iniciales de semillas de entrenamiento y evaluación.
        No realiza una comprobación exhaustiva de tipos ni comprueba todos
        los posibles solapamientos de semillas de un entrenador futuro.
        """
        if self.algorithm not in {"ppo", "ppg"}:
            raise ValueError("algorithm debe ser ppo o ppg")
        # Craftium: los ids con escala de shaping en environments.DISTANCE_SCALE (incluye los propios).
        if self.env_id != "CartPole-v1" and self.env_id not in DISTANCE_SCALE:
            raise ValueError("Entorno no soportado")
        if self.reward_mode not in {"native", "sparse", "shaped"}:
            raise ValueError("reward_mode debe ser native, sparse o shaped")
        if self.encoder not in {"nature", "impala"}:
            raise ValueError("encoder debe ser nature o impala")
        if self.env_id == "CartPole-v1" and self.reward_mode != "native":
            raise ValueError("CartPole se valida con su recompensa nativa")
        for name in ("total_steps", "rollout_steps", "batch_size", "epochs", "hidden_size",
                     "stack_frames", "aux_interval", "aux_epochs", "aux_memory_mib",
                     "torch_threads", "eval_interval", "eval_episodes", "max_episode_steps",
                     "final_eval_episodes"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} debe ser positivo")
        if self.aux_rollouts_per_minibatch < 0:
            raise ValueError("aux_rollouts_per_minibatch debe ser 0 (uno por entorno) o positivo")
        if not (0 < self.gamma <= 1 and 0 <= self.gae_lambda <= 1):
            raise ValueError("Descuento o lambda fuera de rango")
        if self.learning_rate <= 0 or self.max_grad_norm <= 0 or not 0 < self.clip_epsilon < 1:
            raise ValueError("Hiperparámetros de optimización inválidos")
        if min(self.entropy_coef, self.value_coef, self.aux_kl_coef, self.target_kl) < 0:
            raise ValueError("Coeficientes de pérdida inválidos")
        if not 0 <= self.seed < self.eval_seed < self.final_eval_seed:
            raise ValueError("Reservar rangos separados para entrenamiento, validación y evaluación final")
        if self.eval_seed + self.eval_episodes >= self.final_eval_seed:
            raise ValueError("Los rangos de evaluación se solapan")
        return self

    @classmethod
    def load(cls, path):
        """Leer un mapa YAML, rechazar claves desconocidas y devolver Config validada.

        El archivo debe contener un mapa no vacío; YAML vacío o con otros
        tipos puede producir TypeError en lugar de un mensaje específico.
        """
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Claves desconocidas: {sorted(unknown)}")
        return cls(**data).validate()

    def save(self, path):
        """Escribir todos los campos a YAML; no crear carpetas ni evitar sobrescritura."""
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False), encoding="utf-8")


def seed_everything(seed, threads=4):
    """Sembrar Python, NumPy y PyTorch y fijar hilos/ajustes de cuDNN.

    No siembra los espacios de Gymnasium ni Lua: requieren reset(seed=...)
    y action_space.seed(...). No promete determinismo exacto del simulador.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def write_json(path, data):
    """Guardar JSON UTF-8 legible, rechazando NaN/Inf y sobrescribiendo el destino.

    La carpeta padre debe existir y data debe ser serializable por json.
    Esta escritura no es atómica y no convierte tipos NumPy automáticamente.
    """
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

