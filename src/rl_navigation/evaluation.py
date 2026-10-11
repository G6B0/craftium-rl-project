"""Evaluación auxiliar bajo recompensa común; la carga de agentes sigue pendiente.

evaluate() admite agentes compatibles, incluido RandomAgent. La CLI depende de
make_agent(), reservado para los estudiantes. No implementa actualizaciones RL.
"""
import argparse
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import random

import numpy as np
import torch

from .agents import make_agent
from .config import Config, seed_everything, write_json
from .environments import make_env


@contextmanager
def isolated_rng():
    """Restaurar estados de azar Python/NumPy/PyTorch después del bloque.

    No restaura RNG propios de un agente ni el azar de Lua. Tampoco protege
    los pesos contra un act() que los modifique: el agente debe ser de inferencia.
    """
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng():
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def evaluate(agent, config, episodes=None, seed_start=None, video_path=None):
    """Ejecutar episodios sin llamar update() y devolver métricas por episodio.

    Args:
        agent: Objeto con policy/critic tipo nn.Module y act(obs, deterministic)
            que devuelve (acción, log_prob, valor). Estos últimos se ignoran.
        config: Config del entorno; se reemplaza la recompensa por sparse en
            Craftium o native en CartPole para comparar con el mismo criterio.
        episodes: Número de episodios; None (o 0 por el uso de 'or') usa Config.
        seed_start: Semilla del primer episodio; luego aumenta de uno en uno.
        video_path: Archivo opcional del primer episodio, codificado a 20 fps.
    Returns:
        Diccionario con episodes, mean_return_base, success_rate,
        mean_steps_success (None si no hubo éxito) y protocol.
    Notes:
        eval() cambia capas como dropout; no desactiva autograd por sí mismo.
        act() debe impedir gradients/actualizaciones. La política y el crítico
        recuperan su modo anterior tras la evaluación. El video no es directo
        y sus 20 fps no representan la velocidad real del entrenamiento.
    """
    episodes = episodes or config.eval_episodes
    seed_start = config.eval_seed if seed_start is None else seed_start
    # Todos los modelos se evalúan con recompensa base y sin aprendizaje.
    evaluation_config = replace(config, reward_mode="sparse" if config.env_id.startswith("Craftium") else "native")
    records = []
    policy_mode, critic_mode = agent.policy.training, agent.critic.training
    writer = None
    with isolated_rng():
        agent.policy.eval()
        agent.critic.eval()
        env = None
        try:
            env = make_env(evaluation_config, render_mode="rgb_array" if video_path else None)
            if video_path:
                import imageio.v2 as imageio
                writer = imageio.get_writer(video_path, fps=20)
            for episode in range(episodes):
                obs, _ = env.reset(seed=seed_start + episode)
                total, steps, success = 0.0, 0, False
                while True:
                    if writer is not None and episode == 0:
                        writer.append_data(env.render())
                    action, _, _ = agent.act(obs, deterministic=True)
                    obs, reward, term, trunc, info = env.step(action)
                    total += info.get("reward_base", reward)
                    steps += 1
                    success = success or info.get("is_success", False)
                    if term or trunc:
                        break
                if config.env_id == "CartPole-v1":
                    success = steps >= config.max_episode_steps
                records.append({"seed": seed_start + episode, "return_base": total,
                                "steps": steps, "success": bool(success)})
        finally:
            if writer is not None:
                writer.close()
            if env is not None:
                env.close()
            agent.policy.train(policy_mode)
            agent.critic.train(critic_mode)
    successful_steps = [x["steps"] for x in records if x["success"]]
    return {"episodes": records, "mean_return_base": float(np.mean([x["return_base"] for x in records])),
            "success_rate": float(np.mean([x["success"] for x in records])),
            "mean_steps_success": float(np.mean(successful_steps)) if successful_steps else None,
            "protocol": "greedy; reward_base; explicit held-out episode seeds"}


def main():
    """Leer checkpoint y evaluar cuando exista el agente escrito por el equipo.

    Requiere claves config, shape y n_actions y un método agent.load().
    make_agent() actualmente lanza NotImplementedError. weights_only=True
    limita la deserialización; no convierte esta CLI en un entrenador.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--output", default="evaluation.json")
    parser.add_argument("--video")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = Config(**state["config"])
    config.device = args.device
    seed_everything(config.seed, config.torch_threads)
    agent = make_agent(state["shape"], state["n_actions"], config)
    agent.load(args.checkpoint)
    result = evaluate(agent, config, args.episodes, config.final_eval_seed, args.video)
    write_json(args.output, result)
    print({k: v for k, v in result.items() if k != "episodes"})


if __name__ == "__main__":
    main()

