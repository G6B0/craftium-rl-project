"""Fábrica de agentes: elige la clase según ``config.algorithm``.

La usa ``rl-evaluate`` para reconstruir el agente desde un checkpoint. Conviene
que el bucle de entrenamiento también la use, para que ambos creen el mismo agente.
"""

from .actor_critic import ActorCriticAgent


def make_agent(shape, actions, config):
    """Crear el agente que corresponde a ``config.algorithm``.

    shape: forma de la observación; actions: cantidad de acciones discretas;
    config: ``Config`` con ``algorithm`` igual a ``"ppo"`` o ``"ppg"``.

    ``ppo`` devuelve ``ActorCriticAgent`` (PPO propio). ``ppg`` devuelve
    ``PPGAgent`` de ``ppg.py`` (adaptado de CleanRL); se importa aquí dentro para
    que el resto del paquete funcione aunque ``ppg.py`` todavía no esté en la rama.
    """
    if config.algorithm == "ppo":
        return ActorCriticAgent(shape, actions, config)
    if config.algorithm == "ppg":
        from .ppg import PPGAgent

        return PPGAgent(shape, actions, config)
    raise ValueError(f"algorithm desconocido: {config.algorithm!r} (se espera 'ppo' o 'ppg')")
