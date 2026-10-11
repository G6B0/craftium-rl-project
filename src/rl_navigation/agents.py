"""Punto de integración reservado para los agentes escritos por los estudiantes."""


def make_agent(shape, actions, config):
    """Reservar la fábrica de agentes sin proporcionar una solución.

    shape: forma de la observación; actions: cantidad de acciones discretas;
    config: parámetros acordados. Siempre lanza NotImplementedError hasta
    que los estudiantes implementen el contrato requerido por evaluación.
    """
    raise NotImplementedError(
        "Los estudiantes deben implementar el agente. La implementación generada "
        "por IA de PPO/PPG fue retirada por solicitud del equipo."
    )
