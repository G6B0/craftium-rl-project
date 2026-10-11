"""Punto de integración reservado para el entrenamiento escrito por los estudiantes."""


def train(config):
    """Reservar la coordinación de entrenamiento; siempre lanza NotImplementedError."""
    raise NotImplementedError(
        "El bucle de entrenamiento debe ser implementado por los estudiantes. "
        "Para comprobar Craftium sin entrenar, utilizar rl-smoke."
    )


def main():
    """Terminar la CLI con un mensaje claro de implementación pendiente."""
    raise SystemExit(
        "Entrenamiento pendiente de implementación por el equipo; utilizar rl-smoke para probar el entorno."
    )
