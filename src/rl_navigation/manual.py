"""Exploración local por terminal y ventana gráfica; no entrena un agente.

Ejemplo: python -m rl_navigation.manual --env Craftium/SmallRoom-v0.
Cada entrada requiere Enter: 0 espera, 1 avanza, 2/3 giran, r reinicia,
q sale. Las acciones corresponden a las habitaciones, no a todo Craftium.
"""
import argparse
from .config import Config
from .environments import make_env


def main():
    """Crear el entorno shaped, leer controles y renderizar después de cada paso.

    Arranca con seed=123 y reinicia sin seed al terminar. Una entrada no
    reconocida se ignora. --onscreen cambia offscreen_sdl; render_mode='human'
    ya solicita la ventana de visualización. En SSH normal no se transmite.
    El cierre se ejecuta incluso si se interrumpe la lectura de la terminal.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Craftium/SmallRoom-v0")
    parser.add_argument("--onscreen", action="store_true")
    args = parser.parse_args()
    config = Config(env_id=args.env, reward_mode="shaped", offscreen=not args.onscreen)
    env = make_env(config, render_mode="human")
    try:
        _, info = env.reset(seed=123)
        env.render()
        print("0: quieto; 1: avanzar; 2/3: girar; r: reiniciar; q: salir.")
        while True:
            command = input("Acción [0–3/r/q]: ").strip()
            if command == "q":
                break
            if command == "r":
                _, info = env.reset()
                continue
            if command not in {"0", "1", "2", "3"}:
                continue
            _, reward, term, trunc, info = env.step(int(command))
            env.render()
            print({k: info[k] for k in ("goal_distance", "reward_base", "reward_shaping", "is_success")})
            if term or trunc:
                print("Fin del episodio.")
                env.reset()
    finally:
        env.close()


if __name__ == "__main__":
    main()
