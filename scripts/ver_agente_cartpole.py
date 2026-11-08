"""Ver en una ventana un agente de CartPole sin entrenar y luego entrenado (Enter entre ambos).

Uso (desde la carpeta del proyecto, con el venv y PYTHONPATH="$PWD/src"; en WSL usa WSLg):
  python scripts/ver_agente_cartpole.py results/<corrida>/checkpoint.pt

Los primeros 20 pasos van muy lentos y hasta el 50 lentos; en la terminal imprime la acción,
el ángulo del palo y la posición del carro. Velocidad ajustable en las constantes de abajo.
"""
import sys, time, math, torch
from rl_navigation.config import Config
from rl_navigation.agents import make_agent
from rl_navigation.environments import make_env

# Velocidad: los primeros 20 pasos muy lentos, hasta el 50 lentos, después normal.
MUY_LENTO, PAUSA_MUY_LENTO = 20, 0.4   # segundos por paso
LENTO, PAUSA_LENTO = 50, 0.1

st = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
cfg = Config(**st["config"]); cfg.device = "cpu"

def mostrar(agent, titulo, episodios=2):
    print(f"\n=== {titulo} ===")
    env = make_env(cfg, render_mode="human")
    for ep in range(episodios):
        obs, _ = env.reset(seed=ep); paso, done = 0, False
        print(f"\n-- episodio {ep + 1}")
        time.sleep(1.0)
        while not done:
            a, _, _ = agent.act(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(a); paso += 1; done = term or trunc
            if paso <= LENTO:
                angulo = math.degrees(obs[2])
                print(f"paso {paso:3d}: empuja {'derecha  ->' if a == 1 else '<- izquierda'} | "
                      f"ángulo del palo {angulo:+5.1f}° | carro en x={obs[0]:+.2f}")
                time.sleep(PAUSA_MUY_LENTO if paso <= MUY_LENTO else PAUSA_LENTO)
        print(f"   {'SE CAYÓ' if term else 'AGUANTÓ'} en el paso {paso} (máximo 500)")
        time.sleep(1.5)
    env.close()

def pausa(texto):
    try:
        with open("/dev/tty") as tty:
            print(texto, end="", flush=True); tty.readline()
    except OSError:
        time.sleep(2)

torch.manual_seed(0)
sin_entrenar = make_agent(st["shape"], st["n_actions"], cfg)  # misma red, pesos al azar
entrenado = make_agent(st["shape"], st["n_actions"], cfg); entrenado.load(sys.argv[1])

mostrar(sin_entrenar, "SIN ENTRENAR (pesos al azar)")
pausa("\nPresiona Enter para ver el agente entrenado...")
mostrar(entrenado, f"ENTRENADO ({cfg.algorithm.upper()}, {st.get('step', '?')} pasos)")
