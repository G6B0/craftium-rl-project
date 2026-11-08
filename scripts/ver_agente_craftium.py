"""Ver en una ventana un agente (entrenado o con pesos al azar) en Craftium.

Uso (desde la carpeta del proyecto, con el venv y PYTHONPATH="$PWD/src"; en WSL usa WSLg):
    python scripts/ver_agente_craftium.py                              # SmallRoom, pesos al azar
    python scripts/ver_agente_craftium.py results/<corrida>/checkpoint.pt

Con checkpoint usa el entorno de su config (SmallRoom o Room). Muestra la imagen de 64×64
que ve el agente ampliada a 768×768; los primeros pasos van lentos y en la terminal imprime
la acción, la distancia al objetivo y la recompensa. Cerrar la ventana termina el episodio.
"""
import argparse, time
import numpy as np
import pygame
import torch
from rl_navigation.config import Config
from rl_navigation.agents import make_agent
from rl_navigation.environments import make_env

# Velocidad: primeros 20 pasos muy lentos, hasta el 50 lentos, después a la velocidad del simulador.
MUY_LENTO, PAUSA_MUY_LENTO = 20, 0.4   # segundos por paso
LENTO, PAUSA_LENTO = 50, 0.1
ACCIONES = {0: "quieto", 1: "avanza", 2: "gira", 3: "gira (otro lado)"}

p = argparse.ArgumentParser()
p.add_argument("checkpoint", nargs="?", help="sin checkpoint: agente con pesos al azar")
p.add_argument("--episodios", type=int, default=2)
p.add_argument("--max-pasos", type=int, default=500)
args = p.parse_args()

if args.checkpoint:
    st = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = Config(**st["config"])
    titulo = f"{cfg.algorithm.upper()} entrenado ({st.get('step', '?')} pasos)"
else:
    cfg = Config(env_id="Craftium/SmallRoom-v0", reward_mode="shaped", algorithm="ppo")
    titulo = "SIN ENTRENAR (pesos al azar)"
cfg.max_episode_steps = args.max_pasos

env = make_env(cfg, render_mode="rgb_array")
try:
    shape, n_actions = env.observation_space.shape, env.action_space.n
    print(f"Entorno {cfg.env_id} | observación {list(shape)} | {n_actions} acciones")
    if list(shape) != [12, 64, 64]:
        print("OJO: la observación no es [12, 64, 64]; revisa export PYTHONPATH=\"$PWD/src\"")
    torch.manual_seed(0)
    agent = make_agent(shape, n_actions, cfg)
    if args.checkpoint:
        agent.load(args.checkpoint)

    pygame.init()
    screen = pygame.display.set_mode((768, 768))
    pygame.display.set_caption(f"SmallRoom — {titulo}")

    def dibujar():
        frame = np.ascontiguousarray(env.render())
        h, w = frame.shape[:2]
        surface = pygame.image.frombuffer(frame.tobytes(), (w, h), "RGB")
        screen.blit(pygame.transform.scale(surface, screen.get_size()), (0, 0))
        pygame.display.flip()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise KeyboardInterrupt

    print(f"\n=== {titulo} ===")
    for ep in range(args.episodios):
        obs, info = env.reset(seed=1_000 + ep)
        print(f"\n-- episodio {ep + 1}: parte a {info['goal_distance']:.1f} bloques del objetivo")
        dibujar(); time.sleep(1.0)
        paso, total, done = 0, 0.0, False
        while not done:
            a, _, _ = agent.act(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            paso += 1; total += r; done = term or trunc
            dibujar()
            if paso <= LENTO:
                print(f"paso {paso:3d}: {ACCIONES.get(int(a), a):17s} | distancia al objetivo "
                      f"{info['goal_distance']:5.2f} | recompensa {r:+.3f}")
                time.sleep(PAUSA_MUY_LENTO if paso <= MUY_LENTO else PAUSA_LENTO)
            elif paso % 50 == 0:
                print(f"paso {paso:3d}: distancia {info['goal_distance']:5.2f}")
        estado = "LLEGÓ AL OBJETIVO" if info["is_success"] else "no llegó"
        print(f"   {estado} en {paso} pasos | distancia final {info['goal_distance']:.2f} | "
              f"recompensa total {total:+.2f}")
        time.sleep(1.5)
except KeyboardInterrupt:
    print("\nCerrado.")
finally:
    env.close()
    pygame.quit()
