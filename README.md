# PPO y Reward Shaping en mundos 3D

Proyecto del curso de Aprendizaje por Refuerzo (Universidad de Concepción).
Equipo: Kaori Encina, Joaquín Hernández y Gabriel Huerta.

Un agente aprende a llegar a un bloque objetivo dentro de una sala de
[Craftium](https://github.com/mikelma/craftium) (mundos de Luanti como entornos de
Gymnasium), viendo solo una imagen de 64×64 en primera persona. Comparamos:

- **Algoritmo:** PPO implementado por el equipo frente a PPG adaptado de CleanRL.
- **Recompensa:** escasa (1 al llegar, 0 en otro caso) frente a escasa + shaping basado
  en potencial, F = γ·Φ(s′) − Φ(s) con Φ = −distancia/30.
- **Entorno:** Room de Craftium y dos salas propias, RoomDistractor (un bloque azul
  cerca del objetivo) y RoomObstaculos (un muro con aberturas en los extremos).

Matriz final: 3 entornos × 2 algoritmos × 2 recompensas × 3 semillas = 36 corridas
de 1M de pasos, con los mismos hiperparámetros para PPO y PPG.

## Resultados

Éxito en la evaluación final (%): 100 episodios con la política greedy por corrida,
media de las 3 semillas.

| Entorno | Azar | PPO escasa | PPO shaping | PPG escasa | PPG shaping |
| --- | --- | --- | --- | --- | --- |
| Room | 39 | 89 | 91 | 91 | 89 |
| RoomDistractor | 36 | 91 | 91 | 86 | 84 |
| RoomObstaculos | 16 | 51 | 40 | 5 | 1 |

- En las salas abiertas ambos algoritmos llegan al techo, con o sin shaping.
- Con el muro, PPO llega en 40–51 % de los episodios y PPG queda bajo el azar: su
  crítico nunca aprende a predecir el éxito (varianza explicada final de −0,30).
- El shaping por distancia en línea recta no mejora el éxito final, y con el muro deja
  a PPO muy variable entre semillas (86 %, 25 % y 9 %).

Los resultados de la entrega están en el repositorio, sin los checkpoints (`*.pt`) ni los
registros (`*.log`) por su tamaño:

- [`results/final/graficos/`](results/final/graficos/): curvas de aprendizaje, éxito final y
  [tabla](results/final/graficos/tabla_final.md) de las 36 corridas.
- [`results/final/videos/`](results/final/videos/) y [`videos_hd/`](results/final/videos_hd/):
  el agente en Room, RoomDistractor y RoomObstaculos.
- [`results/final/room/`](results/final/room/) y [`custom/`](results/final/custom/): por corrida,
  configuración, métricas de entrenamiento (`metrics.jsonl`) y evaluación final.
- [`results/presentacion/`](results/presentacion/): gráficos y videos de CartPole y SmallRoom.

Las figuras y la tabla se regeneran con `scripts/grafico_informe.py` (ver
[Gráficos y videos](#gráficos-y-videos)).

## Autoría

| Parte | Archivos | Origen |
| --- | --- | --- |
| Red actor-crítico y pérdidas de PPO | `actor_critic.py`, `losses.py`, `agents.py` | Equipo (Gabriel) |
| Buffer y recolección en paralelo, matriz de corridas | `rollout.py`, `experiments.py` | Equipo (Kaori) |
| GAE, bucle de entrenamiento y evaluación | `gae.py`, `training.py` | Equipo (Joaquín) |
| PPG | `ppg.py` | Adaptado de [`ppg_procgen.py` de CleanRL](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppg_procgen.py) (licencia MIT); el encabezado del archivo lista cada cambio |
| Salas propias | `custom_envs.py`, `craftium-envs-custom/` | Equipo (Gabriel) |
| Instrumentación de Craftium, wrappers de recompensa, scripts de instalación, video y gráficos | `environments.py`, `simulator_process.py`, `scripts/` y otros | Desarrollados con ayuda de asistentes de IA, por indicación del equipo |

Craftium, Luanti, Gymnasium y PyTorch son proyectos de terceros.

`training.py` usa su propio `RolloutBuffer`, que además registra si cada episodio
llegó a la meta. `rollout.py` ofrece un buffer equivalente con el mismo contrato y
sus propios tests.

## Estructura

```
configs/                 hiperparámetros (room_ppo.yaml y room_ppg.yaml son los finales)
craftium-envs-custom/    mapas Lua de RoomDistractor y RoomObstaculos
docs/                    guías del código, del rollout, del actor-crítico, de Git y del servidor
scripts/                 instalación, línea base al azar, gráficos y videos
src/rl_navigation/
  environments.py        make_env, GoalInfo (distancia y éxito), NavigationReward, RGBStack
  custom_envs.py         registro de las salas propias
  actor_critic.py        codificador CNN (Nature DQN), Policy, Critic, ActorCriticAgent
  rollout.py             RolloutBuffer, EpisodeTracker, collect_rollout
  gae.py                 compute_gae (separa terminated de truncated)
  losses.py              policy_loss (recorte), value_loss, ppo_loss
  ppg.py                 PPGNet, PPGAgent, auxiliary_phase
  training.py            bucle de entrenamiento de PPO y PPG
  evaluation.py          evaluación greedy y videos
  experiments.py         matriz de corridas
  config.py              Config y validación del YAML
tests/                   96 pruebas automáticas (pytest)
```

## Instalación

Ubuntu 24.04 (probado en WSL2) y Python 3.12. Craftium se construye desde la revisión
`8eb8707cb756df47e76131a0058ab724d2383c76`, con Gymnasium 0.29.1.

```bash
bash scripts/setup_ubuntu.sh
source .venv/bin/activate
export PYTHONPATH="$PWD/src"
rl-smoke --doctor
pytest -q
```

`setup_ubuntu.sh` instala los paquetes del sistema, crea `.venv`, compila Craftium e
instala este paquete en modo editable. `PYTHONPATH` asegura que se use el código de esta
copia aunque el entorno virtual se haya instalado desde otra.

En Linux, `make_env` lanza Luanti con un parche de reloj que evita que el simulador se
cuelgue tras pausas largas entre pasos, y en WSL2 usa render por GPU
(ver `simulator_process.py`).

## Reproducir los experimentos

Todos los comandos se ejecutan desde la carpeta del proyecto, con `.venv` activado y
`PYTHONPATH="$PWD/src"`.

Una corrida suelta:

```bash
python -m rl_navigation.training --config configs/room_ppo.yaml --n-envs 8
```

La matriz completa de un algoritmo y un entorno (sin `--run` solo lista las corridas):

```bash
python -m rl_navigation.experiments --algorithm ppo --env Room --rewards sparse shaped --run --n-envs 8
python -m rl_navigation.experiments --algorithm ppg --env RoomObstaculos --rewards sparse shaped \
    --output results/final/custom --run --n-envs 8
```

- `--env` acepta `Room`, `RoomDistractor` y `RoomObstaculos`; las semillas por defecto son
  100, 200 y 300.
- Cada corrida escribe en su carpeta `config.yaml`, `metrics.jsonl`, `checkpoint.pt`,
  `train_state.pt`, `evaluation.json` y `run_info.json`.
- Una corrida terminada se salta y una interrumpida se retoma desde su último checkpoint,
  que se guarda cada 60 s.
- En una RTX 4060 con 8 entornos, cada corrida tarda unas 1,3 h (unos 380 pasos/s).

Evaluar un checkpoint y medir la línea base al azar:

```bash
python -m rl_navigation.evaluation results/<corrida>/checkpoint.pt --episodes 100 --output results/<corrida>/eval.json
python scripts/random_baseline.py --env Room --episodes 100 --output results/random-room.json
```

## Gráficos y videos

| Qué | Comando |
| --- | --- |
| Curvas, éxito final y tabla de las 36 corridas | `python scripts/grafico_informe.py` (escribe en `results/final/graficos/`) |
| Gráfico de cualquier grupo de corridas | `python scripts/grafico_resultados.py results/final/room/* --salida room.png --tabla room.md` |
| Video de una corrida (antes y después) | `python scripts/video_agente.py results/<corrida> salida.mp4 --pasos 0 final` |
| Video sin entrenar, PPO y PPG en el mismo episodio | `PYTHONPATH="$PWD/src:$PWD/scripts" python scripts/video_comparar.py salida.mp4 --titulo "Room" --runs <corrida_ppo> <corrida_ppg>` |
| Explorar una sala a mano | `python -m rl_navigation.manual --env Craftium/Room-v0` |

Los videos se dibujan a 512×512, mientras el agente sigue viendo 64×64 y gira el mismo
ángulo por acción. Los scripts eligen un episodio con `--semillas`: muestran un episodio,
no el promedio. Craftium no repite exactamente un episodio con la misma semilla.

## Documentación

- [docs/CODIGO.md](docs/CODIGO.md): recorrido por cada archivo, wrappers y configuración.
- [docs/ACTOR_CRITICO.md](docs/ACTOR_CRITICO.md) y [docs/ROLLOUT.md](docs/ROLLOUT.md):
  contratos entre la red, el buffer, GAE y las pérdidas.
- [docs/GIT.md](docs/GIT.md) y [docs/SERVIDOR.md](docs/SERVIDOR.md): flujo de trabajo del
  equipo y acceso al servidor de entrenamiento.
