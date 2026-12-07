# Guía del código suministrado al equipo

## Autoría, alcance y estado

El código auxiliar de esta carpeta fue generado por Codex con instrucciones de
Gabriel. Debe ser leído y revisado por los estudiantes antes de usarlo en el informe.
Craftium, Gymnasium, PyTorch, Luanti y las demás dependencias son proyectos de
terceros: no fueron implementados por Codex ni por este equipo.

Las implementaciones generadas de PPO, PPG, redes, buffers, GAE y entrenamiento
fueron retiradas por solicitud del equipo. Los estudiantes deben construirlas.
Los archivos `agents.py` y `training.py` son puntos de integración que fallan
explícitamente, no implementaciones parciales de los algoritmos.

Esta guía documenta todo el código propio que permanece en `src/`, `scripts/`,
`tests/`, los archivos de configuración y empaquetado, y los ejemplos del README.
Las herramientas externas de `vendor/` no se consideran código propio.
`sources/` del proyecto ChatGPT es de solo lectura.

## Mapa de archivos

Las rutas de esta tabla son relativas a la raíz `rl-navigation/`.

| Archivo | Responsabilidad | Estado |
|---|---|---|
| `src/rl_navigation/__init__.py` | Identificar el paquete Python | Sin lógica ejecutable |
| `src/rl_navigation/config.py` | Configuración, semillas, YAML y JSON | Herramienta auxiliar |
| `src/rl_navigation/environments.py` | Crear entorno, instrumentar meta, adaptar recompensas e imágenes | Funciona con la revisión fijada |
| `src/rl_navigation/custom_envs.py`, `craftium-envs-custom/` | Entornos propios RoomObstaculos y RoomDistractor | Gabriel; probados con Craftium |
| `src/rl_navigation/simulator_process.py` | Parche de reloj y render por GPU del proceso Luanti | Verificado en WSL2 |
| `src/rl_navigation/manual.py` | Controles por terminal y vista local | Probado por Gabriel |
| `src/rl_navigation/smoke.py` | Diagnóstico y prueba aleatoria breve | Probado |
| `src/rl_navigation/evaluation.py` | Evaluación común y video opcional | Función y CLI funcionan con PPO y PPG |
| `src/rl_navigation/experiments.py` | Generar matriz de configuraciones | Matriz de Room (9 corridas por algoritmo); `--run` entrena con varios entornos |
| `src/rl_navigation/analysis.py` | Leer métricas y producir tablas/gráficos | Depende del formato de resultados |
| `src/rl_navigation/actor_critic.py` | Redes (MLP/CNN) y agente PPO | Equipo (Gabriel); con pruebas |
| `src/rl_navigation/losses.py` | Pérdidas de PPO | Equipo (Gabriel); con pruebas |
| `src/rl_navigation/agents.py` | Fábrica de agentes según `algorithm` | Funciona (PPO y PPG) |
| `src/rl_navigation/rollout.py` | Buffer y recolección de rollouts | Equipo (Kaori); con pruebas, aún no lo usa `training.py` |
| `src/rl_navigation/gae.py` | GAE y retornos | Equipo (Joaquín); con pruebas |
| `src/rl_navigation/training.py` | Bucle de entrenamiento PPO/PPG | Equipo (Joaquín); aprende CartPole |
| `src/rl_navigation/ppg.py` | PPG adaptado de CleanRL | Código externo adaptado (licencia MIT) |
| `scripts/pilot_rollout.py` | Piloto de velocidad y memoria | Equipo (Kaori) |
| `scripts/setup_ubuntu.sh` | Instalar dependencias en Ubuntu | Preparación inicial |
| `scripts/build_craftium.sh` | Descargar, compilar y empaquetar Craftium | Preparación inicial |
| `scripts/provision_wsl.sh` | Preparar la copia de Gabriel dentro de WSL | Específico de este servidor |
| `scripts/setup_ssh_server.sh` | Instalar/configurar OpenSSH y Tailscale | Preparación inicial local |
| `scripts/enable_private_ssh.sh` | Añadir IP Tailscale al servicio SSH | Requiere autenticación previa |
| `scripts/check_simulator.py` | Comprobar reinicios, semillas y dos instancias | Prueba real del simulador |
| `scripts/random_baseline.py` | Evaluar acciones aleatorias | Referencia sin aprendizaje |
| `tests/test_environments.py` | Pruebas unitarias del código auxiliar | Siete casos, sin Craftium real |
| `tests/test_custom_envs.py` | Registro, Config y Lua de los entornos propios | Rápidas; con `RL_NAV_SLOW=1`, también Craftium real |
| `tests/test_simulator_process.py` | Pruebas del parche de reloj | Tres casos, sin Craftium real |
| `configs/cartpole_*.yaml`, `configs/smallroom_*.yaml` | Corridas de PPO y PPG | Listas para usar (ver README, «Entrenar») |
| `configs/navigation.yaml` | Base de la matriz de `experiments.py` | Borrador |
| `pyproject.toml` | Paquete, dependencias y comandos CLI | Instalación editable |
| `.gitignore` / `.gitattributes` | Exclusiones Git y finales de línea | Reglas de repositorio |
| `README.md` / `docs/SERVIDOR.md` | Operación local y remota | Guías de uso |

Los PNG `smoke.png` y `smoke-room.png` son capturas de pruebas, no código ni
evidencia de aprendizaje. Los resultados históricos de la solución retirada
no representan trabajo de implementación de los estudiantes.

## Recorrido de una acción

```text
manual.py lee un número y Enter
    -> RGBStack.step(acción)
    -> NavigationReward.step(acción)
    -> GoalInfo.step(acción)
    -> Craftium/Luanti ejecuta la acción
    <- imagen RGB, recompensa nativa, terminated, truncated, info
    <- GoalInfo añade distancia y éxito
    <- NavigationReward calcula recompensa y registra componentes
    <- RGBStack añade imagen al historial y devuelve observación CHW
manual.py muestra información y llama env.render()
```

Gymnasium devuelve cinco valores en `step`: observación, recompensa, término
real, corte externo e información auxiliar. `reset` devuelve observación e info.
La ventana de renderizado muestra un frame RGB; la observación del futuro agente
contiene varios frames apilados. Son datos relacionados con formas diferentes.

## Entorno: `environments.py`

### `make_env(config, render_mode=None)`

Para CartPole crea directamente un entorno Gymnasium con el límite solicitado.
Para Craftium importa el paquete (lo que registra sus entornos), obtiene un puerto
UDP disponible, crea una instancia síncrona con `frameskip=1` y añade los tres wrappers.
La resolución es la registrada por Craftium para cada habitación (64x64 en SmallRoom).
El servidor del simulador y el SSH del equipo usan puertos distintos y cumplen
funciones distintas; el puerto UDP del juego no se debe abrir a los compañeros.

`render_mode='human'` solicita una ventana, `rgb_array` devuelve una imagen y
`None` no solicita una modalidad de renderizado visible. `offscreen=True` controla
el render interno de Craftium; no impide mostrar el frame con el render humano.
La reserva UDP se libera antes de iniciar el motor, por lo que reduce colisiones
sin garantizar que otro proceso no tome ese puerto entre ambas operaciones.

Antes del primer reset, `prepare_simulator_process` (`simulator_process.py`) ajusta
el proceso Luanti. En Linux le carga con `LD_PRELOAD` un parche de reloj, compilado
una sola vez con gcc en `~/.cache/rl-navigation/`. Sin él, en WSL2 Craftium deja de
responder si pasa más de ~1 s entre dos `step`: Craftium mide la espera de Python con
`CLOCK_MONOTONIC` y el frame con `CLOCK_MONOTONIC_RAW`; en WSL2 esos relojes avanzan
a ritmos distintos (~1 %), el `dtime` del cliente queda negativo y el motor entra en
un bucle de colisiones casi infinito. El parche hace que ambos relojes coincidan.
Esto permite pausas largas (actualización de PPO, fase auxiliar de PPG) y
`SyncVectorEnv`/`AsyncVectorEnv`; se verificó con pausas de 60 s y de 2 a 8 entornos.

En WSL2 también añade `GALLIUM_DRIVER=d3d12`, para que Luanti renderice con la GPU
en vez de llvmpipe (CPU). `RL_NAVIGATION_SOFTWARE_RENDER=1` vuelve al render por CPU.
Con `sync_mode=True` cada entorno queda limitado a unos 60 pasos/s por el servidor
del motor; para más velocidad se usan varios entornos en paralelo.

Quien crea el entorno debe cerrarlo con `env.close()`, idealmente en `finally`.
No hay un wrapper especial de PPO: el entorno puede servir a otros agentes.

### `GOAL_INSTRUMENTATION`: código Lua generado

La cadena Lua se añade a `mods/craftium_env/init.lua` de la **copia privada de
cada ejecución**. Conserva la función de reinicio original y luego fija orientación
horizontal/vertical en cero, cancela la velocidad y exporta las coordenadas x/z
de `target_pos` a `worlds/<world_name>/rl_goal.json`.

Esto es instrumentación de la tarea y también fija parte del estado de reinicio:
no debe describirse como una modificación que solo observa sin intervenir.
Depende de variables/funciones del mod de la revisión instalada. No modifica el
motor original ni proporciona una posición del objetivo automáticamente en Gymnasium.

### `GoalInfo`

| Operación | Comportamiento |
|---|---|
| Constructor | Configura recepción/cierre, verifica referencias Lua y añade instrumentación |
| `reset(seed=...)` | Fuerza reinicio completo si hay seed explícita; lee la meta y añade info |
| `reset()` | Permite soft reset según el entorno; limpia el episodio mediante Lua |
| `annotate(info, success)` | Calcula distancia euclídea horizontal entre player_pos y meta |
| `step(action)` | Ejecuta la acción y añade distancia y éxito |
| `close()` | Cierra el entorno y atiende un canal desconectado sin ocultar ese caso |

`goal_distance` mide distancia en el plano x/z, no el camino más corto evitando
obstáculos. `is_success` toma el valor de `terminated`: esa interpretación se
limita a SmallRoom/Room; otros mapas pueden terminar por derrota u otras causas.

El wrapper adapta miembros internos de Craftium (`mt`, `mt_chann`, `connfd`,
`run_dir`, `wait_close`). No son una interfaz portable garantizada entre versiones.
La recepción fija `SO_RCVTIMEO` en 30 segundos usando el formato Linux de `timeval`;
limita llamadas de recepción, no toda la duración de `step`. Al cerrar espera
5 segundos, luego intenta `terminate`, espera otros 5 y finalmente `kill`.
Solo manipula el proceso que corresponde a esa instancia.

### `NavigationReward`

El potencial es `Phi(s) = -goal_distance / distance_scale`.
La escala es fija y sale de la tabla `DISTANCE_SCALE` de `environments.py`: `hypot(10, 10)`
para SmallRoom y `hypot(18, 24)` para Room y los entornos propios. Esa tabla también define
qué entornos de Craftium acepta `Config.validate`.
Es una referencia geométrica, no una estimación por episodio ni necesariamente
una cota superior de todas las distancias posibles.

| Modo | Recompensa que devuelve |
|---|---|
| `native` | Recompensa original del entorno |
| `sparse` | 1 si hay éxito; 0 en las demás transiciones |
| `shaped` | Sparse + `gamma * Phi(siguiente) - Phi(actual)` |

Al terminar realmente, el potencial siguiente se fija en cero. En un truncamiento
se conserva el potencial del estado alcanzado. `reset` inicializa el potencial y
`step` falla si se invoca antes del primer reinicio. En un futuro entrenador,
el descuento debe coincidir con el usado para shaping; el tratamiento correcto
de bootstrap y las ventajas sigue siendo responsabilidad de los estudiantes.

Campos añadidos a `info`:

| Campo | Significado |
|---|---|
| `goal_distance` | Distancia horizontal al objetivo |
| `is_success` | Éxito según la interpretación de la habitación |
| `reward_native` | Recompensa original conservada |
| `reward_base` | Recompensa escasa 0/1 para comparación común |
| `reward_shaping` | Bonus potencial en shaped, cero en otros modos |

En `native`, reward_base no es la recompensa devuelta por `step`. En shaped y
sparse sí se cumple `reward = reward_base + reward_shaping`. No comparar el
retorno shaped directamente con el retorno sparse como medida de superioridad.

### `RGBStack`

Guarda `stack_frames` imágenes en una cola. Al reiniciar repite la primera imagen
para llenar el historial; cada paso añade la nueva y descarta la más antigua.
Concatena canales y transpone HWC a CHW. Cuatro RGB de 64 × 64 producen
`(12, 64, 64)` de tipo uint8, en rango 0–255 y del frame antiguo al nuevo.
No normaliza imágenes ni aplica una CNN. Coordenadas, distancia y éxito quedan
en `info` y no se concatenan a la observación.

## Entornos propios: `custom_envs.py`

Dos entornos derivados de Room para estudiar cuándo ayuda y cuándo engaña el shaping
por distancia euclidiana. Tienen la misma cámara, acciones, tope de 1000 pasos, recompensas
y escala de shaping que Room; solo cambia el mapa.

| Id | Cambio respecto de Room | Qué pone a prueba |
|---|---|---|
| `Craftium/RoomObstaculos-v0` | Muro de obsidiana de 1 bloque de alto en z = −10 (x −11 a 2), con una abertura de 2 bloques en cada extremo. El agente aparece en z −15,2 a −11,5 y el objetivo en z −8,0 a −0,8 | El shaping empuja contra el muro cuando el objetivo está al otro lado: hay que alejarse para llegar |
| `Craftium/RoomDistractor-v0` | Un bloque de lana azul en la zona del objetivo, a 3 m o más de él, que no da recompensa ni termina el episodio | Si el agente reconoce el objetivo por su color o va hacia cualquier bloque |

El muro no se puede pasar: Craftium no tiene acción de salto y el jugador solo sube
escalones de 0,6. El agente sí ve el objetivo por encima del muro.

**Cómo se arman.** El repositorio guarda solo lo que cambia: `craftium-envs-custom/<entorno>/`
replica la estructura de `craftium-envs/room` con su propio `mods/craftium_env/init.lua`.
`register_custom_envs()` copia Room del paquete instalado, pone encima esa carpeta y deja el
resultado en `~/.cache/rl-navigation/craftium-envs/<entorno>-<hash>` (o en `RL_NAV_ENVS_CACHE`).
El hash depende del contenido: si se edita un `init.lua`, se arma una carpeta nueva y la
anterior queda sin uso. Después registra cada id con el mismo `entry_point`, wrappers y kwargs
que `Craftium/Room-v0`, salvo `env_dir`. `make_env` lo llama tras `import craftium`.

Cada `init.lua` parte del de Room y conserva lo que `GoalInfo` y la recompensa necesitan:
la carpeta `craftium_env`, `target_pos`, `reset_environment`, `set_reward(-1.0)` por paso,
la terminación con distancia² < 5 y la semilla `fixed_map_seed`.

Los ids usan el prefijo `Craftium/` a propósito: `training.py` y `evaluation.py` tratan como
Craftium (entornos en paralelo, evaluación con recompensa sparse) a todo id que empiece así.

Hay que correr con `PYTHONPATH=src` desde la raíz de este repositorio, para que se importe
este `rl_navigation` y no otra copia. Si no, `register_custom_envs()` no encuentra
`craftium-envs-custom/` y lo avisa.

```bash
RL_NAV_SLOW=1 PYTHONPATH=src python -m pytest tests/test_custom_envs.py -v   # ~20 s
PYTHONPATH=src python scripts/random_baseline.py --env RoomObstaculos --episodes 100     --output results/final/custom/linea-base/random-RoomObstaculos.json
```

Las corridas usan la matriz de `experiments.py` con `--env RoomObstaculos` o
`--env RoomDistractor` y las mismas configs de Room (`configs/room_<algoritmo>.yaml`), así
que comparten hiperparámetros con Room. Son 2 entornos × 2 algoritmos × 2 recompensas
(sparse, shaped) × 3 semillas = 24 corridas, en `results/final/custom/`:

```bash
PYTHONPATH=src python -m rl_navigation.experiments --algorithm ppo --env RoomObstaculos     --rewards sparse shaped --output results/final/custom --run --n-envs 8
```

## Controles: `manual.py`

```bash
python -m rl_navigation.manual --env Craftium/SmallRoom-v0
```

El manual ejecuta el motor en un proceso separado usando render_mode='rgb_array'.
El proceso principal muestra esas imágenes con Pygame y lee la terminal sin
bloquear usando select. El primer frame se muestra después del reset, sin necesitar
una acción inicial. La cadencia solicitada es 30 pasos/s y se cambia con --fps.

| Entrada | Resultado |
|---|---|
| `0` | Una acción de espera |
| `1` | Una acción de avance |
| `2` / `3` | Una acción de giro en sentidos opuestos |
| `r` | Reiniciar el episodio |
| `q`, EOF o cerrar ventana | Solicitar salida y cierre del motor |
| Otro valor | Mostrar mensaje de acción inválida |

Cada número se confirma con Enter y se aplica una vez. **Entre comandos se
aplica 0 continuamente: el tiempo del mundo y el límite del episodio avanzan**.
No es una pausa real ni un controlador de aprendizaje. Al terminar o truncar,
el worker reinicia automáticamente; los mensajes de control se imprimen en terminal.

Con `--step-mode`, el worker espera comandos consultando la cola con un plazo
de 0.05 s para poder atender la señal de salida. No ejecuta acciones 0 automáticas:
cada comando numérico corresponde a un solo step. El visor sigue funcionando y,
con el parche de reloj de `make_env`, las pausas largas ya no bloquean el simulador.

### Funciones y comunicación

- `_environment_worker`: único dueño del entorno; reinicia con seed 123, aplica
  comandos y acciones 0, publica imágenes y eventos, y cierra en finally.
- `start_and_report`: adapta el arranque del motor para publicar su PID y carpeta.
- `_read_terminal`: consulta si existe una línea completa; no espera bloqueando
  el visor. EOF se interpreta como salida.
- `_stop_engine`: en un cierre forzado, comprueba PID, carpeta y ejecutable antes
  de terminar solamente el motor registrado.
- `main`: inicia multiprocessing con spawn, atiende eventos y muestra frames.

Hay una cola de comandos, una cola pequeña de frames, una cola de eventos y una
señal de parada. Si el consumidor es lento, se descartan frames; la simulación no
espera a que el usuario mire la imagen. Los errores del worker se muestran y
solicitan cierre. Esto mantiene la interfaz fuera de una recepción C bloqueante;
no corrige todos los errores internos que pueda tener Craftium.

Al salir, el proceso principal permite un cierre limpio durante hasta 45 segundos.
Si el worker no responde, termina ese proceso y limpia su motor registrado.
No se matan otras instancias del equipo. Si se sale antes de recibir la notificación
del PID, esa identificación puede no estar disponible; evitar cerrar durante
el arranque salvo que sea necesario. El visor requiere Linux/WSLg y su ventana
no se reenvía automáticamente mediante SSH. --onscreen afecta el motor interno,
no la ventana del visor, y puede abrir además una ventana de Luanti.

## Diagnóstico y prueba: `smoke.py`

`doctor()` imprime/devuelve versiones y GPU. `main()` acepta:

| Opción | Efecto |
|---|---|
| `--doctor` | Solo diagnóstico de dependencias/CUDA |
| `--env` | ID; por defecto SmallRoom |
| `--episodes` | Episodios aleatorios; por defecto tres |
| `--horizon` | Máximo de pasos por episodio; entero positivo, por defecto 100 |
| `--human` | Solicitar render humano |
| `--onscreen` | Cambiar render interno SDL |
| `--output` | JSON de salida; PNG con el mismo nombre base cuando corresponda |

Cada episodio usa seed `31415 + índice`; el espacio de acciones se siembra con
31415. El horizonte por defecto es 100 pasos y se cambia con `--horizon`.
El JSON registra el horizonte solicitado; el episodio puede terminar antes por éxito.
Comprueba pertenencia de la
observación a su espacio y recompensa finita. Registra pasos, retorno, distancia
inicial, indicadores de fin y si la imagen cambió respecto a la primera.
La velocidad incluye preparación/reset/cierre, no es un benchmark aislado del motor.
Las comprobaciones usan `assert`; no ejecutar esta prueba con Python `-O`.

El diagnóstico no prueba renderizado. El PNG es un frame final, no un video.
En Craftium el retorno de smoke corresponde a shaped, no a reward_base.
El programa crea la carpeta de salida y sobrescribe destinos existentes.

## Configuración: `config.py` y YAML

`CRAFTIUM_REVISION` fija `8eb8707cb756df47e76131a0058ab724d2383c76`.
`Config.load(path)` lee YAML, rechaza claves desconocidas y llama `validate()`.
`Config(...)` directamente no valida de forma automática. `save(path)` escribe
todos los campos y no crea la carpeta padre. Los campos ausentes en YAML usan
los siguientes valores de la dataclass, no un conjunto óptimo demostrado:

| Campo(s) | Valor(es) por defecto | Significado |
|---|---|---|
| `algorithm` | ppo | Selección futura; no instancia un algoritmo por sí sola |
| `env_id`, `reward_mode` | CartPole-v1, native | Tarea y función de recompensa |
| `seed` | 100 | Semilla inicial de entrenamiento |
| `total_steps`, `rollout_steps` | 200000, 1024 | Presupuesto y tamaño futuro de recolección |
| `batch_size`, `epochs` | 64, 10 | Minibatch y épocas futuras |
| `learning_rate` | 0.0003 | Tasa de aprendizaje futura |
| `gamma`, `gae_lambda` | 0.99, 0.95 | Descuento y parámetro futuro de GAE |
| `clip_epsilon` | 0.2 | Clipping futuro de PPO |
| `entropy_coef`, `value_coef` | 0.01, 0.5 | Pesos futuros de pérdidas |
| `max_grad_norm`, `target_kl` | 0.5, 0.03 | Límites futuros de actualización |
| `hidden_size`, `stack_frames` | 64, 4 | Tamaño futuro de red e historial visual |
| `aux_interval`, `aux_epochs` | 8, 6 | Frecuencia/épocas futuras de PPG |
| `aux_kl_coef`, `aux_memory_mib` | 1.0, 1024 | Penalización KL y memoria máxima del buffer auxiliar de PPG |
| `aux_rollouts_per_minibatch` | 0 (= n_envs) | Rollouts por minibatch de la fase auxiliar; 2 en SmallRoom |
| `device`, `torch_threads` | auto, 4 | Dispositivo solicitado e hilos CPU |
| `eval_interval`, `eval_episodes` | 25000, 10 | Frecuencia y episodios de validación futura |
| `eval_seed`, `final_eval_seed` | 1000000, 2000000 | Inicio de rangos de evaluación |
| `final_eval_episodes` | 100 | Episodios finales previstos |
| `max_episode_steps` | 500 | Límite de episodio |
| `offscreen` | true | Render interno SDL fuera de pantalla |
| `output_dir` | results/cartpole-ppo | Carpeta futura de ejecución |

`validate()` revisa opciones soportadas, parámetros positivos y rangos de seeds.
No es un validador exhaustivo de tipos ni garantiza por sí solo que todas las
semillas usadas por un programa futuro estén separadas. YAML vacío no tiene un
mensaje específico. Los borradores CartPole y navegación deben revisarse antes
de usarlos para experimentos finales.

`seed_everything` siembra Python, NumPy y PyTorch, fija hilos y ajustes cuDNN.
Gymnasium y Lua requieren su propio reset/seed. No se promete igualdad exacta
de píxeles o resultados entre ejecuciones. `write_json` escribe UTF-8, rechaza
NaN/Inf, no crea carpetas ni convierte tipos NumPy y no escribe atómicamente.

## Evaluación y referencia aleatoria

`evaluation.evaluate(agent, config, episodes, seed_start, video_path)` crea un
entorno separado con recompensa sparse en Craftium y native en CartPole.
Llama `act(obs, deterministic=True)` sin llamar a update. Cambia policy/critic a
modo eval y restaura su modo anterior. El agente debe ofrecer esas dos redes y
devolver `(acción, log_prob, valor)`; los dos últimos elementos se ignoran.

`eval()` no desactiva autograd ni evita un act() que modifique parámetros: la
inferencia del agente debe cumplir ese contrato. `isolated_rng()` restaura RNG
globales Python/NumPy/PyTorch; no restaura RNG propios de objetos ni Lua.

Devuelve lista de episodios y retorno base medio, tasa de éxito y pasos medios
de episodios exitosos. Sin éxitos, el último valor es None. Esa media excluye
fallos y debe interpretarse junto con la tasa de éxito. CartPole considera éxito
alcanzar el horizonte configurado. Los episodios usan seeds consecutivas.
Un video opcional graba solo el primer episodio a 20 fps; no transmite en vivo.

`evaluation.main` carga claves `config`, `shape` y `n_actions` del checkpoint
con `weights_only=True` y necesita un agente con `load()`. Como `make_agent` está
vacío, `rl-evaluate` no evalúa modelos hasta que el equipo lo implemente.

`scripts/random_baseline.py` sí puede llamar evaluate con `RandomAgent`: elige
una de cuatro acciones uniformemente con RNG propio seed 2026. Ignora la imagen
y el argumento deterministic; las identidades policy/critic no aprenden.
Usa horizontes 500/1000 salvo `--horizon`, y seeds finales de Config.
Crear antes la carpeta de `--output`. El script se ejecuta al importarlo, por lo
que debe lanzarse como programa, no importarse como biblioteca.

## Experimentos y análisis

`experiments.matrix` genera las corridas de Room de un algoritmo: 3 recompensas
(native, sparse, shaped) × 3 semillas (100, 200, 300) = 9, en orden de prioridad
(semilla 100 primero; luego 200 y 300 de shaped y sparse; al final native). PPO y PPG
se lanzan por separado con `--algorithm`. Sin `--run` solo lista; con `--run` entrena
con `--n-envs` entornos (8 por defecto), salta las corridas con `evaluation.json` y
retoma las interrumpidas. Carpetas: `<entorno>-<algoritmo>-<recompensa>-seed<N>`.

`scripts/grafico_resultados.py` recibe cualquier lista de carpetas de corrida, agrupa
por entorno y recompensa, promedia por semilla (media ± desviación) y dibuja PPO y PPG
en el mismo panel; con `--tabla` guarda la evaluación final en Markdown.

`analysis.main` busca `evaluation.json` y espera, en la misma carpeta,
`config.yaml` y `metrics.jsonl`. El YAML identifica algoritmo, entorno, recompensa
y seed. El JSON necesita success_rate, mean_return_base y mean_steps_success.
Cada línea JSON de evaluación en metrics.jsonl necesita kind='evaluation',
step, seconds y success_rate para construir curvas.

Produce runs.csv, summary.csv y, si hay curvas, learning_curves.csv y PNG por
entorno/eje. Si existen las cuatro condiciones comparables, genera contrastes
descriptivos por seed y resúmenes factoriales. La interacción es la diferencia
entre el efecto de shaping en PPG y su efecto en PPO. Solo usa filas completas;
no realiza inferencia estadística ni bandas de confianza. La desviación estándar
con una sola seed no está definida. Archivos faltantes o formatos diferentes
requieren adaptar el lector. Los outputs de análisis se sobrescriben.

## Instalación y servidor: scripts Bash

Todos usan `set -euo pipefail` para detener errores comunes y variables no definidas.
Son preparadores de infraestructura; no son comandos rutinarios de cada sesión.

| Script | Requisitos y efectos |
|---|---|
| `setup_ubuntu.sh` | Usuario normal con sudo; apt instala bibliotecas, crea/actualiza venv, instala paquete editable, llama build y exporta lock |
| `build_craftium.sh` | Requiere git/CMake/compilador/venv; fija revisión/submódulos, compila con 4 trabajos, copia recursos y crea MANIFEST.in en vendor; instala paquete y guarda revisión |
| `provision_wsl.sh` | Root; crea gabriel si falta, copia proyecto solo si no existe, instala apt y prepara Python/Craftium como gabriel |
| `setup_ssh_server.sh` | Root en Ubuntu noble con systemd; instala OpenSSH/tmux/Tailscale desde repositorio firmado y configura localhost:2222 por clave |
| `enable_private_ssh.sh` | Root, Tailscale autenticado; escribe localhost e IP privada, permite gabriel/kaori/umi y reinicia SSH |

El lock excluye Craftium y el paquete local: estos se instalan desde sus fuentes.
Los rangos de pyproject se resuelven durante instalación; sin lock no se garantiza
el mismo conjunto de versiones en otra fecha. El build aborta si la revisión de
vendor es distinta, pero no audita cambios locales de ese árbol.

El script SSH inicial enmascara servicios durante instalación y deja autenticación
por contraseña, root y X11 desactivados. Reejecutarlo restablece escucha local y
AllowUsers gabriel; puede interrumpir accesos remotos. No ejecutarlo desde la
sesión remota como mantenimiento rutinario.

Ninguno de los scripts crea kaori/umi, instala sus claves ni comparte el nodo
Tailscale. Esas cuentas y rlteam fueron creados durante la preparación administrativa
de este servidor. Se concedió acceso al código común y se crearon carpetas de
resultados por usuario. Los permisos actuales no aíslan los procesos de GPU ni
evitan ediciones simultáneas: el equipo debe coordinarse.

La prueba SSH utilizó una clave temporal, retirada después. No hay una clave
privada de acceso incorporada al proyecto. El inicio automático de WSL con Windows
y una conexión real desde las casas de los compañeros siguen siendo verificaciones
separadas; instalar servicios no confirma acceso remoto.

## Pruebas y archivos de soporte

`NavigationFixture` simula una imagen RGB y una transición de distancia 10 a 5.
Sus acciones se ignoran. Los siete casos cubren tres transiciones de shaping,
sparse sin éxito, historial RGB, matriz de configuraciones y valores inválidos.
No incluyen entrenamiento, PPO/PPG ni renderizado real.

`test_simulator_process.py` compila el parche de reloj y comprueba en un
subproceso que ambos relojes coinciden; también revisa las variables del proceso
Luanti. Las pruebas que necesitan Linux y gcc se omiten si faltan.

`check_simulator.py` inicia SmallRoom, prueba soft reset, repite seed y abre dos
instancias con igual seed para comparar distancia y puertos. Registra igualdad de
imágenes como dato, sin exigirla. Escribe una ruta fija y requiere results/ existente;
no lanzarlo en paralelo sin coordinar ni interpretar sus resultados como prueba
de determinismo completo.

`pyproject.toml` declara versión del paquete, dependencias y cinco entradas CLI.
`pip install -e '.[test]'` instala de forma editable y añade pytest. Craftium se
construye por separado. `.gitignore` excluye dependencias compiladas, caches,
resultados y logs; por ello los resultados requieren una política de respaldo
aparte. `.gitattributes` solicita finales LF para Python/Bash/Lua en Git.

## Visualización futura y qué queda por hacer

Los ejemplos de README sobre SummaryWriter registran imágenes/métricas y permiten
abrir TensorBoard a través de un túnel SSH. Son instrumentación, no una solución
de RL. Todavía deben integrarse con la instancia que entrenen los estudiantes.
No hay visor web de video fluido ni streaming del juego implementado.

El equipo debe implementar y explicar agente/redes, almacenamiento, retornos/GAE,
objetivos de PPO y la eventual fase PPG, entrenamiento, inferencia sin aprendizaje,
checkpoints y sus pruebas. También debe revisar estas herramientas auxiliares,
confirmar el alcance con el docente y adaptar configuraciones/métricas al diseño
final. Esta documentación no sustituye esa comprensión ni una defensa del código.
