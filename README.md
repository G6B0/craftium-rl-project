# Proyecto universitario de aprendizaje por refuerzo

Esta carpeta contiene el PPO propio del equipo, PPG adaptado de CleanRL, el entorno
Craftium instrumentado y herramientas de instalación, exploración y análisis.
El actor-crítico y las pérdidas (`actor_critic.py`, `losses.py`), los rollouts y el buffer
(`rollout.py`), GAE (`gae.py`) y el bucle de entrenamiento (`training.py`) son del equipo;
`ppg.py` es código de CleanRL adaptado (ver su encabezado). PPO y PPG ya aprenden CartPole;
en Craftium falta comprobarlo (ver [Entrenar](#entrenar)).
La matriz de experimentos (`experiments.py`) sigue siendo un borrador, no una decisión definitiva.

La [guía completa del código](docs/CODIGO.md) explica cada archivo, los controles,
wrappers, recompensas, imágenes, configuración, evaluación, instalación y servidor.
Las clases y funciones incluyen docstrings en español dentro de sus archivos.

Repositorio privado del equipo: [craftium-rl-project](https://github.com/G6B0/craftium-rl-project).
La [guía de Git y ramas](docs/GIT.md) indica cómo usar las copias independientes
de gabriel, kaori y umi y cómo integrar cambios mediante Pull Requests.

## Primera presentación

Es una presentación de la propuesta: problema, algoritmos considerados, entorno,
diseño experimental, división del trabajo y viabilidad. No exige avances del algoritmo.
La comprobación técnica relevante es haber ejecutado el entorno.
SmallRoom y Room produjeron imágenes y episodios con acciones aleatorias en Ubuntu WSL2.
Esto prueba interacción con el simulador; no demuestra aprendizaje.
Los modelos y resultados anteriores generados con ayuda de IA son material histórico,
no avances de implementación de los estudiantes ni resultados finales del proyecto.

## Probar la instalación existente

Desde PowerShell:

```powershell
wsl -d Ubuntu-24.04 -u gabriel
```

Dentro de Ubuntu:

```bash
cd /home/gabriel/rl-navigation
source .venv/bin/activate
rl-smoke --doctor
pytest -q
rl-smoke --env Craftium/Room-v0
```

La lógica del entorno, los wrappers de recompensa y el análisis son herramientas
auxiliares suministradas con ayuda de IA y deben ser revisadas por el equipo.
`sources/` del proyecto ChatGPT es de solo lectura.

## Instalar en otro Ubuntu

Ubuntu 24.04 y Python 3.12. Craftium se construye desde la revisión
`8eb8707cb756df47e76131a0058ab724d2383c76`, con Gymnasium 0.29.1.

```bash
bash scripts/setup_ubuntu.sh
source .venv/bin/activate
rl-smoke --doctor
pytest -q
```

## Servidor compartido

Se eligió Ubuntu WSL2 para aprovechar la RTX 4060 y acceder por SSH desde otras casas.
Consultar `docs/SERVIDOR.md` para completar el acceso remoto.
No se ejecutarán entrenamientos de algoritmos generados por IA.

### 1. Conectarse desde su computador

Primero completar las claves SSH y el acceso privado descritos en
[SERVIDOR.md](docs/SERVIDOR.md). El servidor utiliza Ubuntu 24.04 LTS;
los compañeros pueden conectarse desde Windows, Linux o macOS sin instalar Ubuntu.

En una terminal **de su propio computador**:

```bash
ssh -p 2222 kaori@IP_TAILSCALE
```

Umi reemplaza `kaori` por `umi`. Reemplazar `IP_TAILSCALE` por la dirección privada
que entregue Gabriel. La primera conexión solicita verificar la huella del servidor.
Después de entrar, los comandos se ejecutan en el computador de Gabriel.

### 2. Qué hacer en la primera sesión

Dentro del servidor:

```bash
whoami
cd /home/gabriel/rl-navigation
source .venv/bin/activate
rl-smoke --doctor
nvidia-smi
pytest -q
mkdir -p "results/$USER"
```

`whoami` debe mostrar su cuenta. El diagnóstico debe indicar
`cuda_available: true`, RTX 4060 y Craftium instalado.
El entorno Python ya está preparado: se activa nuevamente al abrir cada terminal.
No necesitan reinstalar PyTorch o Craftium para cada sesión.

Coordinar con el equipo antes de lanzar una prueba del simulador:

```bash
rl-smoke --env Craftium/Room-v0 --episodes 3 --output "results/$USER/smoke-room.json"
```

Esta prueba ejecuta acciones aleatorias y guarda un resumen JSON y una imagen PNG.
Por defecto permite hasta 100 pasos por episodio. Para ampliar el límite y verlo
localmente en una ventana:

```bash
rl-smoke --env Craftium/Room-v0 --human --episodes 3 --horizon 1000 --output "results/$USER/smoke-room-visible.json"
```

`--horizon` debe ser un entero positivo. Es un máximo, no una duración garantizada:
el episodio termina antes si se cumple el objetivo. La ventana requiere ejecución
local con soporte gráfico; no se transmite mediante SSH normal.
No entrena ni demuestra aprendizaje. Para probar la habitación pequeña, cambiar
`Room-v0` por `SmallRoom-v0`. Repetir el mismo nombre de salida sobrescribe esa
prueba: usar nombres distintos si quieren conservar varias comprobaciones.

### 3. Qué pueden hacer y qué conviene hacer primero

#### Explorar manualmente el entorno desde el computador de Gabriel

En la terminal local de Ubuntu, con `.venv` activado y dentro de la carpeta del proyecto:

```bash
python -m rl_navigation.manual --env Craftium/SmallRoom-v0
```

Para explorar Room, usar:

```bash
python -m rl_navigation.manual --env Craftium/Room-v0
```

Para recuperar el control por pasos, sin acciones automáticas entre comandos:

```bash
python -m rl_navigation.manual --env Craftium/SmallRoom-v0 --step-mode
```

En ese modo, cada número y Enter avanza un paso; esperar no consume pasos.
La ventana sigue atendiendo eventos. Las pausas largas ya no bloquean el
simulador gracias al parche de reloj de `make_env` (ver docs/CODIGO.md).
El modo continuo sigue siendo el predeterminado.

Se abre una ventana con la vista del agente mediante WSLg. Las acciones se escriben
en **la terminal**, confirmando cada una con Enter:

| Entrada | Acción |
|---|---|
| `0` | Quedarse quieto |
| `1` | Avanzar |
| `2` / `3` | Girar en un sentido / en el otro |
| `r` | Reiniciar el episodio |
| `q` | Salir |

Cada número ejecuta una acción manual; entre comandos se envía la acción 0 a una
cadencia solicitada de 30 pasos/s. **El tiempo del entorno sigue avanzando mientras
esperas**. No es una pausa ni un control con WASD o el mouse. La ventana muestra
el primer frame sin necesitar introducir una acción. Para salir, usar q o cerrar
la ventana. `--fps` ajusta la cadencia de este visor, no la de los entrenamientos.
La terminal muestra distancia al objetivo, recompensa base, shaping y éxito.
Esta herramienta utiliza recompensa shaped; la prueba `rl-smoke` utiliza acciones
aleatorias. Ninguna de las dos entrena un agente.

Esta ventana local requiere WSLg; la sesión SSH normal de los compañeros no la
mostrará en sus computadores. Coordinar la ejecución con quien esté usando el simulador.

Pueden leer y editar el código compartido, ejecutar pruebas, explorar las
observaciones y recompensas, desarrollar sus algoritmos y guardar sus resultados.
La GPU y las dependencias pertenecen al servidor; su computador funciona como cliente.

Orden recomendado:

1. Comprobar instalación y ejecutar el agente aleatorio.
2. Revisar `environments.py` y entender acciones, observaciones y fin del episodio.
3. Acordar responsabilidades y el alcance que presentarán al profesor.
4. Implementar PPO ustedes mismos y validarlo primero en CartPole.
5. Integrarlo con Craftium; después incorporar la comparación y recompensas acordadas.

### Entrenar

Desde la carpeta del proyecto, con el entorno activado y `export PYTHONPATH="$PWD/src"`
(sin él se usa la copia base, que corre a 512×512). Usar `python -m rl_navigation...`
en vez de `rl-train`/`rl-evaluate` por la misma razón.

| Qué | Comando | Duración aprox. |
| --- | --- | --- |
| PPO en CartPole | `python -m rl_navigation.training --config configs/cartpole_ppo.yaml --n-envs 4` | minutos |
| PPG en CartPole | `python -m rl_navigation.training --config configs/cartpole_ppg.yaml --n-envs 4 --reward-scale 0.01` | minutos |
| PPO en SmallRoom | `python -m rl_navigation.training --config configs/smallroom_ppo.yaml --n-envs 8` | ~1 h + evaluación final |
| PPG en SmallRoom | `python -m rl_navigation.training --config configs/smallroom_ppg.yaml --n-envs 8` | algo más que PPO |
| Evaluar un checkpoint | `python -m rl_navigation.evaluation results/<corrida>/checkpoint.pt --episodes 20 --output results/<corrida>/eval.json` | |

- Velocidad medida en SmallRoom (RTX 4060, 2026-11-08): ~320 pasos/s con PPO y 8 entornos,
  ~196 con 4. PPG es algo más lento y además tiene la fase auxiliar.
- Cada corrida escribe en su `output_dir`: `config.yaml`, `metrics.jsonl`, `checkpoint.pt`,
  `train_state.pt`, `evaluation.json` y `run_info.json`. Si se corta, se retoma con
  `--resume` (y el mismo `--n-envs` y `--reward-scale`).
- `smallroom_ppo.yaml` y `smallroom_ppg.yaml` comparten hiperparámetros a propósito; si se
  cambia uno, cambiar el otro. Para la variante sin shaping, copiar el YAML con
  `reward_mode: sparse` y otro `output_dir`.
- En la consola: `ret` = retorno medio de entrenamiento, `kl` = cambio de la política,
  `ent` = entropía, `ev` = varianza explicada del crítico; cada `eval_interval` se imprime
  la tasa de éxito con recompensa base.
- Pendiente de decidir antes de la comparación final: PPO usa la CNN de `actor_critic.py` y
  PPG la IMPALA de CleanRL, así que hoy difieren en red además de algoritmo.

### Ver agentes y hacer videos y gráficos

Mismas condiciones que arriba (venv y `PYTHONPATH="$PWD/src"`). Las ventanas usan WSLg.

| Qué | Comando |
| --- | --- |
| Ver CartPole sin entrenar y entrenado | `python scripts/ver_agente_cartpole.py results/<corrida>/checkpoint.pt` |
| Ver un agente en Craftium | `python scripts/ver_agente_craftium.py [results/<corrida>/checkpoint.pt]` |
| Guardar checkpoints intermedios mientras entrena | `bash scripts/guardar_snapshots.sh results/<corrida> &` |
| Video antes/después (MP4) | `python scripts/video_agente.py results/<corrida> antes-despues.mp4 --pasos 0 final` |
| Video de progresión | `python scripts/video_agente.py results/<corrida> progresion.mp4 --pasos 0 12000 16000 final --progresion --semillas 0 1 2 3` |
| Imagen fija de un video de Craftium | `python scripts/imagen_fija.py antes-despues.mp4 portada.png` |
| Gráfico CartPole / SmallRoom | `python scripts/grafico_cartpole.py results/<carpeta> cartpole.png` · `python scripts/grafico_smallroom.py results/<carpeta> smallroom.png` |

- Los gráficos esperan subcarpetas `cartpole-ppo`, `cartpole-ppg`, `smallroom-ppo` y
  `smallroom-ppg` dentro de `results/<carpeta>`, y muestran un panel por algoritmo: no comparan.
- `--semillas`, `--progresion` y `--antes-falla` eligen qué episodio mostrar; en la
  presentación hay que decir que es un episodio elegido, no el promedio.
- En SmallRoom los episodios varían mucho (Craftium no repite exactamente el episodio con la
  misma semilla); para mostrar el aprendizaje sirve más el gráfico que un video de progresión.
- Canva no acepta MP4 subidos por la API: se sube la imagen fija y luego se arrastra el MP4
  encima en el editor.
- Los resultados de la presentación del 9 de noviembre están en el servidor, en
  `~gabriel/projects/craftium-rl-project/results/presentacion/` (fuera de Git; `cadena.log`
  registra qué se corrió).

Para desarrollar, usar la copia independiente de cada integrante descrita en
[GIT.md](docs/GIT.md); la base compartida del servidor permanece en `main`.
Coordinar qué componentes modifica cada integrante.
Guardar salidas en `results/$USER/` y no cambiar paquetes del entorno Python común
sin acordarlo. Inicialmente ejecutar **un entrenamiento con GPU a la vez**.
Cada experimento debe tener su propia carpeta, configuración, semilla, métricas
y checkpoints (`output_dir` distinto por corrida).

### 4. Trabajar sin perder la sesión al cerrar SSH

Dentro del servidor, crear una sesión de trabajo:

```bash
tmux new -s trabajo
cd /home/gabriel/rl-navigation
source .venv/bin/activate
```

Ejecutar allí las pruebas o, cuando exista, el entrenamiento del equipo.
Para dejarlo ejecutándose, pulsar **Ctrl+B**, soltar y pulsar **D**.
Después pueden cerrar SSH. Al reconectarse:

```bash
tmux ls
tmux attach -t trabajo
```

Las sesiones pertenecen a cada cuenta. `Ctrl+C` interrumpe el programa activo;
`exit` cierra la terminal. tmux mantiene procesos al desconectar SSH, pero no
cuando se apaga el computador o termina WSL.

Para observar la GPU desde otra terminal SSH:

```bash
watch -n 2 nvidia-smi
```

Eso muestra uso de GPU y memoria; no muestra la escena del entorno.

### 5. Ver el entorno y las métricas durante el entrenamiento

**Sí es posible**, pero SSH por sí solo transmite una terminal. La primera opción
propuesta es TensorBoard: curvas e imágenes periódicas del entorno en el navegador.
TensorBoard ya está instalado; **el registro de métricas e imágenes todavía debe
integrarse al entrenamiento de los estudiantes**. Abrir el panel no genera datos.

Una vez que su programa escriba eventos en `results/$USER/`, iniciar en una segunda
sesión del servidor (preferentemente dentro de tmux):

```bash
cd /home/gabriel/rl-navigation
source .venv/bin/activate
tensorboard --logdir "results/$USER" --host 127.0.0.1 --port 6006 --reload_interval 5
```

Usar 6006 para kaori, 6007 para umi y 6008 para gabriel si cada uno abre su panel.
Luego, en **otra terminal de su propio computador**, abrir el túnel:

```bash
ssh -N -o ExitOnForwardFailure=yes -p 2222 -L 16006:127.0.0.1:6006 kaori@IP_TAILSCALE
```

Mantener esa terminal abierta y visitar **http://127.0.0.1:16006** en su navegador.
Para umi, cambiar usuario y puerto remoto 6006 por 6007; el puerto local 16006
puede mantenerse si está libre en su computador. Si está ocupado, elegir otro
puerto local y usarlo también en la dirección del navegador.

El panel mostrará únicamente los datos que escriba el programa. En particular,
las imágenes requieren capturar frames de **la misma instancia que está entrenando**.
Crear otra instancia con el mismo mapa no permite observar automáticamente al agente.

Ejemplo de instrumentación para adaptar dentro de su futuro programa; este fragmento
solo registra imágenes, no implementa PPO ni un bucle de entrenamiento:

```python
import os
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

# Al iniciar una ejecución; conservar esta variable durante toda la ejecución.
run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
writer = SummaryWriter(f"results/{os.environ['USER']}/{run_id}/tensorboard")

# Después de un paso que ya haya ejecutado su entrenador.
# `env` es su entorno creado con render_mode="rgb_array";
# `paso` es su contador existente de interacciones.
if paso % 500 == 0:
    frame = env.render()
    if frame is not None:
        writer.add_image("entorno/vista", frame, global_step=paso, dataformats="HWC")
        writer.flush()

# Al terminar la ejecución, también si ocurre un error.
writer.close()
```

El fragmento presupone un frame RGB con forma alto × ancho × 3, no la observación
apilada de 12 canales. Las imágenes aparecerán en la sección de imágenes del panel;
actualizar el panel o activar su recarga automática para ver las nuevas capturas.
La frecuencia depende de la velocidad del entrenamiento, del registro y de la recarga:
**son capturas periódicas con retraso, no video fluido en tiempo real**.
Registrar cada paso puede ralentizar el experimento y ocupar mucho disco.

Para una transmisión fluida se puede añadir posteriormente un visor web que reciba
frames del entrenador. Esa herramienta aún no está implementada; sería infraestructura
de visualización y no reemplazaría la implementación de RL del equipo.
También pueden grabar episodios de evaluación para revisar el comportamiento después.

`--human` abre una ventana en el servidor y no en el computador de quien entra por SSH.
El servidor actual tiene desactivado X11 por SSH, por lo que no usar esa opción como
solución de visualización remota. Gabriel puede probar ventanas localmente en WSLg.

Referencia de las operaciones de registro:
[SummaryWriter de PyTorch](https://docs.pytorch.org/docs/2.14/tensorboard.html).

### 6. Copiar resultados a su computador

Desde una terminal **de su propio computador**, por ejemplo para descargar la prueba:

```bash
scp -P 2222 kaori@IP_TAILSCALE:/home/gabriel/rl-navigation/results/kaori/smoke-room.png .
```

`scp` usa `-P` mayúscula para el puerto. Cambiar usuario y ruta para descargar sus
JSON, gráficos o futuros videos. Para terminar una sesión SSH normal, ejecutar `exit`.
