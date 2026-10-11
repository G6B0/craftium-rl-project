# Git y desarrollo del equipo

Repositorio privado: https://github.com/G6B0/craftium-rl-project.
Contiene las herramientas auxiliares suministradas con IA; los algoritmos siguen
por implementar por los estudiantes. Las cuentas Linux no son cuentas GitHub.
Gabriel debe invitar las cuentas GitHub reales de sus compañeros al repositorio.

## Carpetas y ramas

La base del servidor está en `/home/gabriel/rl-navigation` y permanece en `main`.
No cambiar su rama mientras otras personas utilizan esa carpeta.
Cada integrante dispone de una copia independiente:

| Cuenta Linux | Copia de trabajo | Rama inicial |
|---|---|---|
| gabriel | `/home/gabriel/projects/craftium-rl-project` | `feature/gabriel` |
| kaori | `/home/kaori/projects/craftium-rl-project` | `feature/kaori` |
| umi | `/home/umi/projects/craftium-rl-project` | `feature/umi` |

`main` contiene la versión integrada. Las ramas personales iniciales separan el
trabajo; también pueden crear ramas por tarea, por ejemplo `feature/ppo-rollout`.
Los cambios se integran mediante Pull Requests revisadas por otro integrante.
Esta es una convención del equipo, no una protección automática de GitHub.

## Entrar a su copia desde SSH

```bash
cd "$HOME/projects/craftium-rl-project"
source /home/gabriel/rl-navigation/.venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "results/$USER"
python -c "import rl_navigation; print(rl_navigation.__file__)"
```

La última línea debe apuntar a su copia en `projects/`, no a la base compartida.
PYTHONPATH permite reutilizar las dependencias de la venv común y ejecutar el código
de su copia. Repetir esos comandos al abrir otra terminal o sesión tmux.
No usar `pip install -e .` en la venv compartida desde cada copia: cambiaría el
paquete editable para todos. Si necesitan dependencias incompatibles, preparar
venvs independientes de forma acordada.

Git no copia `.venv`, Craftium compilado, mundos temporales ni resultados.
Eso es intencional: GitHub versiona código/documentación/configuración, no los
modelos grandes ni los procesos que están entrenando.

## Identidad y autenticación individuales

Antes del primer commit, cada estudiante configura **su propia identidad**:

```bash
git config user.name "SU_NOMBRE"
git config user.email "SU_EMAIL_DE_COMMITS_GITHUB"
```

Pueden usar el correo noreply de su cuenta GitHub para no publicar su correo personal.
Las copias de kaori y umi no tienen identidad configurada automáticamente.
La clave para entrar al servidor no concede permisos de escritura en GitHub.
Cada estudiante debe autenticar Git con su propia cuenta; no reutilizar credenciales
de Gabriel ni guardar tokens en código, YAML o documentación.
Para GitHub por HTTPS, usar GitHub CLI o un gestor de credenciales; no introducir
tokens en URLs del remoto. Consultar al administrador para instalar/configurar
GitHub CLI dentro de Ubuntu si desean utilizar `gh auth login` allí.

Las copias iniciales se obtuvieron localmente de la base del servidor y luego
su remoto `origin` se fijó al repositorio privado de GitHub. Leer/editar/crear
commits funciona localmente; fetch/push requieren acceso y autenticación GitHub.

## Ciclo de desarrollo

Antes de una tarea y sin cambios pendientes:

```bash
git status
git fetch origin
git switch main
git pull --ff-only origin main
git switch feature/kaori
git merge main
```

Umi y Gabriel cambian el nombre de rama. Si hay cambios pendientes, guardarlos
en un commit antes de cambiar de rama. Resolver conflictos entendiendo ambas
versiones; no usar comandos de descarte para ocultarlos.

Durante el trabajo:

```bash
git status
git diff
pytest -q
git add RUTA_DEL_ARCHIVO
git commit -m "Describe el cambio concreto"
git push -u origin feature/kaori
```

Reemplazar RUTA_DEL_ARCHIVO por los archivos que realmente quieran incluir.
Revisar el diff antes del commit. Las siete pruebas actuales cubren herramientas
del entorno; deberán añadir pruebas del algoritmo que escriban ustedes.

Después de subir, abrir una Pull Request hacia `main` en GitHub, describir el
cambio y cómo se verificó, pedir revisión e integrar cuando esté acordado.
No ejecutar el entrenamiento desde una carpeta mientras se cambia su código:
usar una copia/commit estable y guardar el SHA junto a los resultados.

## Actualizar la base del servidor

Solo Gabriel actualiza `/home/gabriel/rl-navigation`, cuando no haya ejecuciones
que dependan de esa copia y no tenga cambios locales pendientes:

```bash
cd /home/gabriel/rl-navigation
git status
git switch main
git pull --ff-only origin main
```

La copia de Windows del proyecto ChatGPT es otra copia Git independiente.
No se sincroniza automáticamente con Ubuntu. Hacer los cambios de desarrollo
en la copia Linux de cada integrante y usar Git para intercambiarlos; no copiar
una carpeta completa encima de otra para actualizar ramas.

## Respaldo y resultados

`.gitignore` excluye resultados, venv, vendor, caches, logs y mundos temporales.
Las claves/tokens no deben entrar al repositorio aunque existan reglas de exclusión.
Guardar y respaldar modelos/métricas aparte; un push no respalda archivos ignorados.
No versionar archivos de `sources/` del proyecto ChatGPT.
