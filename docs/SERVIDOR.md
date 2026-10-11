# Servidor del equipo

Ubuntu 24.04 LTS (Noble Numbat), de 64 bits, en WSL2 con RTX 4060.
Esta es la versión instalada y utilizada en el servidor del proyecto.
Se conserva Kali/OpenVAS sin cambios.
SSH usa el puerto 2222, claves públicas y cuentas separadas: gabriel, kaori, umi.
Hasta completar Tailscale solo escucha en localhost; el acceso remoto sigue pendiente.
No es necesario abrir puertos en el router.

Comprobaciones realizadas: servicios SSH y tailscaled activos, siete pruebas de
herramientas aprobadas, conexión SSH autenticada como kaori y reconocimiento de
la RTX 4060 desde esa sesión. Se utilizó una clave temporal que fue retirada.
Umi también puede importar el proyecto y acceder al entorno Python compartido.
Todavía no se ha comprobado una conexión desde otra casa.

## Sistema operativo de los compañeros

Para conectarse por SSH y entrenar en el servidor, kaori y umi **no necesitan
instalar Ubuntu ni tener GPU**. Pueden usar Windows, Linux o macOS con un cliente
SSH y Tailscale: Python, Craftium y los entrenamientos se ejecutan en el servidor.

Si también desean ejecutar el proyecto localmente, usar **Ubuntu 24.04 LTS
(Noble Numbat), de 64 bits**, con Python 3.12. En Windows, instalarlo en WSL2:

```powershell
wsl --install -d Ubuntu-24.04
```

La instalación local es opcional para trabajar mediante SSH. No necesitan crear
una máquina de VirtualBox para conectarse al servidor.

## 1. Vincular el servidor a Tailscale

Gabriel ejecuta en PowerShell y abre el enlace de autenticación que aparezca:

```powershell
wsl -d Ubuntu-24.04 -u root -- tailscale up --hostname=rl-gabriel
```

Cada compañero instala Tailscale en su computador y usa su propia cuenta.
Desde la consola web de Tailscale, Gabriel comparte únicamente la máquina
`rl-gabriel` con cada compañero usando Share. La configuración de acceso
debe permitir TCP 2222 hacia esa máquina. No usar Tailscale Funnel.

Después de iniciar sesión:

```powershell
wsl -d Ubuntu-24.04 -u root -- bash /home/gabriel/rl-navigation/scripts/enable_private_ssh.sh
```

Ese script añade únicamente la IP privada Tailscale al servicio SSH.
Si esa IP cambia, volver a ejecutarlo. Este servicio es OpenSSH sobre Tailscale;
no usa la función Tailscale SSH.

## 2. Claves públicas

Cada integrante ejecuta en su computador:

```bash
ssh-keygen -t ed25519 -C "proyecto-rl"
```

Aceptar la ubicación o elegir una distinta si ya existe una clave; no sobrescribirla.
Elegir una frase de protección. Compartir solo `id_ed25519.pub`, nunca la clave privada.
Gabriel puede entregar esas líneas públicas en este chat para instalarlas en la
cuenta correspondiente. Las cuentas kaori y umi no tienen acceso hasta hacerlo.

Para instalar manualmente una clave, entrar como root:

```powershell
wsl -d Ubuntu-24.04 -u root
```

Ejemplo para kaori: crear `/home/kaori/.ssh/authorized_keys`, añadir allí la línea pública,
y ejecutar `chown -R kaori:kaori /home/kaori/.ssh`, `chmod 700 /home/kaori/.ssh`
y `chmod 600 /home/kaori/.ssh/authorized_keys`. Repetir para umi y gabriel.

## 3. Conectarse y comprobar la GPU

Reemplazar la IP por la mostrada por el script; no es la IP de Internet:

```bash
ssh -p 2222 kaori@IP_TAILSCALE
cd /home/gabriel/rl-navigation
source .venv/bin/activate
rl-smoke --doctor
```

Verificar la huella del servidor en la primera conexión. La huella se obtiene con:
`wsl -d Ubuntu-24.04 -u root -- ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`.
La GPU corresponde al servidor, por lo que los compañeros no necesitan una GPU local.

## 4. Mantener una sesión al desconectarse

```bash
tmux new -s trabajo
```

Dentro de tmux se ejecutarán los comandos de entrenamiento que escriban los estudiantes.
Separar la sesión con Ctrl+B y después D; retomarla con `tmux attach -t trabajo`.
Guardar resultados individuales en `results/$USER/`. Coordinar inicialmente un solo
entrenamiento con GPU a la vez, hasta medir el consumo real de memoria.
El código común es compartido: evitar editar simultáneamente el mismo archivo;
cuando exista repositorio Git, usar copias separadas por integrante.

## 5. Disponibilidad y limitaciones

El computador debe estar encendido, conectado a Internet y sin suspensión.
tmux sobrevive a la desconexión SSH, pero no a apagar Windows o terminar WSL.
Después de reiniciar Windows, iniciar Ubuntu con `wsl -d Ubuntu-24.04 -u gabriel`.
Mantener esa terminal de Ubuntu abierta durante el trabajo del equipo.
SSH y tailscaled están habilitados dentro de Ubuntu; todavía no se configuró
inicio automático de WSL con Windows. Comprobar después de un reinicio antes de
prometer disponibilidad permanente.

Los algoritmos generados por IA fueron retirados. Los resultados históricos
conservados no representan implementaciones de los estudiantes.

Referencias: https://tailscale.com/docs/features/sharing y
https://docs.nvidia.com/cuda/wsl-user-guide/index.html.
