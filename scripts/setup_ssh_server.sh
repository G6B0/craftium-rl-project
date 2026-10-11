#!/usr/bin/env bash
# Preparación inicial del servidor, como root en Ubuntu 24.04 con systemd.
# Instala OpenSSH/Tailscale y configura SSH por clave en localhost:2222.
# No autentica Tailscale, crea usuarios ni instala claves de los compañeros.
# Ejecutar localmente: reescribe la configuración y puede interrumpir accesos existentes.
set -euo pipefail
[[ $(id -u) == 0 ]] || { echo 'Ejecutar como root dentro de Ubuntu.'; exit 1; }
source /etc/os-release
[[ ${ID} == ubuntu && ${VERSION_CODENAME} == noble ]] || { echo 'Requiere Ubuntu 24.04.'; exit 1; }

# Evitar que la instalación publique un servicio con la configuración por defecto.
systemctl mask ssh.service ssh.socket
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y openssh-server tmux curl ca-certificates
install -d -m 0755 /usr/share/keyrings
curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/noble.noarmor.gpg -o /usr/share/keyrings/tailscale-archive-keyring.gpg
curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/noble.tailscale-keyring.list -o /etc/apt/sources.list.d/tailscale.list
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y tailscale

cat > /etc/ssh/sshd_config.d/00-rl-project.conf <<'EOF'
Port 2222
ListenAddress 127.0.0.1
PermitRootLogin no
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
AllowUsers gabriel
X11Forwarding no
EOF
ssh-keygen -A
# Solo generar claves de host que falten; no imprimir claves privadas.
install -d -m 0755 /run/sshd
/usr/sbin/sshd -t
systemctl unmask ssh.service
systemctl disable --now ssh.socket || true
systemctl enable --now ssh.service tailscaled.service
systemctl restart ssh.service
echo 'SSH preparado en 127.0.0.1:2222; acceso remoto pendiente de Tailscale y claves públicas.'
