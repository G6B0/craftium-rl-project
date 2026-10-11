#!/usr/bin/env bash
# Habilitar SSH en localhost y en la IP privada de un Tailscale ya autenticado.
# Uso como root: bash scripts/enable_private_ssh.sh. Reinicia el servicio SSH.
# Nombres gabriel/kaori/umi fijos; sus cuentas y claves públicas deben existir aparte.
# No abre puertos del router, no comparte el nodo y no modifica políticas Tailscale.
set -euo pipefail
[[ $(id -u) == 0 ]] || { echo 'Ejecutar como root.'; exit 1; }
address=$(tailscale ip -4)
[[ $address =~ ^100\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo 'Primero iniciar sesión en Tailscale.'; exit 1; }
cat > /etc/ssh/sshd_config.d/00-rl-project.conf <<EOF
Port 2222
ListenAddress 127.0.0.1
ListenAddress ${address}
PermitRootLogin no
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
AllowUsers gabriel kaori umi
X11Forwarding no
EOF
/usr/sbin/sshd -t
systemctl restart ssh.service
echo "Acceso privado: ssh -p 2222 USUARIO@${address}"
