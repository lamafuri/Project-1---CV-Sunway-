#!/usr/bin/env bash
# One-time preparation of a fresh Ubuntu 22.04/24.04 EC2 instance for UDDHAR.
#
#   curl -fsSL https://raw.githubusercontent.com/lamafuri/Project-1---CV-Sunway-/main/scripts/ec2-setup.sh | bash
#   # or copy this file over and run: bash ec2-setup.sh
#
# Installs Docker, adds swap (the frontend build needs more than 1 GB RAM),
# clones the repo to ~/uddhar and starts the stack once. After this, every
# push to main is deployed by .github/workflows/deploy.yml.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/lamafuri/Project-1---CV-Sunway-.git}"
APP_DIR="$HOME/uddhar"

echo "==> Installing Docker and Git"
sudo apt-get update -y
sudo apt-get install -y ca-certificates curl git
if ! command -v docker >/dev/null 2>&1; then
    curl -fsSL https://get.docker.com | sudo sh
fi
sudo usermod -aG docker "$USER"
sudo systemctl enable --now docker

echo "==> Adding 2 GB swap (skipped if swap already exists)"
if [ -z "$(swapon --show)" ]; then
    sudo fallocate -l 2G /swapfile
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile
    sudo swapon /swapfile
    echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

echo "==> Cloning the repository"
if [ ! -d "$APP_DIR/.git" ]; then
    git clone "$REPO_URL" "$APP_DIR"
fi

if [ ! -f "$APP_DIR/.env" ]; then
    printf 'INFERENCE_MODE=stub\nGEMINI_API_KEYS=\n' > "$APP_DIR/.env"
    chmod 600 "$APP_DIR/.env"
fi

# The deploy workflow sets SETUP_ONLY=1: it writes .env and starts the
# stack itself right afterwards.
if [ "${SETUP_ONLY:-0}" = "1" ]; then
    echo "==> Server prepared (SETUP_ONLY, not starting the stack)"
    exit 0
fi

echo "==> First build and start (about 10-20 minutes)"
cd "$APP_DIR"
# The docker group membership only applies to new logins, so use sudo here.
sudo docker compose -f docker-compose.prod.yml up -d --build

for i in $(seq 1 30); do
    if curl -fsS http://localhost/api/health; then
        echo
        echo "==> Done. Open http://<this server's public IP>/"
        exit 0
    fi
    sleep 5
done
echo "Backend did not become healthy; check: sudo docker compose -f docker-compose.prod.yml logs" >&2
exit 1
