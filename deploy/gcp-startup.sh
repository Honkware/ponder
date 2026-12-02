#!/usr/bin/env bash
set -euo pipefail

# Provision a 2 GB swapfile so 1 GB RAM Always-Free e2-micro VMs do not OOM
# during docker build or model load.
if [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends docker.io git curl ca-certificates
systemctl enable --now docker

if [ -d /opt/ponder/.git ]; then
  git -C /opt/ponder pull --ff-only
else
  git clone https://github.com/Honkware/ponder.git /opt/ponder
fi

meta() {
  curl -fs -H "Metadata-Flavor: Google" \
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1" 2>/dev/null || true
}

TOKEN="$(meta lichess-bot-token)"
if [ -z "$TOKEN" ]; then
  echo "ERROR: instance metadata attribute 'lichess-bot-token' is empty" >&2
  exit 1
fi

HF_TOKEN="$(meta hf-token)"
PONDER_MODE="$(meta ponder-mode)"
PONDER_THREADS="$(meta ponder-threads)"
PONDER_REPO="$(meta ponder-repo)"
PONDER_MODEL="$(meta ponder-model)"
PONDER_SYS2="$(meta ponder-sys2)"

PONDER_MODE="${PONDER_MODE:-adaptive}"
PONDER_THREADS="${PONDER_THREADS:-2}"
PONDER_REPO="${PONDER_REPO:-Honkware/ponder-51m}"
PONDER_MODEL="${PONDER_MODEL:-ponder_51m_int8.onnx}"
PONDER_SYS2="${PONDER_SYS2:-ponder_51m_sys2_l128_3l.onnx}"

docker build -f /opt/ponder/deploy/Dockerfile -t ponder-bot /opt/ponder
docker rm -f ponder-bot || true

docker run -d \
  --name ponder-bot \
  --restart unless-stopped \
  -v /opt/ponder-cache:/app/.cache/huggingface \
  -e "LICHESS_BOT_TOKEN=${TOKEN}" \
  -e "HF_TOKEN=${HF_TOKEN}" \
  -e "PONDER_MODE=${PONDER_MODE}" \
  -e "PONDER_THREADS=${PONDER_THREADS}" \
  -e "PONDER_REPO=${PONDER_REPO}" \
  -e "PONDER_MODEL=${PONDER_MODEL}" \
  -e "PONDER_SYS2=${PONDER_SYS2}" \
  ponder-bot
