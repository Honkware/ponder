# Deploying Ponder (UCI & Lichess Bots)

Pure ONNX Runtime deployment requires no PyTorch and no GPU (`~250-350 MB` RAM for `Ponder-51M` INT8 + Stockfish 19).

## 1. Desktop GUIs (`ponder-uci`)

Install and point En Croissant, Nibbler, CuteChess, or Arena at `ponder-uci`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install ".[onnx]"

ponder-uci --repo Honkware/ponder-51m --model ponder_51m_int8.onnx --elo 1800
```

To attach System-2 with a local Stockfish 19 binary:

```bash
ponder-uci \
  --repo Honkware/ponder-51m \
  --model ponder_51m_int8.onnx \
  --sys2 ponder_51m_sys2_l128_3l.onnx \
  --stockfish /usr/local/bin/stockfish \
  --elo 1800
```

Supported UCI options include `UCI_LimitStrength`, `UCI_Elo`, `OpponentElo`, `UCI_ShowWDL`, `MultiPV`, `Temperature`, `TopP`, `AutoLatchTC`, `TimeControlBase`, `TimeControlInc`, `SimulateThinkTime`, `Move Overhead`, `Threads`, `Hash`, and `Ponder`.

## 2. Lichess Bot Account Setup

1. Create a fresh Lichess account and play `0` games on it.
2. Create a Personal API Token at `https://lichess.org/account/oauth/token/create` with the `bot:play` scope.
3. Upgrade the account to `BOT` (permanent):

```bash
curl -X POST https://lichess.org/api/bot/account/upgrade \
  -H "Authorization: Bearer YOUR_LICHESS_TOKEN"
```

## 3. Running `ponder-lichess-bot`

### Direct CLI (Single Adaptive Bot)

```bash
export LICHESS_BOT_TOKEN="lip_..."
# export HF_TOKEN="hf_..."   # only needed while the HF repo is private
ponder-lichess-bot \
  --mode adaptive \
  --repo Honkware/ponder-51m \
  --model ponder_51m_int8.onnx \
  --sys2 ponder_51m_sys2_l128_3l.onnx \
  --stockfish /usr/local/bin/stockfish \
  --health-port 7860
```

### Multi-Account Config (`bots.toml`)

Copy `deploy/bots.example.toml` to `bots.toml`, export your token environment variables, and run:

```bash
ponder-lichess-bot --config bots.toml --health-port 7860
```

### Docker (Oracle Cloud Ampere A1 ARM64, GCP `e2-micro` x86, or HF Spaces)

```bash
docker build -f deploy/Dockerfile -t ponder-bot .
docker run -d --restart unless-stopped \
  -e LICHESS_BOT_TOKEN="lip_..." \
  -e PONDER_MODE="adaptive" \
  -p 7860:7860 \
  ponder-bot
```

### `systemd` (24/7 Linux VM)

Copy `deploy/ponder-bot.service` to `/etc/systemd/system/ponder-bot.service`, place `LICHESS_BOT_TOKEN=...` in `/opt/ponder/.env`, then:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now ponder-bot
journalctl -u ponder-bot -f
```

### Google Cloud Always Free (`e2-micro`, `$0/mo` 24/7)

Run this in [Google Cloud Shell](https://shell.cloud.google.com) (already authenticated to your GCP project, no key sharing needed). Keep `us-central1`, `us-west1`, or `us-east1`, Standard Tier networking (`200 GB/mo` free egress), and `<= 30 GB` standard persistent disk to stay inside the Always Free tier:

```bash
export LICHESS_BOT_TOKEN="lip_YOUR_TOKEN"
# export HF_TOKEN="hf_YOUR_TOKEN"  # only needed while HF repo is private

gcloud compute instances create ponder-bot \
  --zone=us-central1-a \
  --machine-type=e2-micro \
  --boot-disk-size=20GB \
  --boot-disk-type=pd-standard \
  --network-tier=STANDARD \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --metadata=startup-script="#!/bin/bash
set -e
apt-get update && apt-get install -y docker.io git
systemctl enable --now docker
git clone https://github.com/Honkware/ponder.git /opt/ponder || (cd /opt/ponder && git pull)
docker build -f /opt/ponder/deploy/Dockerfile -t ponder-bot /opt/ponder
docker rm -f ponder-bot || true
docker run -d --name ponder-bot --restart unless-stopped \
  -e LICHESS_BOT_TOKEN='${LICHESS_BOT_TOKEN}' \
  -e HF_TOKEN='${HF_TOKEN:-}' \
  -e PONDER_MODE='adaptive' \
  -e PONDER_THREADS='2' \
  ponder-bot
"
```

