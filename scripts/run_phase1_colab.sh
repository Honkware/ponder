#!/usr/bin/env bash
set -euo pipefail

# Run Phase 1 baseline scoring on a single Colab GPU session and always tear down on exit.
SESSION="${COLAB_SESSION:-phase1}"
GPU="${COLAB_GPU:-A100}"
EVAL_PARQUET="${1:-data/phase1_eval.parquet}"
OUT_DIR="${2:-results/phase1}"
MODELS="${PHASE1_MODELS:-temporal_23m temporal_79m maia3_79m_raw maia3_79m_calibrated otter dsc_150m allie_2_1_raw allie_2_1_calibrated}"

export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$OUT_DIR"

colab_cmd() {
  if [ -n "${COLAB_CONFIG:-}" ]; then
    colab --config "$COLAB_CONFIG" "$@"
  else
    colab "$@"
  fi
}

cleanup() {
  echo "[run_phase1_colab] stopping session $SESSION..." >&2
  colab_cmd stop -s "$SESSION" || true
}
trap cleanup EXIT

TARBALL="/tmp/ponder_${SESSION}.tar.gz"
git archive --format=tar.gz -o "$TARBALL" HEAD
echo "[run_phase1_colab] provisioning $GPU session '$SESSION'..." >&2
colab_cmd new -s "$SESSION" --gpu "$GPU" --high-mem || colab_cmd new -s "$SESSION" --gpu "$GPU"
colab_cmd status -s "$SESSION"

colab_cmd upload -s "$SESSION" "$TARBALL" /content/ponder.tar.gz
colab_cmd upload -s "$SESSION" "$EVAL_PARQUET" /content/phase1_eval.parquet

colab_cmd exec -s "$SESSION" --timeout 600 <<'PY'
import os, subprocess
subprocess.run("mkdir -p /content/ponder && tar -xzf /content/ponder.tar.gz -C /content/ponder", shell=True, check=True)
subprocess.run("pip install -q -e /content/ponder", shell=True, check=True)
os.makedirs("/content/out", exist_ok=True)
print("Bootstrapped /content/ponder cleanly")
PY

# Pass HF token via /content/.hf_token then move into ~/.cache/huggingface/token (0600).
if [ -f "$HOME/.cache/huggingface/token" ]; then
  colab_cmd upload -s "$SESSION" "$HOME/.cache/huggingface/token" /content/.hf_token
  colab_cmd exec -s "$SESSION" <<'PY'
import os, shutil
os.makedirs("/root/.cache/huggingface", mode=0o700, exist_ok=True)
shutil.move("/content/.hf_token", "/root/.cache/huggingface/token")
os.chmod("/root/.cache/huggingface/token", 0o600)
PY
fi

for model in $MODELS; do
  echo "[run_phase1_colab] scoring $model..." >&2
  colab_cmd exec -s "$SESSION" --timeout 1800 <<PY
import os, subprocess
env = os.environ.copy()
tok_path = "/root/.cache/huggingface/token"
if os.path.isfile(tok_path):
    env["HF_TOKEN"] = open(tok_path).read().strip()
cmd = [
    "python3", "/content/ponder/colab/phase1_score.py",
    "--model", "$model",
    "--input", "/content/phase1_eval.parquet",
    "--output", "/content/out/preds_${model}.parquet",
    "--summary-json", "/content/out/summary_${model}.json",
    "--batch-size", "256",
]
subprocess.run(cmd, check=True, env=env)
PY
  colab_cmd download -s "$SESSION" "/content/out/preds_${model}.parquet" "$OUT_DIR/preds_${model}.parquet"
  colab_cmd download -s "$SESSION" "/content/out/summary_${model}.json" "$OUT_DIR/summary_${model}.json"
done

colab_cmd usage
echo "[run_phase1_colab] complete; results saved in $OUT_DIR" >&2
