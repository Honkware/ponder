FROM python:3.12-slim

ARG SF19_RELEASE=sf_19
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && \
    ARCH="$(dpkg --print-architecture)" && \
    if [ "$ARCH" = "arm64" ]; then \
      SF_ASSET="stockfish-linux-arm64-universal.tar.gz"; \
    else \
      SF_ASSET="stockfish-linux-x86-64-universal.tar.gz"; \
    fi && \
    curl -fL "https://github.com/official-stockfish/Stockfish/releases/download/${SF19_RELEASE}/${SF_ASSET}" -o /tmp/sf19.tar.gz && \
    mkdir -p /tmp/sf19 && tar -xzf /tmp/sf19.tar.gz -C /tmp/sf19 && \
    SF_BIN="$(find /tmp/sf19 -type f -perm /111 -name 'stockfish*' | head -n 1)" && \
    test -n "$SF_BIN" && install -m 0755 "$SF_BIN" /usr/local/bin/stockfish && \
    test -x /usr/local/bin/stockfish && \
    rm -rf /tmp/sf19 /tmp/sf19.tar.gz && \
    apt-get purge -y --auto-remove curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY ponder ./ponder
RUN pip install ".[onnx]"

EXPOSE 7860

# Set LICHESS_BOT_TOKEN (and HF_TOKEN if pulling private repos) at runtime.
CMD ["sh", "-c", "ponder-lichess-bot --mode ${PONDER_MODE:-adaptive} --repo ${PONDER_REPO:-Honkware/ponder-51m} --model ${PONDER_MODEL:-ponder_51m_int8.onnx} --sys2 ${PONDER_SYS2:-ponder_51m_sys2_l128_3l.onnx} --stockfish /usr/local/bin/stockfish --threads ${PONDER_THREADS:-2} --health-port ${PORT:-7860}"]
