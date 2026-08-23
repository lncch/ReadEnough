#!/usr/bin/env bash
# Serve for sigma-fold runs. Usage: MODEL=Qwen/Qwen3-14B PORT=8000 bash serve_vllm.sh
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-14B}
PORT=${PORT:-8000}
CACHE=${CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}
export HF_HOME=$CACHE TMPDIR=$CACHE/tmp && mkdir -p "$TMPDIR"
test -s qwen3_nothink.jinja || { echo "EMPTY qwen3_nothink.jinja (vLLM would reject every request)"; exit 1; }
exec vllm serve "$MODEL" --port "$PORT" --max-logprobs 25 \
  --chat-template "$(pwd)/qwen3_nothink.jinja" --download-dir "$CACHE"
