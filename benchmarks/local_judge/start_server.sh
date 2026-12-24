#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 /path/to/model.gguf [port]" >&2
    echo "       $0 hf:owner/repository:quant [port]" >&2
    exit 2
fi

model_spec=$1
server_port=${2:-8082}
server_bin=${LLAMA_BENCH_SERVER_BIN:-llama-server}
server_threads=${LLAMA_BENCH_THREADS:-4}
server_reasoning=${LLAMA_BENCH_REASONING:-off}
if [[ "$server_reasoning" != "on" && "$server_reasoning" != "off" && "$server_reasoning" != "auto" ]]; then
    echo "LLAMA_BENCH_REASONING must be on, off, or auto" >&2
    exit 2
fi
if [[ -n "${LLAMA_BENCH_CONTEXT:-}" ]]; then
    server_context=$LLAMA_BENCH_CONTEXT
elif [[ "$server_reasoning" == "on" ]]; then
    server_context=8192
else
    server_context=2048
fi

if [[ "$model_spec" == hf:* ]]; then
    model_args=(-hf "${model_spec#hf:}")
    if [[ -n "${LLAMA_BENCH_HF_FILE:-}" ]]; then
        model_args+=(-hff "$LLAMA_BENCH_HF_FILE")
    fi
else
    if [[ ! -f "$model_spec" ]]; then
        echo "Model not found: $model_spec" >&2
        exit 2
    fi
    model_args=(-m "$model_spec")
fi

server_args=(
    "${model_args[@]}"
    --host 127.0.0.1
    --port "$server_port"
    -c "$server_context"
    --cache-ram 0
    -np 1
    -t "$server_threads"
    --reasoning "$server_reasoning"
)

if [[ "${LLAMA_BENCH_NO_MMPROJ:-1}" == "1" ]]; then
    server_args+=(--no-mmproj)
fi
if [[ -n "${LLAMA_BENCH_ALIAS:-}" ]]; then
    server_args+=(--alias "$LLAMA_BENCH_ALIAS")
fi
if [[ -n "${LLAMA_BENCH_TEMP:-}" ]]; then
    server_args+=(--temp "$LLAMA_BENCH_TEMP")
fi
if [[ -n "${LLAMA_BENCH_TOP_P:-}" ]]; then
    server_args+=(--top-p "$LLAMA_BENCH_TOP_P")
fi
if [[ -n "${LLAMA_BENCH_TOP_K:-}" ]]; then
    server_args+=(--top-k "$LLAMA_BENCH_TOP_K")
fi
if [[ -n "${LLAMA_BENCH_MIN_P:-}" ]]; then
    server_args+=(--min-p "$LLAMA_BENCH_MIN_P")
fi
if [[ -n "${LLAMA_BENCH_REPEAT_PENALTY:-}" ]]; then
    server_args+=(--repeat-penalty "$LLAMA_BENCH_REPEAT_PENALTY")
fi
if [[ -n "${LLAMA_BENCH_PRESENCE_PENALTY:-}" ]]; then
    server_args+=(--presence-penalty "$LLAMA_BENCH_PRESENCE_PENALTY")
fi

exec "$server_bin" "${server_args[@]}"
