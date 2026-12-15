#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )) || [[ ! "$1" =~ ^https?://[^/[:space:]]+ || -z "$2" || "$2" == -* ]]; then
  echo "Usage: bash run-with-api.sh BASE_URL MODEL_NAME" >&2
  exit 2
fi

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$project_dir/outputs"
if [[ -n "${MSYSTEM:-}" ]]; then
  project_dir="$(cygpath -m "$project_dir")"
  export MSYS2_ARG_CONV_EXCL='*'
fi

env_args=()
if [[ -f "$project_dir/.env" ]]; then
  env_args+=(--mount "type=bind,source=$project_dir/.env,target=/app/.env,readonly")
fi

docker run --rm --init --entrypoint python \
  --user "$(id -u):$(id -g)" \
  --env OPENAI_API_KEY --env OPENROUTER_API_KEY "${env_args[@]}" \
  --mount "type=bind,source=$project_dir/outputs,target=/app/outputs" \
  trajectory-slicing-llm-local src/run_openai.py --base_url "$1" --model_name "$2"
