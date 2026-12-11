#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if (( $# < 1 || $# > 2 )) || [[ "$1" == -* ]] || { (( $# == 2 )) && [[ "$2" != "--dryrun" ]]; }; then
  echo "Usage: bash run-with-gpu.sh MODEL [--dryrun]" >&2
  exit 2
fi
model="$1"
runner_args=("$@")

if [[ "${2:-}" == "--dryrun" ]]; then
  bash "$project_dir/run-docker.sh" "${runner_args[@]}"
  exit
fi
bash "$project_dir/run-docker.sh" "$model" --dryrun >/dev/null

# Ollama's recommended NVIDIA container check. Fail before starting the job if
# Docker cannot pass the GPU through to a container.
docker run --rm --gpus all ubuntu nvidia-smi >/dev/null

ollama_container="trajectory-slicing-ollama-$$"
cleanup() {
  docker rm -f "$ollama_container" >/dev/null 2>&1 || true
}
trap cleanup EXIT

# Keep Git Bash from converting the container's volume path to a Windows path.
MSYS2_ARG_CONV_EXCL="${MSYS2_ARG_CONV_EXCL:+$MSYS2_ARG_CONV_EXCL;}type=volume," \
docker run -d --rm --gpus all \
  --name "$ollama_container" \
  --mount type=volume,source=trajectory-slicing-ollama-models,target=/root/.ollama \
  ollama/ollama >/dev/null

ready=0
for ((attempt = 0; attempt < 60; attempt++)); do
  if docker exec "$ollama_container" ollama list >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 2
done
if ((ready == 0)); then
  docker logs "$ollama_container" >&2
  echo "Ollama did not start within two minutes" >&2
  exit 1
fi

docker exec "$ollama_container" ollama pull "$model"
docker run --rm --init \
  --network "container:$ollama_container" \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$project_dir/outputs,target=/app/outputs" \
  trajectory-slicing-llm-local "${runner_args[@]}"
