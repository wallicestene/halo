#!/usr/bin/env bash
# Score one model on the web_extraction eval from a checkout: serve it from Halo's vLLM image, run
# eval_env.py in the Halo image under the GRPO recipe's rollout contract, keep the report, stop the server.
# From the repo root, on a node with Docker and a free GPU:
#
#   export HALO_SCRATCH=/path/on/a/large/disk
#   bash scripts/environments/inference/eval_web_extraction.sh google/gemma-4-26B-A4B-it 1
#   bash scripts/environments/inference/eval_web_extraction.sh Wawesh/attest-gemma-4-26b-a4b-sft 1
#
# Arguments: the model (a Hub id, or a directory under HALO_SCRATCH) and the seed. Every model is served under one
# name, so two runs differ only in the model. Settings read from the environment:
#   PROMPT_STYLE       plain (the headline) or warning
#   SPLIT              eval (held-out registries) or eval_in_registry
#   TEMPERATURE        0 by default; the seed reaches each request and the server either way
#   VLLM_SERVER_URL    a vLLM server already serving the model as attest-eval, launched with the flags below;
#                      no server is started
#   VLLM_CUDA_DEVICES  0 by default; also VLLM_PORT, VLLM_IMAGE, HALO_IMAGE (both pinned to the Halo 1.3.0 images)
# The log, per-row results and trajectories land in $HALO_SCRATCH/attest-eval/<model>/<split>-<style>-seed<seed>/.
set -euo pipefail

model=${1:?usage: bash eval_web_extraction.sh <model> [seed]}
seed=${2:-1}
: "${HALO_SCRATCH:?set HALO_SCRATCH to a directory on a large disk}"
prompt_style=${PROMPT_STYLE:-plain}
split=${SPLIT:-eval}
temperature=${TEMPERATURE:-0}
port=${VLLM_PORT:-8000}
served_name=attest-eval
recipe=examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-web-extraction-lora-ep1.yaml
halo_image=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}
out="$HALO_SCRATCH/attest-eval/${model//\//__}/$split-$prompt_style-seed$seed"
export HF_HOME=${HF_HOME:-$HALO_SCRATCH/hf}
export VLLM_IMAGE=${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}
mkdir -p "$out" "$HF_HOME"

if [ -n "${VLLM_SERVER_URL:-}" ]; then
  base_url=${VLLM_SERVER_URL%/}
  base_url=${base_url%/v1}/v1
else
  base_url="http://localhost:$port/v1"
  trap 'docker compose -f docker-compose.vllm.yml down' EXIT
  VLLM_MODEL="$model" VLLM_CUDA_DEVICES="${VLLM_CUDA_DEVICES:-0}" VLLM_TOOL_CALLING_FLAGS='' \
    VLLM_REASONING_PARSER=gemma4 VLLM_CHAT_TEMPLATE=/jinja-templates/gemma4/gemma4-reasoning-effort.jinja \
    VLLM_EXTRA_ARGS="--max-model-len 16384 --served-model-name $served_name --seed $seed" \
    docker compose -f docker-compose.vllm.yml up -d vllm-server
  echo "Waiting for vLLM to serve $model (a first download of the weights takes longer)"
  for _ in $(seq 1 180); do
    curl -sf "http://localhost:$port/health" >/dev/null && break
    sleep 10
  done
  if ! curl -sf "http://localhost:$port/health" >/dev/null; then
    docker compose -f docker-compose.vllm.yml logs --tail 50 vllm-server
    echo "vLLM did not report healthy within 30 minutes" >&2
    exit 1
  fi
fi

docker run --rm --network host -v "$PWD":/workspace -w /workspace -v "$HALO_SCRATCH:$HALO_SCRATCH" \
  -e PYTHONPATH=/workspace -e HF_HOME="$HF_HOME" -e HF_TOKEN -e HALO_EVAL_EXTRA_BODY="{\"seed\": $seed}" \
  "$halo_image" \
  python scripts/environments/inference/eval_env.py \
  --training_config "$recipe" \
  --dataset Wawesh/attest-web-extraction --config records --split "$split" \
  --context_fields schema attack source --group_by attack_family --num_examples 0 \
  --env_kwargs "{\"prompt_style\": \"$prompt_style\"}" --temperature "$temperature" \
  --base_url "$base_url" --model "$served_name" \
  --output_path "$out/results.json" --trajectory_dir "$out" 2>&1 | tee "$out/eval.log"
