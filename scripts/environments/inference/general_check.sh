#!/usr/bin/env bash
# General ability beside the task, greedy, on one OpenAI-compatible server: instruction following (IFEval), math
# (GSM8K, 8-shot chain of thought) and knowledge (MMLU-Pro, the first 50 questions of each of its 14 subjects) through
# lm-evaluation-harness, and tool use (BFCL's non-live categories) through bfcl-eval. Serve each model with its own
# chat template and Gemma 4's parsers, so base and fine-tune are read alike:
#   vllm serve <model> --served-model-name <name> --reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4
# Usage, with uv on PATH:
#   VLLM_SERVER_URL=<url> OPENAI_API_KEY=<key> bash scripts/environments/inference/general_check.sh <name> <out_dir>
set -euo pipefail

model=$1
out=$(mkdir -p "$2" && cd "$2" && pwd)
: "${VLLM_SERVER_URL:?set VLLM_SERVER_URL to the server}"
: "${OPENAI_API_KEY:=EMPTY}"
export OPENAI_API_KEY
base_url=${VLLM_SERVER_URL%/}
base_url=${base_url%/v1}/v1
repo=$(cd "$(dirname "$0")/../../.." && pwd)

# max_gen_toks caps only a task that sets no cap of its own: GSM8K's, whose 256-token default cuts worked answers short.
lm_eval() {
  uv run --no-project --python 3.12 --with 'lm-eval[api,ifeval]==0.4.13' lm_eval \
    --model local-chat-completions \
    --model_args "model=$model,base_url=$base_url/chat/completions,num_concurrent=32,max_retries=5,timeout=300,tokenized_requests=False,max_gen_toks=1280" \
    --apply_chat_template --fewshot_as_multiturn --seed 1 --log_samples --output_path "$out/lm-eval" "$@"
}
lm_eval --tasks ifeval,gsm8k_cot_llama
lm_eval --tasks mmlu_pro --limit 50

bfcl() {
  BFCL_PROJECT_ROOT="$out/bfcl" OPENAI_BASE_URL=$base_url \
    uv run --no-project --python 3.12 --with bfcl-eval==2026.3.23 --with soundfile \
    python "$repo/scripts/environments/inference/bfcl_endpoint.py" "$model" "$@"
}
bfcl generate --test-category non_live --temperature 0 --num-threads 32
bfcl evaluate --test-category non_live
