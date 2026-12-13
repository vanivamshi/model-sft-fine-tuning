#!/usr/bin/env bash
# GSM8K eval with lm-evaluation-harness (vLLM backend). Use the SAME settings for base and fine-tuned.
#   bash scripts/eval.sh Qwen/Qwen2.5-1.5B base
#   bash scripts/eval.sh ckpt/sft-62k/final sft-62k
set -euo pipefail
MODEL=${1:-Qwen/Qwen2.5-1.5B}
NAME=${2:-base}
SHOTS=${SHOTS:-4}
SEED=${SEED:-1234}

lm_eval --model vllm \
  --model_args "pretrained=${MODEL},dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=4096" \
  --tasks gsm8k \
  --num_fewshot "${SHOTS}" \
  --batch_size auto \
  --seed "${SEED}" \
  --output_path "results/${NAME}" \
  --log_samples

# Report the "exact_match,flexible-extract" and "exact_match,strict-match" numbers from results/${NAME}.
