#!/usr/bin/env bash
# End-to-end pipeline. Run from the repo root on a GPU machine.
# Run the verify stages inside a container without network: they execute model-written code.
set -euo pipefail
TEACHER=${TEACHER:-Qwen/Qwen2.5-7B-Instruct}
TP=${TP:-1}
WORKERS=${WORKERS:-$(nproc)}

echo "== 0. baseline"
bash scripts/eval.sh Qwen/Qwen2.5-1.5B base

echo "== 1. math: variants -> solve -> verify"
python -m synth.gen_math variants --teacher "$TEACHER" --tp "$TP" --per-seed 7
python -m synth.gen_math solve    --teacher "$TEACHER" --tp "$TP" --n-cot 4 --n-prog 2
python -m synth.gen_math verify   --workers "$WORKERS"

echo "== 2. code: variants -> solve -> verify"
python -m synth.gen_code variants --teacher "$TEACHER" --tp "$TP" --per-seed 30
python -m synth.gen_code solve    --teacher "$TEACHER" --tp "$TP" --n-sol 4
python -m synth.gen_code verify   --workers "$WORKERS"

echo "== 3. build SFT sets (main + ablations)"
python -m synth.build_sft --out data/sft/train.jsonl
python -m synth.build_sft --kinds math --out data/sft/math_only.jsonl
python -m synth.build_sft --unverified --out data/sft/unverified.jsonl

echo "== 4. train"
accelerate launch train/sft.py --data data/sft/train.jsonl --out ckpt/sft-main

echo "== 5. eval"
bash scripts/eval.sh ckpt/sft-main/final sft-main

# Ablations (same recipe, different data):
# accelerate launch train/sft.py --data data/sft/math_only.jsonl  --out ckpt/sft-math && bash scripts/eval.sh ckpt/sft-math/final sft-math
# accelerate launch train/sft.py --data data/sft/unverified.jsonl --out ckpt/sft-unver && bash scripts/eval.sh ckpt/sft-unver/final sft-unver
