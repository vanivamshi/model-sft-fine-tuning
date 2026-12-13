# Verified synthetic data → SFT for Qwen2.5-1.5B on GSM8K

Generate math and code data with a teacher model (vLLM), keep only samples that pass
**SymPy** (math) or **Pytest** (code) checks, then fine-tune `Qwen/Qwen2.5-1.5B` on the result
and measure GSM8K before and after with the same harness.

```
GSM8K train / MBPP train ──► teacher writes new problems ──► teacher solves (k samples)
                                                               │
              math: CoT answers vs gold (seeds) or vs a sandboxed SymPy program + majority vote
              code: solutions vs independently generated pytest tests (+ vacuous-test check)
                                                               │
                 decontaminate (13-gram vs GSM8K/MBPP/HumanEval test) ► MinHash dedupe ► cap
                                                               │
                                   SFT (TRL, completion-only loss) ► lm-eval gsm8k
```

## Layout
| Path | What it does |
|---|---|
| `synth/gen_math.py` | `variants` → `solve` → `verify` for math (SymPy equivalence, program-of-thought cross-check) |
| `synth/gen_code.py` | `variants` → `solve` → `verify` for code (pytest, ≥5 asserts, stub must fail, ≥2 solutions pass) |
| `synth/math_verify.py` | answer extraction, normalisation, SymPy equivalence, majority vote |
| `synth/sandbox.py` | subprocess runner with timeout / memory / CPU limits |
| `synth/build_sft.py` | decontamination, dedupe, per-problem cap, mixing, ablation sets |
| `train/sft.py` | TRL SFT (full fine-tune, or `--lora`) |
| `scripts/eval.sh` | GSM8K 4-shot via lm-eval + vLLM |
| `scripts/run_all.sh` | the whole pipeline end to end |

## Run
```bash
pip install -r requirements.txt
bash scripts/run_all.sh          # or run the stages one by one, see the script
```
The verify stages run model-written code. The sandbox limits time and memory, but it does not block
the network, so run those stages in a container: `docker run --network none ...`.

Unit tests (CPU only): `pip install sympy pytest tqdm && python -m pytest -q tests`

## Sizing (defaults)
- Math: 7,473 seeds × 7 variants ≈ 59K problems × 4 CoT samples. Expect roughly 45–55K problems to survive verification.
- Code: 474 MBPP seeds × 30 ≈ 14K tasks × 4 solutions. Expect roughly 6–10K to survive.
- `build_sft.py` keeps 1 solution per problem. Use `--max-math` / `--max-code` to set the final size (e.g. ~62K total).
- Compute on one A100-80GB with a 7B teacher: generation takes several hours, and 2-epoch SFT of the 1.5B model takes a few hours.

## Ablations to report
| Run | Data |
|---|---|
| base | — |
| main | verified math + code |
| math-only | `--kinds math` |
| unverified | `--unverified` (first sample, no checks) |
| size sweep | `--max-math` 15K / 30K / full |

Report the mean of 2–3 training seeds, with identical eval settings for every run.
