"""Synthetic math data: seed problems -> variants -> CoT + program samples -> SymPy-verified solutions.

    python -m synth.gen_math variants --teacher Qwen/Qwen2.5-7B-Instruct --per-seed 7
    python -m synth.gen_math solve    --teacher Qwen/Qwen2.5-7B-Instruct --n-cot 4
    python -m synth.gen_math verify   --workers 32
"""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from synth import prompts
from synth.io_utils import chat_generate, extract_code, make_llm, read_jsonl, write_jsonl
from synth.math_verify import (
    canonical, equivalent, extract_answer, is_integer_answer, last_line, majority,
)
from synth.sandbox import run_program

OUT = Path("data/math")


# ---------------------------------------------------------------- variants
def cmd_variants(a):
    from datasets import load_dataset

    seeds = load_dataset("openai/gsm8k", "main", split="train")
    if a.limit:
        seeds = seeds.select(range(a.limit))
    rows = []
    for i, ex in enumerate(seeds):
        rows.append({"pid": f"gsm-{i}", "seed_id": f"gsm-{i}", "source": "seed",
                     "question": ex["question"].strip(),
                     "gold": ex["answer"].split("####")[-1].strip()})

    llm = make_llm(a.teacher, tp=a.tp)
    outs = chat_generate(llm, [prompts.MATH_VARIANT.format(question=r["question"]) for r in rows],
                         n=a.per_seed, temperature=1.0, max_tokens=400, seed=a.seed)
    variants = []
    for r, gens in zip(rows, outs):
        for j, g in enumerate(gens):
            m = re.search(r"Problem:\s*(.+)", g, re.DOTALL)
            q = (m.group(1) if m else "").strip()
            if 40 <= len(q) <= 1200 and "####" not in q and "answer" not in q.lower()[-40:]:
                variants.append({"pid": f"{r['pid']}-v{j}", "seed_id": r["seed_id"],
                                 "source": "variant", "question": q, "gold": None})
    n = write_jsonl(OUT / "problems.jsonl", rows + variants)
    print(f"wrote {n} problems ({len(rows)} seeds, {len(variants)} variants)")


# ---------------------------------------------------------------- solve
def cmd_solve(a):
    probs = list(read_jsonl(OUT / "problems.jsonl"))
    llm = make_llm(a.teacher, tp=a.tp)
    out_path = OUT / "raw.jsonl"
    done = {r["pid"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    todo = [p for p in probs if p["pid"] not in done]
    print(f"{len(done)} already solved, {len(todo)} to go")

    with open(out_path, "a") as f:
        for s in range(0, len(todo), a.chunk):
            chunk = todo[s:s + a.chunk]
            cots = chat_generate(llm, [prompts.MATH_COT.format(question=p["question"]) for p in chunk],
                                 n=a.n_cot, temperature=a.temperature, max_tokens=1024,
                                 system=prompts.MATH_COT_SYSTEM, seed=a.seed + s)
            # programs only needed where there is no gold answer
            need = [i for i, p in enumerate(chunk) if p["gold"] is None]
            progs = chat_generate(llm, [prompts.MATH_PROGRAM.format(question=chunk[i]["question"])
                                        for i in need],
                                  n=a.n_prog, temperature=0.6, max_tokens=768,
                                  seed=a.seed + s + 1) if need else []
            prog_map = dict(zip(need, progs))
            for i, p in enumerate(chunk):
                f.write(json.dumps({**p, "cots": cots[i], "programs": prog_map.get(i, [])}) + "\n")
            f.flush()


# ---------------------------------------------------------------- verify
_LATEX_DELIMS = re.compile(r"\\\(|\\\)|\\\[|\\\]")


def clean_solution(text: str, answer: str) -> str:
    """Plain-text CoT ending with a canonical '#### answer' line (GSM8K format)."""
    body = re.sub(r"####.*$", "", text, flags=re.MULTILINE)
    body = _LATEX_DELIMS.sub("", body).replace("**", "")
    body = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return f"{body}\n#### {canonical(answer)}"


def verify_row(r: dict, a) -> tuple[list[dict], str]:
    answers = [extract_answer(c) for c in r["cots"]]

    if r["gold"] is not None:
        ref = r["gold"]
    else:
        prog_answers = []
        for code in r["programs"]:
            code = extract_code(code)
            if not code:
                continue
            res = run_program(code, timeout=a.timeout)
            if res.ok and last_line(res.stdout):
                prog_answers.append(last_line(res.stdout))
        if not prog_answers:
            return [], "no_program_answer"
        if any(not equivalent(x, prog_answers[0]) for x in prog_answers[1:]):
            return [], "programs_disagree"
        maj, cnt = majority(answers)
        if cnt < a.min_agree:
            return [], "low_cot_agreement"
        if not equivalent(maj, prog_answers[0]):
            return [], "cot_program_mismatch"
        ref = prog_answers[0]
        if a.require_integer and not is_integer_answer(ref):
            return [], "non_integer"

    kept = []
    for c, ans in zip(r["cots"], answers):
        if ans is not None and equivalent(ans, ref) and len(c) <= a.max_chars:
            kept.append({"pid": r["pid"], "seed_id": r["seed_id"], "source": r["source"],
                         "kind": "math", "question": r["question"],
                         "solution": clean_solution(c, ref), "answer": canonical(ref)})
    return kept, ("ok" if kept else "no_correct_cot")


def cmd_verify(a):
    from collections import Counter

    rows = list(read_jsonl(OUT / "raw.jsonl"))
    stats, kept = Counter(), []
    with ThreadPoolExecutor(a.workers) as ex:
        for out, why in tqdm(ex.map(lambda r: verify_row(r, a), rows), total=len(rows)):
            stats[why] += 1
            kept.extend(out)
    write_jsonl(OUT / "verified.jsonl", kept)
    print(f"problems: {len(rows)}  kept solutions: {len(kept)}  "
          f"problems with >=1 kept: {stats['ok']}")
    for k, v in stats.most_common():
        print(f"  {k:24s} {v}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("variants")
    v.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    v.add_argument("--per-seed", type=int, default=7)
    v.add_argument("--limit", type=int, default=0)

    s = sub.add_parser("solve")
    s.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    s.add_argument("--n-cot", type=int, default=4)
    s.add_argument("--n-prog", type=int, default=2)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--chunk", type=int, default=4000)

    for sp in (v, s):
        sp.add_argument("--tp", type=int, default=1, help="tensor parallel GPUs")
        sp.add_argument("--seed", type=int, default=0)

    f = sub.add_parser("verify")
    f.add_argument("--workers", type=int, default=16)
    f.add_argument("--timeout", type=float, default=10.0)
    f.add_argument("--min-agree", type=int, default=2)
    f.add_argument("--max-chars", type=int, default=3000)
    f.add_argument("--require-integer", action=argparse.BooleanOptionalAction, default=True)

    a = p.parse_args()
    {"variants": cmd_variants, "solve": cmd_solve, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    main()
