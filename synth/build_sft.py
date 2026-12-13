"""Decontaminate, deduplicate, cap and mix verified data into an SFT file.

Output rows are {"prompt", "completion"} in the exact format lm-eval's gsm8k task uses
("Question: ...\\nAnswer: ..."), so training and evaluation formats match.

    python -m synth.build_sft --out data/sft/train.jsonl                      # math + code, verified
    python -m synth.build_sft --kinds math --out data/sft/math_only.jsonl     # ablation
    python -m synth.build_sft --unverified --out data/sft/unverified.jsonl    # ablation
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from synth.io_utils import extract_code, read_jsonl, write_jsonl
from synth.math_verify import extract_answer

_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def ngrams(toks: list[str], n: int) -> set[tuple]:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


# ---------------------------------------------------------------- decontamination
def benchmark_ngrams(n: int) -> set[tuple]:
    """n-grams of every eval set we might report on."""
    from datasets import load_dataset

    texts = []
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    texts += [ex["question"] + " " + ex["answer"] for ex in gsm]
    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
    texts += [ex["text"] + " " + ex["code"] for ex in mbpp]
    he = load_dataset("openai/openai_humaneval", split="test")
    texts += [ex["prompt"] + " " + ex["canonical_solution"] for ex in he]
    grams = set()
    for t in texts:
        grams |= ngrams(words(t), n)
    return grams


def is_contaminated(row: dict, bench: set[tuple], n: int) -> bool:
    return bool(ngrams(words(row["question"] + " " + row["solution"]), n) & bench)


# ---------------------------------------------------------------- near-dup removal
def dedupe_problems(rows: list[dict], threshold: float) -> list[dict]:
    """MinHash-LSH over problem text; keeps the first occurrence of each near-duplicate cluster."""
    from datasketch import MinHash, MinHashLSH

    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    keep_pids, seen_pids = set(), set()
    for r in rows:
        if r["pid"] in seen_pids:
            continue
        seen_pids.add(r["pid"])
        mh = MinHash(num_perm=128)
        toks = words(r["question"])
        for g in ngrams(toks, 3) or {tuple(toks)}:
            mh.update(" ".join(g).encode())
        if not lsh.query(mh):
            lsh.insert(r["pid"], mh)
            keep_pids.add(r["pid"])
    return [r for r in rows if r["pid"] in keep_pids]


# ---------------------------------------------------------------- unverified (ablation)
def unverified_rows(kinds: set[str]) -> list[dict]:
    """Same problems, first sample taken as-is with no verification."""
    from synth.gen_math import clean_solution

    rows = []
    if "math" in kinds and Path("data/math/raw.jsonl").exists():
        for r in read_jsonl("data/math/raw.jsonl"):
            ans = extract_answer(r["cots"][0])
            if ans:
                rows.append({"pid": r["pid"], "seed_id": r["seed_id"], "source": r["source"],
                             "kind": "math", "question": r["question"],
                             "solution": clean_solution(r["cots"][0], ans)})
    if "code" in kinds and Path("data/code/raw.jsonl").exists():
        from synth.gen_code import task_prompt
        for r in read_jsonl("data/code/raw.jsonl"):
            if extract_code(r["solutions"][0]):
                rows.append({"pid": r["pid"], "seed_id": r["seed_id"], "source": r["source"],
                             "kind": "code", "question": task_prompt(r["task"], r["func"]),
                             "solution": r["solutions"][0].replace("**", "").strip()})
    return rows


def to_sft(r: dict) -> dict:
    return {"prompt": f"Question: {r['question']}\nAnswer:",
            "completion": f" {r['solution']}\n\n",
            "kind": r["kind"], "pid": r["pid"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/sft/train.jsonl")
    p.add_argument("--kinds", default="math,code")
    p.add_argument("--unverified", action="store_true")
    p.add_argument("--max-per-problem", type=int, default=1)
    p.add_argument("--max-math", type=int, default=0, help="0 = no cap")
    p.add_argument("--max-code", type=int, default=0)
    p.add_argument("--ngram", type=int, default=13)
    p.add_argument("--dedupe-threshold", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)
    kinds = set(a.kinds.split(","))

    if a.unverified:
        rows = unverified_rows(kinds)
    else:
        rows = []
        for k in kinds:
            path = Path(f"data/{k}/verified.jsonl")
            if path.exists():
                rows += list(read_jsonl(path))
    stats = Counter(loaded=len(rows))

    bench = benchmark_ngrams(a.ngram)
    rows = [r for r in rows if not is_contaminated(r, bench, a.ngram)]
    stats["after_decontam"] = len(rows)

    # original seed problems first so dedupe prefers them over their own variants
    rng.shuffle(rows)
    rows.sort(key=lambda r: r["source"] != "seed")
    rows = dedupe_problems(rows, a.dedupe_threshold)
    stats["after_dedupe"] = len(rows)

    per_pid = defaultdict(list)
    for r in rows:
        if len(per_pid[r["pid"]]) < a.max_per_problem:
            per_pid[r["pid"]].append(r)
    rows = [r for group in per_pid.values() for r in group]
    stats["after_cap"] = len(rows)

    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    caps = {"math": a.max_math, "code": a.max_code}
    final = []
    for k, rs in by_kind.items():
        rng.shuffle(rs)
        final += rs[:caps[k]] if caps.get(k) else rs
    rng.shuffle(final)

    write_jsonl(a.out, (to_sft(r) for r in final))
    stats.update({f"final_{k}": v for k, v in Counter(r["kind"] for r in final).items()})
    stats["final_total"] = len(final)
    Path(a.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
