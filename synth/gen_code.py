"""Synthetic code data: MBPP seeds -> new tasks -> solutions + independent tests -> Pytest-verified.

    python -m synth.gen_code variants --teacher Qwen/Qwen2.5-7B-Instruct --per-seed 30
    python -m synth.gen_code solve    --teacher Qwen/Qwen2.5-7B-Instruct --n-sol 4
    python -m synth.gen_code verify   --workers 32
"""
import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from synth import prompts
from synth.io_utils import chat_generate, extract_code, make_llm, read_jsonl, write_jsonl
from synth.sandbox import run_pytest

OUT = Path("data/code")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def task_prompt(task: str, func: str) -> str:
    return prompts.CODE_SOLVE.format(task=task, func=func)


# ---------------------------------------------------------------- variants
def cmd_variants(a):
    from datasets import concatenate_datasets, load_dataset

    # MBPP test split (500) is never used as a seed; it is also used for decontamination.
    ds = load_dataset("google-research-datasets/mbpp", "full")
    seeds = concatenate_datasets([ds["train"], ds["validation"], ds["prompt"]])
    if a.limit:
        seeds = seeds.select(range(min(a.limit, len(seeds))))

    llm = make_llm(a.teacher, tp=a.tp)
    outs = chat_generate(llm, [prompts.CODE_VARIANT.format(task=ex["text"]) for ex in seeds],
                         n=a.per_seed, temperature=1.0, max_tokens=400, seed=a.seed)
    rows = []
    for ex, gens in zip(seeds, outs):
        for j, g in enumerate(gens):
            t = re.search(r"Task:\s*(.+?)\s*Function:", g, re.DOTALL)
            fn = re.search(r"Function:\s*`?([A-Za-z_][A-Za-z0-9_]*)", g)
            if not (t and fn) or not _IDENT.match(fn.group(1)):
                continue
            task = t.group(1).strip()
            if 30 <= len(task) <= 1500:
                rows.append({"pid": f"mbpp-{ex['task_id']}-v{j}", "seed_id": f"mbpp-{ex['task_id']}",
                             "source": "variant", "task": task, "func": fn.group(1)})
    print(f"wrote {write_jsonl(OUT / 'tasks.jsonl', rows)} tasks from {len(seeds)} seeds")


# ---------------------------------------------------------------- solve
def cmd_solve(a):
    tasks = list(read_jsonl(OUT / "tasks.jsonl"))
    llm = make_llm(a.teacher, tp=a.tp)
    out_path = OUT / "raw.jsonl"
    done = {r["pid"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    todo = [t for t in tasks if t["pid"] not in done]
    print(f"{len(done)} already solved, {len(todo)} to go")

    with open(out_path, "a") as f:
        for s in range(0, len(todo), a.chunk):
            chunk = todo[s:s + a.chunk]
            sols = chat_generate(llm, [task_prompt(t["task"], t["func"]) for t in chunk],
                                 n=a.n_sol, temperature=a.temperature, max_tokens=1024,
                                 system=prompts.CODE_SOLVE_SYSTEM, seed=a.seed + s)
            # Tests come from a separate call that never sees a solution.
            tests = chat_generate(llm, [prompts.CODE_TESTS.format(task=t["task"], func=t["func"])
                                        for t in chunk],
                                  n=1, temperature=0.3, max_tokens=1024, seed=a.seed + s + 1)
            for t, so, te in zip(chunk, sols, tests):
                f.write(json.dumps({**t, "solutions": so, "tests": te[0]}) + "\n")
            f.flush()


# ---------------------------------------------------------------- verify
def prepare_tests(raw: str, func: str, min_asserts: int, min_tests: int) -> tuple[str | None, str]:
    code = extract_code(raw)
    if not code:
        return None, "no_test_code"
    if f"import {func}" not in code and "import solution" not in code:
        code = f"from solution import {func}\n" + code
    if len(re.findall(r"^\s*assert\b", code, re.MULTILINE)) < min_asserts:
        return None, "too_few_asserts"
    if len(re.findall(r"^def test_", code, re.MULTILINE)) < min_tests:
        return None, "too_few_tests"
    if re.search(r"\b(random|requests|urllib|socket|subprocess)\b", code):
        return None, "unsafe_or_nondeterministic_tests"
    return code, "ok"


def verify_row(r: dict, a) -> tuple[list[dict], str]:
    tests, why = prepare_tests(r["tests"], r["func"], a.min_asserts, a.min_tests)
    if tests is None:
        return [], why

    # Vacuous-test check: a stub returning None must FAIL the tests.
    stub = f"def {r['func']}(*args, **kwargs):\n    return None\n"
    if run_pytest(stub, tests, timeout=a.timeout).ok:
        return [], "vacuous_tests"

    passing = []
    for sol in r["solutions"]:
        code = extract_code(sol)
        if not code or not re.search(rf"^def {re.escape(r['func'])}\s*\(", code, re.MULTILINE):
            continue
        if run_pytest(code, tests, timeout=a.timeout).ok:
            passing.append(sol)

    if len(passing) < a.min_pass:
        return [], "too_few_passing"

    q = task_prompt(r["task"], r["func"])
    kept = [{"pid": r["pid"], "seed_id": r["seed_id"], "source": r["source"], "kind": "code",
             "question": q, "solution": sol.replace("**", "").strip(), "tests": tests}
            for sol in passing if len(sol) <= a.max_chars]
    return kept, ("ok" if kept else "too_long")


def cmd_verify(a):
    rows = list(read_jsonl(OUT / "raw.jsonl"))
    stats, kept = Counter(), []
    with ThreadPoolExecutor(a.workers) as ex:
        for out, why in tqdm(ex.map(lambda r: verify_row(r, a), rows), total=len(rows)):
            stats[why] += 1
            kept.extend(out)
    write_jsonl(OUT / "verified.jsonl", kept)
    print(f"tasks: {len(rows)}  kept solutions: {len(kept)}  tasks with >=1 kept: {stats['ok']}")
    for k, v in stats.most_common():
        print(f"  {k:32s} {v}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("variants")
    v.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    v.add_argument("--per-seed", type=int, default=30)
    v.add_argument("--limit", type=int, default=0)

    s = sub.add_parser("solve")
    s.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    s.add_argument("--n-sol", type=int, default=4)
    s.add_argument("--temperature", type=float, default=0.7)
    s.add_argument("--chunk", type=int, default=4000)

    for sp in (v, s):
        sp.add_argument("--tp", type=int, default=1)
        sp.add_argument("--seed", type=int, default=0)

    f = sub.add_parser("verify")
    f.add_argument("--workers", type=int, default=16)
    f.add_argument("--timeout", type=float, default=15.0)
    f.add_argument("--min-asserts", type=int, default=5)
    f.add_argument("--min-tests", type=int, default=3)
    f.add_argument("--min-pass", type=int, default=2, help="solutions that must pass (agreement)")
    f.add_argument("--max-chars", type=int, default=4000)

    a = p.parse_args()
    {"variants": cmd_variants, "solve": cmd_solve, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    main()
