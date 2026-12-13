from types import SimpleNamespace

from synth import gen_code, gen_math
from synth.sandbox import run_program, run_pytest

SOL = "def add(a, b):\n    return a + b\n"
TESTS = """from solution import add

def test_basic():
    assert add(1, 2) == 3
    assert add(0, 0) == 0

def test_neg():
    assert add(-1, 1) == 0
    assert add(-2, -3) == -5

def test_big():
    assert add(10**6, 1) == 1000001
"""


def test_program_runs_and_prints():
    r = run_program("from sympy import Rational\nprint(Rational(3, 4) * 8)")
    assert r.ok and r.stdout.strip() == "6"


def test_program_timeout_is_killed():
    r = run_program("while True: pass", timeout=1)
    assert r.timed_out and not r.ok


def test_program_memory_limit():
    r = run_program("x = bytearray(4 * 1024**3)")
    assert not r.ok


def test_pytest_pass_and_fail():
    assert run_pytest(SOL, TESTS).ok
    assert not run_pytest("def add(a, b):\n    return a - b\n", TESTS).ok


CODE_ARGS = SimpleNamespace(min_asserts=5, min_tests=3, timeout=15, min_pass=2, max_chars=4000)


def test_code_verify_keeps_passing_and_rejects_vacuous():
    good = f"Use +.\n```python\n{SOL}```"
    bad = "```python\ndef add(a, b):\n    return 0\n```"
    row = {"pid": "t", "seed_id": "s", "source": "variant", "task": "Add two ints.", "func": "add",
           "solutions": [good, good, bad], "tests": f"```python\n{TESTS}```"}
    kept, why = gen_code.verify_row(row, CODE_ARGS)
    assert why == "ok" and len(kept) == 2

    vacuous = "```python\nfrom solution import add\n" + "\n".join(
        f"def test_{i}():\n    assert True\n    assert 1\n" for i in range(3)) + "```"
    _, why = gen_code.verify_row({**row, "tests": vacuous}, CODE_ARGS)
    assert why == "vacuous_tests"


MATH_ARGS = SimpleNamespace(timeout=10, min_agree=2, max_chars=3000, require_integer=True)


def test_math_verify_variant_uses_program_and_majority():
    row = {"pid": "p", "seed_id": "s", "source": "variant", "gold": None,
           "question": "Tom has 3 bags of 4 apples. How many apples?",
           "cots": ["3*4 = 12\n#### 12", "**3 x 4 = 12**\n#### 12.0", "3+4=7\n#### 7"],
           "programs": ["```python\nprint(3*4)\n```"]}
    kept, why = gen_math.verify_row(row, MATH_ARGS)
    assert why == "ok" and len(kept) == 2
    assert kept[0]["solution"].endswith("#### 12") and "**" not in kept[1]["solution"]

    row_bad = {**row, "programs": ["```python\nprint(3+4)\n```"]}
    assert gen_math.verify_row(row_bad, MATH_ARGS)[1] == "cot_program_mismatch"


def test_math_verify_seed_uses_gold():
    row = {"pid": "g", "seed_id": "g", "source": "seed", "gold": "1,200", "programs": [],
           "question": "q", "cots": ["...\n#### 1200", "...\n#### 1100"]}
    kept, why = gen_math.verify_row(row, MATH_ARGS)
    assert why == "ok" and len(kept) == 1 and kept[0]["answer"] == "1200"
