"""Prompt templates for the teacher model."""

# ---------------- Math ----------------

MATH_VARIANT = """Here is a grade-school math word problem:

{question}

Write ONE new word problem of similar difficulty (2 to 8 reasoning steps). Change the scenario, \
names and numbers; do not copy sentences. The answer must be a single number (preferably a whole number). \
Do NOT include the solution or the answer.

Respond in exactly this format:
Problem: <the new problem>"""

MATH_COT_SYSTEM = (
    "You are a careful math tutor. Solve the problem step by step with short, clear sentences. "
    "Show each calculation. On the last line write the final numeric answer as:\n#### <number>"
)

MATH_COT = "{question}"

MATH_PROGRAM = """Write a Python program that computes the answer to the following problem. \
You may use sympy (use exact Rationals where helpful). Do not hard-code the final answer; compute it \
from the quantities in the problem. Print ONLY the final numeric answer on the last line.

Problem:
{question}

Return only the code in a single ```python block."""

# ---------------- Code ----------------

CODE_VARIANT = """Here is a Python programming task:

{task}

Write ONE new, self-contained Python programming task of similar difficulty that is about a different \
problem. It must be solvable with a single pure function (no I/O, no randomness, standard library only).

Respond in exactly this format:
Task: <clear description, including input/output behaviour and edge cases>
Function: <function name only, e.g. merge_intervals>"""

CODE_SOLVE_SYSTEM = (
    "You are an expert Python programmer. Write a correct, clean, efficient solution. "
    "Briefly explain the approach in 1-3 sentences, then give the full code in one ```python block."
)

CODE_SOLVE = """{task}

The function must be named `{func}`."""

CODE_TESTS = """Write pytest tests for the following task. The function `{func}` will be imported with \
`from solution import {func}`.

Task:
{task}

Requirements:
- At least 3 test functions, at least 5 assert statements in total.
- Cover normal cases and edge cases. Compute expected values by hand carefully.
- No randomness, no file or network access.

Return only the test code in a single ```python block."""
