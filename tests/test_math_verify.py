import pytest

from synth.math_verify import (
    canonical, equivalent, extract_answer, is_integer_answer, majority, normalize,
)


@pytest.mark.parametrize("text,expected", [
    ("so she has 5 left.\n#### 5", "5"),
    ("step\n#### 1,234", "1,234"),
    ("The answer is \\boxed{\\frac{1}{2}}.", "\\frac{1}{2}"),
    ("no final answer here", None),
])
def test_extract_answer(text, expected):
    assert extract_answer(text) == expected


@pytest.mark.parametrize("a,b", [
    ("0.5", "1/2"),
    ("\\frac{1}{2}", "0.5"),
    ("1,234", "1234"),
    ("$18", "18"),
    ("18 dollars", "18.0"),
    ("25%", "25"),
    ("2\\sqrt{2}", "sqrt(8)"),
    ("-3", "-3.000"),
])
def test_equivalent(a, b):
    assert equivalent(a, b)


@pytest.mark.parametrize("a,b", [("5", "6"), ("0.5", "0.55"), ("1/3", "0.3"), (None, "1")])
def test_not_equivalent(a, b):
    assert not equivalent(a, b)


def test_normalize_strips_units_and_commas():
    assert normalize("1,000 apples") == "1000"


def test_integer_and_canonical():
    assert is_integer_answer("12.0")
    assert not is_integer_answer("12.5")
    assert canonical("12.0") == "12"
    assert canonical("1,200") == "1200"
    assert canonical("5/2") == "2.5"


def test_majority_clusters_equivalent_forms():
    ans, cnt = majority(["0.5", "1/2", "3", None, "\\frac{1}{2}"])
    assert cnt == 3 and equivalent(ans, "0.5")
