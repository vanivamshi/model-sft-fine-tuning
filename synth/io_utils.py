import json
import re
from pathlib import Path
from typing import Iterable, Iterator


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str | None:
    """Return the last ```python fenced block, or None."""
    blocks = _CODE_BLOCK.findall(text)
    return blocks[-1].strip() if blocks else None


def make_llm(model: str, tp: int = 1, max_model_len: int = 4096):
    from vllm import LLM

    return LLM(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=tp,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.90,
    )


def chat_generate(llm, prompts: list[str], n: int, temperature: float, max_tokens: int,
                  system: str | None = None, seed: int = 0) -> list[list[str]]:
    """Run chat-formatted generation; returns n completions per prompt."""
    from vllm import SamplingParams

    sp = SamplingParams(n=n, temperature=temperature, top_p=0.95,
                        max_tokens=max_tokens, seed=seed)
    convs = []
    for p in prompts:
        msgs = [{"role": "system", "content": system}] if system else []
        msgs.append({"role": "user", "content": p})
        convs.append(msgs)
    outs = llm.chat(convs, sp, use_tqdm=True)
    return [[o.text for o in out.outputs] for out in outs]
