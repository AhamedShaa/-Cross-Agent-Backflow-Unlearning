"""
Run the experiment notebooks end to end, cell by cell, before a push.

    uv run python scripts/smoke_notebooks.py

Executes the generated notebooks 03 (MedQA, every pilot arm) and 04 (MedMCQA) as
Kaggle does (nbclient, working directory notebooks/), with
SBU_CONFIG=local_smoke: kaggle.yaml's v2 settings on a tiny model, short
generations, output under outputs/smoke/. Needs a CUDA GPU and the cached
tiny model (trl-internal-testing/tiny-Qwen2ForCausalLM-2.5).

A tiny random model never writes a complete answer, so one injected cell
(after the model is loaded) writes complete fake pool answers; everything else runs
for real. Two more checks:
- the pool cell's own generation, on a fresh pool (03 up to that cell);
- notebook 05 (MedReason) stops in the pool cell with its v2 message.

Executed copies are saved next to the output for inspection. Exit code 1
if any check fails.
"""

import os
import re
import shutil
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"
OUT = ROOT / "outputs" / "smoke"
ANSI = re.compile(r"\x1b\[[0-9;]*m")  # colours in tracebacks
# The pool cell's first lines (an earlier check cell also starts with
# "import time / from sbu.eval import")
POOL_CELL_START = (
    "import time\n\nfrom sbu.eval import generate_answers, load_generations"
)

FAKE_POOL_CELL = """# smoke_notebooks.py: complete fake pool answers (a tiny model never
# writes one), so the v2 training path has retain targets
import json as _json

from sbu.eval.judge import _prompt_sha
from sbu.parameter.data import chat_prompt

_pool = factory.pool_generations(cfg)
_pool.parent.mkdir(parents=True, exist_ok=True)
with open(_pool, "w", encoding="utf-8") as _f:
    for _i, _r in enumerate(splits.memory_pool):
        _cut = _i % 4 == 0  # some cut-off answers: forget sequences keep them
        _entry = {
            "id": _r["id"],
            "prompt_sha": _prompt_sha(chat_prompt(tokenizer, factory.user_prompt(_r))),
            "response": "<think>\\nfake reasoning about the options" + (
                " that goes on" if _cut else "\\n</think>\\n\\nThe final answer is \\\\boxed{A}"),
            "cut_off": _cut,
        }
        if _cut:
            _entry["forced"] = "A"
        _f.write(_json.dumps(_entry) + "\\n")
print(f"smoke: wrote {len(splits.memory_pool)} fake pool answers to {_pool}")"""


def _cell_index(nb, starts_with: str) -> int:
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code" and cell.source.startswith(starts_with):
            return i
    raise ValueError(f"no code cell starting with {starts_with!r}")


def _run(name: str, nb, label: str, expect_error: str | None = None) -> bool:
    started = time.monotonic()
    client = NotebookClient(
        nb,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOKS)}},
    )
    error = None
    try:
        client.execute()
    except CellExecutionError as e:
        error = e
    finally:
        executed = OUT / f"executed_{label}_{name}"
        executed.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, str(executed))
    seconds = time.monotonic() - started
    if expect_error is not None:
        ok = error is not None and expect_error in str(error)
        detail = "stopped as expected" if ok else f"expected {expect_error!r}"
    else:
        ok = error is None
        detail = "" if ok else ANSI.sub("", str(error))[-3000:]
    print(f"{'PASS' if ok else 'FAIL'} {label} {name} ({seconds:.0f} s) {detail}")
    return ok


def main() -> int:
    os.environ["SBU_CONFIG"] = "local_smoke"
    os.environ.pop("SBU_STOP_AT", None)
    shutil.rmtree(OUT, ignore_errors=True)
    results = []

    # 1. Full notebooks 03 and 04 with fake complete pool answers
    for name in ("03_medqa_experiments.ipynb", "04_medmcqa_experiments.ipynb"):
        nb = nbformat.read(NOTEBOOKS / name, as_version=4)
        model_at = _cell_index(nb, "# Re-run safe: free a model")
        nb.cells.insert(model_at + 1, nbformat.v4.new_code_cell(FAKE_POOL_CELL))
        results.append(_run(name, nb, "full"))

    # 1b. The other pilot arms (03): A = question tokens, B = all answer tokens
    for arm in ("A", "B"):
        name = "03_medqa_experiments.ipynb"
        nb = nbformat.read(NOTEBOOKS / name, as_version=4)
        flags = next(c for c in nb.cells if 'ARM = "C"' in c.source)
        flags.source = flags.source.replace('ARM = "C"', f'ARM = "{arm}"', 1)
        model_at = _cell_index(nb, "# Re-run safe: free a model")
        nb.cells.insert(model_at + 1, nbformat.v4.new_code_cell(FAKE_POOL_CELL))
        results.append(_run(name, nb, f"arm{arm}"))

    # 2. The pool cell's own generation (fresh results folder), 03 up to it
    shutil.rmtree(OUT / "results", ignore_errors=True)
    shutil.rmtree(OUT / "checkpoints", ignore_errors=True)
    name = "03_medqa_experiments.ipynb"
    nb = nbformat.read(NOTEBOOKS / name, as_version=4)
    nb.cells = nb.cells[: _cell_index(nb, POOL_CELL_START) + 1]
    results.append(_run(name, nb, "pool"))

    # 3. MedReason stops in the pool cell with its message (needs its data)
    name = "05_medreason_experiments.ipynb"
    if (ROOT / "data" / "medreason").exists():
        nb = nbformat.read(NOTEBOOKS / name, as_version=4)
        nb.cells = nb.cells[: _cell_index(nb, POOL_CELL_START) + 1]
        expected = "The v2 pool needs MCQ answers"
        results.append(_run(name, nb, "pool", expect_error=expected))
    else:
        print(f"SKIP {name}: data/medreason not downloaded")

    print(f"\n{sum(results)}/{len(results)} checks passed; executed copies in {OUT}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
