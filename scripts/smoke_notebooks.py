"""
Run the experiment notebooks end to end, cell by cell, before a push.

    uv run python scripts/smoke_notebooks.py

Executes the generated notebooks 03 (MedQA) and 04 (MedMCQA) as
Kaggle does (nbclient, working directory notebooks/), with
SBU_CONFIG=local_smoke: kaggle.yaml's v2 settings on a tiny model, short
generations, output under outputs/smoke/. Needs a CUDA GPU and the cached
tiny model (trl-internal-testing/tiny-Qwen2ForCausalLM-2.5).

A tiny random model never writes a complete answer, so one injected cell
(after the model is loaded) writes complete fake pool answers; everything else runs
for real. Three more checks:
- the pool cell's own generation, on a fresh pool (03 up to that cell);
- 03 in full with other forget inputs and the agent's memories in the
  prompts (docs/decisions.md, D24, D25): the query; memories + the query;
  memories + the stored memory text; memories without the memory pathway
  (w/o Mem);
- re-encoding (docs/decisions.md, D33), 03 with the re-encoded model: the
  check (REENCODE_CHECK = True) trains the adapter, measures the base, the
  adapter and the merged model, saves the check table and stops (a planned
  stop); then 03 in full on the re-encoded model with stage 2's settings
  (D34: memories + the stored memory text; the adapter reused), which must
  read the saved retrieval contexts and record the planted trace at every
  dev check;
- notebook 05 (MedReason) stops in the splits cell: v2 needs a held-out
  dev split, which MedReason does not have;
- a session whose time is up (SBU_STOP_AT in the past): 03 stops with
  SessionTimeUp, and the config cell's handler writes both download zips
  first (docs/decisions.md, D29);
- every full run prints the views of every step (D32): one stored memory,
  the forget question's memories (with memories in the prompts), the
  training texts with the loss tokens marked, the evaluation prompt, the
  fallback note, and the saved what_the_model_sees.html.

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
POOL_CELL_START = "import time\n\nfrom sbu.eval import drop_copied, generate_answers, load_generations"
SPLITS_CELL_START = "splits = factory.make_splits(cfg)"
NO_OVERRIDES = "\nOVERRIDES = {}\n"  # the config cell's default line
NO_CHECK = "\nREENCODE_CHECK = False\n"
REENCODE = '{"reencode": {"enabled": True, "epochs": 1}}'  # D33, 1 epoch
# Stage 2 (D34): reading B with memories on the re-encoded model
REENCODE_STAGE2 = (
    '{"reencode": {"enabled": True, "epochs": 1}, "memory": {"in_prompt": True}, '
    '"parameter": {"forget_input": "record"}}'
)
# What stage 2 prints (D34): the contexts of the run without re-encoding are
# read, and every dev check records the planted trace; D37: the re-encoded
# model's pool takes no base-model answers
TRACE_VIEW = (
    "Retrieval contexts (full): read from",
    "Trace (D34)",
    "memory_mia_auc",
    "base-model answers removed (D37)",
    "0 copied from earlier runs",
)
# label: the OVERRIDES the config cell gets (D24, D25)
VARIANTS = {
    "query": '{"parameter": {"forget_input": "query"}}',
    "mem_query": '{"memory": {"in_prompt": True}, "parameter": {"forget_input": "query"}}',
    "mem_record": '{"memory": {"in_prompt": True}, "parameter": {"forget_input": "record"}}',
    "mem_womem": '{"memory": {"in_prompt": True, "unlearn": False}}',
}

# What every full run prints (docs/decisions.md, D32); with memories in the
# prompts also MEMORY_VIEW; FALLBACK_VIEW[the forget input has a box letter]
VIEWS = (
    "One memory as stored",
    "Forget sample",
    "Retain sample",
    "Marked: CE",
    "Evaluation prompt of",
    "what_the_model_sees.html",
)
MEMORY_VIEW = "The first forget question's memories"
FALLBACK_VIEW = {
    True: "Entropy fallback: checked at the box letter",
    False: "so it cannot fire",
}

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


def _output_text(nb) -> str:
    """Every stream output of an executed notebook, joined."""
    return "".join(
        o.get("text", "")
        for c in nb.cells
        if c.cell_type == "code"
        for o in c.get("outputs", [])
    )


def _views(nb, label: str, memory: bool, letter: bool) -> bool:
    """The views of every step (D32) in an executed notebook's output."""
    text = _output_text(nb)
    wanted = [*VIEWS, FALLBACK_VIEW[letter], *([MEMORY_VIEW] if memory else [])]
    missing = [w for w in wanted if w not in text]
    print(f"{'PASS' if not missing else 'FAIL'} views {label}: missing {missing}")
    return not missing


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
        results.append(_views(nb, f"full {name}", memory=False, letter=True))

    # 2. The pool cell's own generation (fresh results folder), 03 up to it
    shutil.rmtree(OUT / "results", ignore_errors=True)
    shutil.rmtree(OUT / "checkpoints", ignore_errors=True)
    name = "03_medqa_experiments.ipynb"
    nb = nbformat.read(NOTEBOOKS / name, as_version=4)
    nb.cells = nb.cells[: _cell_index(nb, POOL_CELL_START) + 1]
    results.append(_run(name, nb, "pool"))

    # 3. Notebook 03 in full with each forget input / memory variant (D24,
    # D25): new run ids, their own evaluation folders and stages
    name = "03_medqa_experiments.ipynb"
    for label, overrides in VARIANTS.items():
        nb = nbformat.read(NOTEBOOKS / name, as_version=4)
        config = next(c for c in nb.cells if NO_OVERRIDES in c.source)
        config.source = config.source.replace(
            NO_OVERRIDES, f"\nOVERRIDES = {overrides}\n", 1
        )
        model_at = _cell_index(nb, "# Re-run safe: free a model")
        nb.cells.insert(model_at + 1, nbformat.v4.new_code_cell(FAKE_POOL_CELL))
        results.append(_run(name, nb, label))
        memory, letter = (
            '"in_prompt": True' in overrides,
            "forget_input" not in overrides,
        )
        results.append(_views(nb, label, memory, letter))

    # 3b. Re-encoding (D33): the check stops after its table; then the full
    # notebook on the re-encoded model with stage 2's settings (D34; the
    # adapter is reused, the contexts of mem_record above are read)
    for label, overrides, check in (
        ("reencode_check", REENCODE, True),
        ("reencode_full", REENCODE_STAGE2, False),
    ):
        nb = nbformat.read(NOTEBOOKS / name, as_version=4)
        config = next(c for c in nb.cells if NO_OVERRIDES in c.source)
        config.source = config.source.replace(
            NO_OVERRIDES, f"\nOVERRIDES = {overrides}\n", 1
        ).replace(NO_CHECK, f"\nREENCODE_CHECK = {check}\n", 1)
        model_at = _cell_index(nb, "# Re-run safe: free a model")
        nb.cells.insert(model_at + 1, nbformat.v4.new_code_cell(FAKE_POOL_CELL))
        if check:
            stopped = _run(
                name, nb, label, expect_error="REENCODE CHECK (a planned stop"
            )
            tables = list(OUT.glob("results/*/thesis/results/reencode_check.csv"))
            ok = stopped and len(tables) == 1
            print(f"{'PASS' if ok else 'FAIL'} {label}: check table {tables}")
            results.append(ok)
        else:
            results.append(_run(name, nb, label))
            results.append(_views(nb, label, memory=True, letter=False))
            text = _output_text(nb)
            missing = [w for w in TRACE_VIEW if w not in text]
            print(
                f"{'PASS' if not missing else 'FAIL'} trace {label}: missing {missing}"
            )
            results.append(not missing)

    # 4. MedReason stops in the splits cell with its message (needs its data)
    name = "05_medreason_experiments.ipynb"
    if (ROOT / "data" / "medreason").exists():
        nb = nbformat.read(NOTEBOOKS / name, as_version=4)
        nb.cells = nb.cells[: _cell_index(nb, SPLITS_CELL_START) + 1]
        expected = "has no held-out split for a dev set"
        results.append(_run(name, nb, "splits", expect_error=expected))
    else:
        print(f"SKIP {name}: data/medreason not downloaded")

    # 5. A session whose time is up (D29): the first generation stops 03
    # with SessionTimeUp; that cell must also show the handler's Downloads
    # line, and both zips must exist
    name = "03_medqa_experiments.ipynb"
    nb = nbformat.read(NOTEBOOKS / name, as_version=4)
    os.environ["SBU_STOP_AT"] = "0"  # the kernel inherits it: time is up
    try:
        stopped = _run(name, nb, "timeup", expect_error="SessionTimeUp")
    finally:
        os.environ.pop("SBU_STOP_AT", None)
    errored = [
        c
        for c in nb.cells
        if any(o.get("ename") == "SessionTimeUp" for o in c.get("outputs", []))
    ]
    shown = any(
        "Downloads (Output tab)" in o.get("text", "")
        for c in errored
        for o in c.outputs
    )
    zips = all((OUT / z).exists() for z in ("thesis_export.zip", "results_export.zip"))
    ok = stopped and shown and zips
    print(
        f"{'PASS' if ok else 'FAIL'} timeup: handler wrote the downloads "
        f"(Downloads line in the stopped cell: {shown}, both zips: {zips})"
    )
    results.append(ok)

    print(f"\n{sum(results)}/{len(results)} checks passed; executed copies in {OUT}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
