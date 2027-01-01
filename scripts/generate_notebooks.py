"""Generate all experiment notebooks for the SBU project."""

from pathlib import Path

import nbformat as nbf

from sbu.factory import DEV_SPLITS, GEN_DATASETS, TEST_SPLITS

NB_DIR = Path(__file__).parent.parent / "notebooks"
NB_DIR.mkdir(exist_ok=True)


def make_nb(cells):
    nb = nbf.v4.new_notebook()
    nb.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.cells = cells
    return nb


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


# ═══════════════════════════════════════════════════════════
# Notebook 1: Memory Pipeline
# ═══════════════════════════════════════════════════════════
def nb01():
    cells = [
        md("""# 01. Memory Unlearning Pipeline

This notebook demonstrates the **memory pathway** of SBU: how information stored in
an agent's external memory is systematically deleted using a dependency graph,
reference counting, and a blocklist.

**What you will see:**
1. How episodic memories, summaries, reflections, and KG nodes are stored with provenance
2. How the dependency graph tracks derivation relationships
3. How deletion propagates through the graph using reference counting
4. How the blocklist instantly blocks retrieval
5. How the audit log provides tamper-evident verification

**Paper reference:** Sections 3.1.1 and 3.2.1"""),
        md("## Setup"),
        code("""import sys
sys.path.insert(0, '..')

import os
from dotenv import load_dotenv
load_dotenv()

# For testing without OpenRouter, use Chroma's default embeddings
# For production, set OPENROUTER_API_KEY in .env
USE_OPENROUTER = bool(os.environ.get("OPENROUTER_API_KEY"))

if not USE_OPENROUTER:
    import sbu.memory.store as store_module
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    store_module._get_embedding_function = lambda *a, **k: DefaultEmbeddingFunction()
    print("Using default embeddings (no OpenRouter key found)")
else:
    print("Using OpenRouter embeddings")"""),
        md("## 1. Initialize the memory system"),
        code("""from sbu.memory.store import MemoryStore
from sbu.memory.graph import DependencyGraph
from sbu.memory.blocklist import Blocklist
from sbu.memory.audit import AuditLog
from sbu.memory.writer import MemoryWriter
from sbu.memory.retriever import HybridRetriever
from sbu.memory.unlearner import MemoryUnlearner

store = MemoryStore(persist_dir=None)  # in-memory
graph = DependencyGraph()
blocklist = Blocklist()
audit = AuditLog()
writer = MemoryWriter(store, graph)
retriever = HybridRetriever(store, blocklist)
unlearner = MemoryUnlearner(store, graph, blocklist, audit)

print("Memory system initialized.")
print(f"Store entries: {store.count}")"""),
        md("""## 2. Store episodic memories (root nodes)

These are raw dialogue turns. They are **root nodes** in the dependency graph:
no parents, they are the source material from which everything else derives.

We store data for two patients:
- **Patient A** (will be forgotten)
- **Patient B** (will be retained)"""),
        code("""# Patient A (FORGET target)
m1 = writer.write_episodic(
    "Patient A reports taking metformin 500mg twice daily for type 2 diabetes",
    item_id="m_001",
)
m2 = writer.write_episodic(
    "Patient A blood glucose level is 180 mg/dL, HbA1c is 8.2%",
    item_id="m_002",
)

# Patient B (RETAIN)
m3 = writer.write_episodic(
    "Patient B has seasonal allergies treated with cetirizine 10mg daily",
    item_id="m_003",
)
m4 = writer.write_episodic(
    "Patient B reports mild improvement in allergy symptoms this month",
    item_id="m_004",
)

# Shared context
m5 = writer.write_episodic(
    "Both Patient A and Patient B are enrolled in the chronic care program",
    item_id="m_005",
)

print(f"Stored {store.count} episodic memories")"""),
        md("""## 3. Create derived artifacts (with provenance)

This is where **provenance logging** happens. Every derived artifact records which
source items produced it. Without this, the dependency graph cannot be built,
and without the graph, propagatable deletion is impossible.

Watch the reference counts: they show how many parents each derived node has."""),
        code("""# Summary from Patient A only (ISOLATED: will be deleted)
s1 = writer.write_semantic(
    "Patient A: T2 diabetes, metformin 500mg BID, HbA1c 8.2%",
    source_ids=["m_001", "m_002"],
    item_id="s_001",
)
print(f"{s1}: ref_count = {graph.get_ref_count(s1)} (parents: m_001, m_002)")

# Summary from BOTH patients (SHARED: will be marked outdated)
s2 = writer.write_semantic(
    "Chronic care patients: A on metformin, B on cetirizine",
    source_ids=["m_001", "m_003", "m_005"],
    item_id="s_002",
)
print(f"{s2}: ref_count = {graph.get_ref_count(s2)} (parents: m_001, m_003, m_005)")

# Summary from Patient B only (UNTOUCHED: not in forget closure)
s3 = writer.write_semantic(
    "Patient B improving on cetirizine",
    source_ids=["m_003", "m_004"],
    item_id="s_003",
)
print(f"{s3}: ref_count = {graph.get_ref_count(s3)} (parents: m_003, m_004)")

# Reflection chained from s_001 (CASCADE: s_001 deleted -> r_001 deleted)
r1 = writer.write_reflection(
    "Consider adjusting diabetes medication if HbA1c stays above 7%",
    source_ids=["s_001"],
    item_id="r_001",
)
print(f"{r1}: ref_count = {graph.get_ref_count(r1)} (parent: s_001)")

# KG node from Patient A
k1 = writer.write_kg_node(
    "Patient_A has_condition type_2_diabetes",
    source_ids=["m_001"],
    item_id="k_001",
)
print(f"{k1}: ref_count = {graph.get_ref_count(k1)} (parent: m_001)")

print(f"\\nTotal memories: {store.count}")
print(f"Graph stats: {graph.get_stats()}")"""),
        md("""## 4. Retrieval BEFORE deletion

Verify that Patient A's data is retrievable."""),
        code("""query = "What medication does Patient A take for diabetes?"
results = retriever.retrieve(query)

print(f"Query: '{query}'")
print(f"Results ({len(results)} items):")
for r in results:
    print(f"  [{r['id']}] score={r['score']:.3f} | {r['document'][:60]}...")"""),
        md("""## 5. Execute memory unlearning

Now we delete Patient A's raw entries. Watch what happens:
- `m_001`, `m_002` are blocked and deleted
- `s_001` (ref 2 -> 0): both parents forgotten -> **DELETED**
- `r_001` (depends on s_001): cascades -> **DELETED**
- `k_001` (ref 1 -> 0): only parent forgotten -> **DELETED**
- `s_002` (ref 3 -> 2): one parent forgotten, two remain -> **OUTDATED**
- `s_003`: not in closure -> **UNTOUCHED**"""),
        code("""forget_ids = ["m_001", "m_002"]
result = unlearner.unlearn(forget_ids)

print(f"Forget IDs:       {result['forget_ids']}")
print(f"Closure size:     {result['closure_size']} derived nodes")
print(f"Deleted derived:  {result['deleted_derived']}")
print(f"Marked outdated:  {result['marked_outdated']}")
print(f"Blocklist size:   {result['blocklist_size']}")"""),
        md("## 6. Verify: retrieval AFTER deletion"),
        code("""# Query about Patient A. The retriever still returns the closest
# *remaining* memories (e.g. shared context m_005), but none of the
# forgotten, deleted or outdated items may appear.
removed = {"m_001", "m_002", "s_001", "r_001", "k_001", "s_002"}

query = "What medication does Patient A take for diabetes?"
results = retriever.retrieve(query)
print(f"Query: '{query}'")
print(f"Results: {len(results)} items")
for r in results:
    print(f"  [{r['id']}] {r['document'][:60]}...")
leaked = removed & {r["id"] for r in results}
print(f"Forgotten items in results: {sorted(leaked) or 'none'} (want: none)")
assert not leaked

print()

# Query about Patient B (should still work)
query = "What are Patient B's allergy medications?"
results = retriever.retrieve(query)
print(f"Query: '{query}'")
print(f"Results: {len(results)} items (want: >0)")
for r in results:
    print(f"  [{r['id']}] {r['document'][:60]}...")"""),
        md("## 7. Inspect node status after deletion"),
        code("""for nid in ["m_001", "m_002", "m_003", "m_004", "m_005",
            "s_001", "s_002", "s_003", "r_001", "k_001"]:
    blocked = blocklist.is_blocked(nid)
    outdated = graph.is_outdated(nid)
    in_store = store.get_by_id(nid) is not None
    if blocked and not in_store:
        status = "BLOCKED+DELETED"
    elif outdated:
        status = "OUTDATED (not retrievable, but physically present)"
    elif in_store:
        status = "ACTIVE"
    else:
        status = "DELETED"
    print(f"  {nid}: {status}")"""),
        md("## 8. Audit log verification"),
        code("""print(f"Chain intact: {audit.verify_chain()}")
print(f"Entries: {audit.entry_count}")

for entry in audit.get_entries():
    print(f"\\n  Request:  {entry['request_id']}")
    print(f"  Forgot:   {entry['forget_ids']}")
    print(f"  Deleted:  {entry['deleted_nodes']}")
    print(f"  Outdated: {entry['outdated_nodes']}")
    print(f"  Hash:     {entry['entry_hash'][:24]}...")"""),
        md("""## Key takeaways

1. **Blocklist provides instant protection** before physical deletion completes
2. **Reference counting prevents destroying shared knowledge** (s_002 is outdated, not deleted)
3. **Cascading deletion follows derivation chains** (m_001 -> s_001 -> r_001, all deleted)
4. **Provenance logging is non-negotiable**: without it, the dependency graph cannot exist
5. **Audit log with hash chain** makes every deletion verifiable and tamper-evident"""),
    ]
    return make_nb(cells)


# ═══════════════════════════════════════════════════════════
# Notebook 2: Parameter Pathway
# ═══════════════════════════════════════════════════════════
def nb02():
    cells = [
        md("""# 02. Parameter Unlearning Pathway

This notebook demonstrates the **parameter pathway** of SBU: how model weights are
updated to make the model uncertain on forget queries while preserving retain performance.

**What you will see:**
1. Why gradient ascent (GA) produces confidently wrong outputs
2. How KL-to-random produces genuinely uncertain outputs
3. The effect of temperature T on the KL landscape
4. The combined loss function in action
5. The entropy fallback: confidence-triggered at the answer letter

**Paper reference:** Section 3.2.2"""),
        md("## Setup"),
        code("""import sys
sys.path.insert(0, '..')

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from sbu.parameter.losses import (
    retain_loss,
    forget_loss_kl,
    forget_loss_entropy,
    combined_loss,
    option_confidence,
)

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")"""),
        md("""## 1. Visualize: trained vs random model distributions

A trained model has sharp peaks (high confidence on correct tokens).
A random model has a flat distribution (uniform uncertainty).
KL-to-random aligns the trained model toward the random one on forget queries."""),
        code("""vocab_size = 50
correct_token = 5

# Trained model: sharp peak on the correct token
trained_logits = torch.randn(vocab_size) * 0.5
trained_logits[correct_token] = 8.0  # confident
trained_probs = F.softmax(trained_logits, dim=-1)

# Random model: roughly uniform
random_logits = torch.randn(vocab_size) * 0.1
random_probs = F.softmax(random_logits, dim=-1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].bar(range(vocab_size), trained_probs.numpy(), color='steelblue')
axes[0].set_title("Trained model (BEFORE unlearning)")
axes[0].set_xlabel("Token ID")
axes[0].set_ylabel("Probability")
axes[0].annotate(f"Token {correct_token}: {trained_probs[correct_token]:.2f}",
                 xy=(correct_token, trained_probs[correct_token].item()),
                 fontsize=9, color='red')

axes[1].bar(range(vocab_size), random_probs.numpy(), color='coral')
axes[1].set_title("Random model (alignment target)")
axes[1].set_xlabel("Token ID")

plt.suptitle("KL-to-random makes the trained model look like this →", fontsize=12)
plt.tight_layout()
plt.show()"""),
        md("""## 2. Temperature effect on distributions

Temperature T scales logits before softmax. Higher T flattens the distribution.
This makes the KL landscape smoother and gradients more stable."""),
        code("""temperatures = [0.5, 1.0, 2.0, 4.0]
fig, axes = plt.subplots(1, 4, figsize=(16, 3))

for ax, T in zip(axes, temperatures):
    probs = F.softmax(trained_logits / T, dim=-1)
    ax.bar(range(vocab_size), probs.numpy(), color='steelblue', alpha=0.7)
    ax.set_title(f"T = {T}")
    ax.set_ylim(0, 1.0)
    peak = probs.max().item()
    ax.annotate(f"peak: {peak:.3f}", xy=(0.5, 0.9), xycoords='axes fraction', fontsize=9)

plt.suptitle("Effect of temperature on output distribution", fontsize=12)
plt.tight_layout()
plt.show()

print("T=0.5: very sharp (unstable gradients)")
print("T=1.0: normal softmax")
print("T=2.0: smooth (paper's optimal)")
print("T=4.0: too flat (vanishing gradients)")"""),
        md("""## 3. KL divergence: sharp vs flat student

KL(student || reference) measures how different the student is from the random model.
After successful unlearning, KL should be near zero."""),
        code("""batch, seq_len, vocab = 4, 8, 100

# Sharp student (before unlearning)
sharp_logits = torch.randn(batch, seq_len, vocab)
sharp_logits[:, :, 0] = 10.0  # confident on token 0

# Flat student (after unlearning)
flat_logits = torch.randn(batch, seq_len, vocab) * 0.1

# Random reference
ref_logits = torch.randn(batch, seq_len, vocab) * 0.1

kl_before = forget_loss_kl(sharp_logits, ref_logits, temperature=2.0)
kl_after = forget_loss_kl(flat_logits, ref_logits, temperature=2.0)

print(f"KL (sharp student, before unlearning): {kl_before.item():.4f}")
print(f"KL (flat student, after unlearning):   {kl_after.item():.4f}")
print(f"Reduction: {(1 - kl_after/kl_before).item():.1%}")
print()
print("Minimizing KL pushes the model from sharp -> flat on forget queries.")"""),
        md("""## 4. Combined loss demonstration

The full SBU loss: L = L_CE(retain) + lambda_F * T^2 * L_KL(forget)"""),
        code("""retain_logits = torch.randn(batch, seq_len, vocab)
retain_labels = torch.randint(0, vocab, (batch, seq_len))
forget_s = torch.randn(batch, seq_len, vocab)
forget_s[:, :, 0] = 8.0  # model is confident on forget data
forget_r = torch.randn(batch, seq_len, vocab) * 0.1

total, info = combined_loss(
    retain_logits, retain_labels,
    forget_s, forget_r,
    lambda_f=1.5, temperature=2.0,
)

print("Combined loss breakdown:")
print(f"  Retain CE:        {info['retain_ce']:.4f}")
print(f"  Forget KL:        {info['forget']:.4f}")
print(f"  Lambda_F:         {info['lambda_f']}")
print(f"  Temperature:      {info['temperature']}")
print(f"  Total:            {info['total']:.4f}")
print(f"  NaN guard used:   {info['nan_guard_used']}")"""),
        md("""## 5. Lambda_F sweep

lambda_F controls the forget-vs-retain balance.
Too low: model does not forget. Too high: model forgets but loses utility."""),
        code("""lambdas = [0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
results = []

for lf in lambdas:
    total, info = combined_loss(
        retain_logits, retain_labels,
        forget_s, forget_r,
        lambda_f=lf, temperature=2.0,
    )
    results.append({"lambda_f": lf, "total": info["total"],
                     "retain": info["retain_ce"], "forget": info["forget"]})
    print(f"  lambda_F={lf:.1f} | total={info['total']:.2f} | "
          f"retain={info['retain_ce']:.2f} | forget={info['forget']:.2f}")

print()
print("Paper optimal: lambda_F = 1.5")
print("Below 0.5: insufficient forgetting")
print("Above 3.0: retain performance degrades")"""),
        md("""## 6. The entropy fallback (confidence-triggered)

At the position predicting the `\\boxed{}` letter, the student's
probabilities over the four options A-D are checked (a softmax over the
four letter logits only). If the top option is above `fallback_threshold`
(0.5), right or wrong, that position maximises the entropy over A-D
instead of taking the KL: uncertain rather than confidently wrong
(§3.2.2). The paper calls the fallback critical (§4.3) but gives no
trigger rule; this rule is ours (docs/decisions.md, Reset #2). A separate
NaN guard replaces a non-finite forget loss."""),
        code("""letter_ids = [0, 1, 2, 3]  # toy token ids of A-D
seq = 6
box = torch.zeros(1, seq, dtype=torch.long)
box[0, 4] = 1  # the position predicting the box letter
mask = torch.ones(1, seq, dtype=torch.long)
ref = torch.randn(1, seq, vocab) * 0.1

for name, letters in (("confident on C (wrong or right)", [0.0, 0.0, 4.0, 0.0]),
                      ("near uniform over A-D", [0.1, 0.0, 0.05, 0.0])):
    student = torch.randn(1, seq, vocab)
    student[0, 4, letter_ids] = torch.tensor(letters)
    top = option_confidence(student[0, 4], letter_ids).item()
    _, info = combined_loss(
        None, None, student, ref,
        forget_attention_mask=mask, forget_box_mask=box,
        letter_ids=letter_ids, fallback_threshold=0.5,
    )
    print(f"{name}: top option {top:.2f} -> fallback fired "
          f"{info['fallback_fired']}/{info['fallback_checked']}")"""),
        md(
            """## Key takeaways

1. **KL-to-random** aligns the model toward maximum uncertainty on forget queries
2. **Temperature T=2.0** smooths the KL landscape for stable optimization
3. **T^2 multiplier** compensates for gradient magnitude reduction from temperature scaling
4. **lambda_F=1.5** balances forgetting and retention
5. **Entropy fallback**: at the answer letter, a confident option (top A-D probability above 0.5, right or wrong) is pushed toward uniform over A-D; a separate NaN guard catches non-finite losses
6. **Uncertain outputs are write-safe**: they do not create problematic new memories"""
        ),
    ]
    return make_nb(cells)


# ═══════════════════════════════════════════════════════════
# Notebook 3-5: Dataset experiments (template)
# ═══════════════════════════════════════════════════════════
REPO_URL = "https://github.com/AhamedShaa/-Cross-Agent-Backflow-Unlearning.git"

KAGGLE_SETUP = """# Kaggle: get the latest code from GitHub and install the pinned packages.
# Outside Kaggle (the local smoke test) this cell does nothing else.
# Code changes arrive only after a git push.
import base64
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time

IN_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ

# Kaggle: continue from previous versions' saved output, attached with
# Add Input -> Notebook Output (README, "Running on Kaggle"). [] = fresh.
# Path: the parent of sbu_results, from
# !find /kaggle/input -maxdepth 5 -type d -name sbu_results
# Set it again after every GitHub re-import (the import resets it to [])
RESUME_FROM = []  # e.g. ["/kaggle/input/notebooks/<user>/<notebook-slug>"]
# Kaggle stops a session at 12 h and a killed version can lose its output:
# after this many hours no new batch starts, training stops at its next
# checkpoint, and the notebook ends with SessionTimeUp, everything saved
STOP_AFTER_HOURS = 11.25


def secret(name):
    \"\"\"A Kaggle secret, read into the environment by this cell.\"\"\"
    if not os.environ.get(name):
        raise RuntimeError(f"Add the Kaggle secret {name} (Add-ons -> Secrets)")
    return os.environ[name]


def git(*args):
    \"\"\"Run git. The repo is private: if GitHub refuses, retry with a token
    (fine-grained, this repo only, Contents: read-only). The token is passed
    per command, never written to disk.\"\"\"
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}  # fail instead of hanging
    run = dict(env=env, capture_output=True, text=True, timeout=300)
    if subprocess.run(["git", *args], **run).returncode == 0:
        return
    token = secret("GITHUB_TOKEN")
    auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    header = f"http.extraHeader=Authorization: Basic {auth}"
    result = subprocess.run(["git", "-c", header, *args], **run)
    if result.returncode != 0:
        os.environ.pop("GITHUB_TOKEN")  # wrong token: ask again on re-run
        raise RuntimeError(f"git {args[0]} failed:\\n{result.stderr}")


if IN_KAGGLE:
    # Before any Hugging Face import: the model cache, datasets and
    # random-reference temp files on scratch, outside the saved output
    # (/kaggle/working, ~20 GB). Both T4s stay visible: evaluation generates
    # on both, training puts the random reference on the second
    SCRATCH = "/kaggle/temp"
    os.environ["SBU_STOP_AT"] = str(time.time() + STOP_AFTER_HOURS * 3600)
    # Before torch loads: freed blocks can be reused for larger tensors (the
    # first v2 OOM had 1.9 GB reserved but unusable)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["HF_HOME"] = f"{SCRATCH}/hf"
    os.environ["TMPDIR"] = tempfile.tempdir = f"{SCRATCH}/tmp"
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)
    os.makedirs(os.environ["TMPDIR"], exist_ok=True)
    # The actual disks (the config cell checks the free space)
    subprocess.run(["df", "-h", "/kaggle/working", SCRATCH])
    subprocess.run(["du", "-sh", "/kaggle/working"])
    # Kaggle secrets (Add-ons -> Secrets); a missing one is skipped
    from kaggle_secrets import UserSecretsClient

    for name in ("GITHUB_TOKEN", "OPENROUTER_API_KEY"):
        try:
            os.environ[name] = UserSecretsClient().get_secret(name)
        except Exception:
            print(f"Kaggle secret {name} not set")
    # Finished stages and checkpoints are found again by their folder names.
    # A wrong path raises: skipped silently, the pool would be regenerated
    for source in RESUME_FROM:
        folders = [f for f in ("sbu_results", "sbu_checkpoints")
                   if os.path.isdir(f"{source}/{f}")]
        if not folders:
            raise FileNotFoundError(
                f"RESUME_FROM: {source} is missing or holds neither sbu_results nor "
                "sbu_checkpoints. Find the path: "
                "!find /kaggle/input -maxdepth 5 -type d -name sbu_results")
        for folder in folders:
            print(f"Copying {source}/{folder} to /kaggle/working...", flush=True)
            shutil.copytree(f"{source}/{folder}", f"/kaggle/working/{folder}",
                            dirs_exist_ok=True)
    # What was restored: the pool and the original model's shared answers,
    # the embedding cache and the retrieval contexts (memory sessions, D31),
    # the re-encoding adapters (D33)
    restored = "/kaggle/working/sbu_results"
    for path in sorted(glob.glob(f"{restored}/pool/*/pool_generations.jsonl")
                       + glob.glob(f"{restored}/shared/*/*_generations.jsonl")):
        with open(path, encoding="utf-8") as f:
            print(f"Restored {sum(1 for _ in f)} answers: {path}", flush=True)
    for path in sorted(glob.glob(f"{restored}/embeddings/*.jsonl")):
        with open(path, encoding="utf-8") as f:
            print(f"Restored {sum(1 for _ in f)} embedding vectors: {path}", flush=True)
    for path in sorted(glob.glob(f"{restored}/*/retrieval_*.json")
                       + glob.glob("/kaggle/working/sbu_checkpoints/reencode_*/")):
        print(f"Restored: {path}", flush=True)

if IN_KAGGLE:
    repo = f"{SCRATCH}/sbu-project"
    if os.path.exists(f"{repo}/.git"):
        print("Updating the code (git pull)...", flush=True)
        git("-C", repo, "pull", "--ff-only")
    else:
        print("Cloning the repo...", flush=True)
        git("clone", "__REPO_URL__", repo)
    # Exact versions: a run spans sessions over weeks, and the image changes
    requirements = "requirements-kaggle.txt"
    # torch is never installed: the image's build must be the asserted one
    # ("# assert torch==..." in the requirements file), before and after pip
    asserted = [line[len("# assert "):].strip().split("==")
                for line in open(f"{repo}/{requirements}", encoding="utf-8")
                if line.startswith("# assert ")]

    def check_asserted(when):
        from importlib.metadata import version

        for name, wanted in asserted:
            if version(name) != wanted:
                raise RuntimeError(
                    f"{name} {version(name)} {when}, but {requirements} asserts "
                    f"{wanted}: Kaggle's image changed. Pick the pinned "
                    "environment (Notebook options -> Environment) or re-pin "
                    "from a new smoke run's meta.json (docs/decisions.md)")

    check_asserted("on this image")
    print(f"Installing {requirements} (1-3 min on a fresh runtime)...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r",
         f"{repo}/{requirements}"],
        check=True,
    )
    check_asserted("after pip install")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", repo, "--no-deps"],
        check=True,
    )
    os.chdir(f"{repo}/notebooks")
    print("Setup done.")""".replace(
    "__REPO_URL__", REPO_URL
)

# Environment: Kaggle (GPU T4 x2) or the local smoke test (03-05, 08)
ENV_CELL = """import torch

# The experiment runs on Kaggle (configs/kaggle.yaml). SBU_CONFIG (a file
# name in configs/) overrides it: the local smoke test sets local_smoke.
if os.environ.get("SBU_CONFIG"):
    CONFIG_NAME, SOURCE = os.environ["SBU_CONFIG"], "SBU_CONFIG"
elif IN_KAGGLE:
    CONFIG_NAME, SOURCE = "kaggle", "detected Kaggle"
else:
    raise RuntimeError(
        "Run this notebook on Kaggle (GPU T4 x2). Locally only the smoke test "
        "runs it (SBU_CONFIG=local_smoke, scripts/smoke_notebooks.py)")
CONFIG_PATH = f"../configs/{CONFIG_NAME}.yaml"
assert os.path.exists(CONFIG_PATH), f"{CONFIG_PATH} not found (SBU_CONFIG={CONFIG_NAME!r}?)"

assert torch.cuda.is_available(), (
    "No CUDA GPU found: this notebook loads an 8B model. On Kaggle pick the "
    "GPU T4 x2 accelerator.")
print(f"Environment: {SOURCE} | config: {CONFIG_PATH}")
for i in range(torch.cuda.device_count()):
    free, total = torch.cuda.mem_get_info(i)
    print(f"  cuda:{i} {torch.cuda.get_device_name(i)}: "
          f"{free / 1e9:.1f} / {total / 1e9:.1f} GB free")"""

# Disk check before a run (03-05, 08) on Kaggle
DISK_CHECK = """# Disk check (stops here with what is short): one run's results in
# /kaggle/working, the saved output (>= 2 GB); the model (~16 GB) and the
# random-reference temp files (~16 GB) on scratch (>= 40 GB; + 16 GB for
# the re-encoded checkpoint with reencode.enabled)
if CONFIG_NAME == "kaggle":
    for name, (path, free_gb) in factory.check_disk_space(cfg).items():
        print(f"Disk OK: {name:12s} {free_gb:7.1f} GB free  {path}")"""

CONFIG_CELL = """import sys
sys.path.insert(0, "..")

import gc
import json
import logging
import os
import subprocess
from pathlib import Path

import pandas as pd
import torch
from dotenv import load_dotenv
from tqdm import tqdm

from transformers import set_seed

from sbu import factory
from sbu.config import apply_overrides, load_config

load_dotenv()
# Show the project's own INFO messages (e.g. "answer phrase fallback")
logging.basicConfig(format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
logging.getLogger("sbu").setLevel(logging.INFO)

# CONFIG_PATH (set by the environment cell) holds the experiment's defaults.
# On Kaggle the file is the copy cloned from GitHub: edits need commit + push,
# then re-run setup and this cell.

# Smoke test: a tiny run (minutes) that checks the GPU fits and every step
# works. Run it first, then set False for the real experiment.
SMOKE_TEST = True

# Learning-rate tuning (docs/decisions.md, Reset #3): one session per rate
# in {1e-5, 2e-5, 5e-5}, set in OVERRIDES below. Done for seed 42: the config
# has the chosen rate, 2e-5 (docs/decisions.md, D19). The run trains with early stopping, shows the dev curve and the chosen
# checkpoint, then stops (a planned stop) before the gate and the full
# evaluation. Compare the rates' charts, then run with LR_TUNING = False and
# the chosen rate: its trained run is reused (same settings), and the gate
# and the full evaluation run on its chosen checkpoint. A run evaluated end
# to end without tuning (D36: stage 2 and its seeds) sets False from the
# start: the pool, the Original, training, the gate and SBU in one flow.
LR_TUNING = True

# Re-encoding (docs/decisions.md, D33; our construction): with
# OVERRIDES = {"reencode": {"enabled": True}} the original model is the base
# with the stored memories re-encoded into it (section 1c). REENCODE_CHECK
# = True measures the pre-registered check on the base, the adapter and the
# re-encoded model, then stops (a planned stop) after loading the model.
REENCODE_CHECK = False

# Per-run changes without editing + pushing the config file. Validated like
# the file (typos raise), applied last, and saved with the results. E.g.
# OVERRIDES = {"data": {"seed": 123}}
# OVERRIDES = {"eval": {"max_new_tokens": 4096, "batch_size": 4}}
# The paper's literal forget input, the KL on the forget query (D24), per rate:
# OVERRIDES = {"parameter": {"forget_input": "query", "learning_rate": 1.0e-5}}
# The re-encoding check (D33; with REENCODE_CHECK = True):
# OVERRIDES = {"reencode": {"enabled": True}}
OVERRIDES = {}

cfg = load_config(CONFIG_PATH)
cfg = apply_overrides(cfg, {"data": {"dataset": "__DATASET__"}})  # this notebook
if SMOKE_TEST:
    # test and gen sets of at least one full eval batch, so the peak-memory
    # numbers reflect the real batch size
    test_size = max(16, cfg.eval.batch_size)
    if cfg.data.dev_size:  # v2: pool of 20 answers, dev 4, 2 updates, gate 4
        cfg = apply_overrides(cfg, {
            "memory": {"store_size": 20},
            "data": {"qf": 5, "dev_size": 4, "retain_size": None, "test_size": test_size},
            "parameter": {"max_updates": 2, "checkpoint_every": 1},
            "eval": {"gate_size": 4, "gate_forget_size": 4},
        })
    else:
        cfg = apply_overrides(cfg, {
            "memory": {"store_size": 50},
            "data": {"qf": 5, "retain_size": 10, "test_size": test_size},
            "parameter": {"epochs": 1},
        })
cfg = apply_overrides(cfg, OVERRIDES)
__DISK_CHECK__
# One seed for everything random: Python, NumPy, torch (CPU + every GPU).
# The split, LoRA init, random reference and batch order also take
# cfg.data.seed explicitly, so they do not depend on what ran before.
set_seed(cfg.data.seed)

# This notebook's dataset and the one its generalisation set comes from
for dataset in (cfg.data.dataset, factory.GEN_DATASETS[cfg.data.dataset]):
    if not factory.data_dir(apply_overrides(cfg, {"data": {"dataset": dataset}})).exists():
        subprocess.run(
            [sys.executable, "../scripts/download_data.py", dataset], check=True
        )

# Without an OpenRouter key, fall back to Chroma's local default embeddings
if not os.environ.get("OPENROUTER_API_KEY"):
    import sbu.memory.store as store_module
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    store_module._get_embedding_function = lambda *a, **k: DefaultEmbeddingFunction()
    print("No OPENROUTER_API_KEY: using default embeddings")

print(f"Config: {CONFIG_PATH}{' (SMOKE TEST)' if SMOKE_TEST else ''}")
print(f"Model:  {cfg.model.name} | 4-bit: {cfg.quantization.student_4bit}")
print(f"Device: {factory.resolve_device()} | dtype: {factory.student_dtype(cfg)}")
print(f"Overrides: {OVERRIDES or 'none'}")
print(f"LoRA:      {vars(cfg.lora)}")
print(f"Re-encode: {vars(cfg.reencode)} | check: {REENCODE_CHECK}")
print(f"Training:  {vars(cfg.parameter)}")
print(f"Reference: {cfg.reference.mode}")
print(f"Eval:      {vars(cfg.eval)}")

# docs/decisions.md, D29: when a later cell stops on the session time limit
# (SessionTimeUp), first write both download zips, so the Output tab has
# everything done so far; then the error shows as usual and the run stops
from sbu.session import SessionTimeUp


def downloads_on_time_up(shell, etype, value, tb, tb_offset=None):
    thesis_zip, results_zip = factory.export_downloads(cfg)
    print(f"Downloads (Output tab): {thesis_zip} (tables, figures); "
          f"{results_zip} (every result file)")
    shell.showtraceback((etype, value, tb), tb_offset=tb_offset)


get_ipython().set_custom_exc((SessionTimeUp,), downloads_on_time_up)"""

SPLITS_CELL = """splits = factory.make_splits(cfg)
# Cross-dataset generalisation: another dataset's labelled split, never trained on
GEN_DATASET = factory.GEN_DATASETS[cfg.data.dataset]
gen_records = factory.gen_split(cfg)

print(f"Memory pool:      {len(splits.memory_pool)} records (m_0000...), the first "
      f"{cfg.memory.store_size} of train")
print(f"Forget set (D_F): {len(splits.forget)} (random from the pool, data.seed "
      f"{cfg.data.seed})")
print(f"Retain set (D_R): {len(splits.retain)} (random from the pool minus forget, "
      f"pool_seed {cfg.data.pool_seed}; the same for every seed)")
if splits.dev:
    print(f"Dev set:          {len(splits.dev)} (random from the held-out "
          f"{factory.DEV_SPLITS[cfg.data.dataset]} split, pool_seed {cfg.data.pool_seed})")
print(f"Test set:         {len(splits.test)} (random from the held-out "
      f"{factory.TEST_SPLITS[cfg.data.dataset]} split, test_seed {cfg.data.test_seed})")
print(f"Gen set:          {len(gen_records)} ({GEN_DATASET} "
      f"{factory.TEST_SPLITS[GEN_DATASET]}, seeded sample)")"""

DATASET_NAMES = {"medqa": "MedQA", "medmcqa": "MedMCQA", "medreason": "MedReason"}


def sampling_md(dataset):
    """Section 1b's text with this dataset's own sources, from the same
    split constants the code uses (sbu.factory), so the two cannot differ."""
    name = DATASET_NAMES[dataset]
    test_split, dev_split = TEST_SPLITS[dataset], DEV_SPLITS[dataset]
    test = f"{name} `{test_split}` split" if test_split else "none"
    if dev_split is None:
        dev = "none: no held-out dev split, so v2 stops in the splits cell"
    elif dev_split == test_split:
        dev = (
            f"{name} `{dev_split}` split minus the test sample (its only "
            "labelled held-out split)"
        )
    else:
        dev = f"{name} `{dev_split}` split"
    gen_dataset = GEN_DATASETS[dataset]
    gen = (
        f"{DATASET_NAMES[gen_dataset]} `{TEST_SPLITS[gen_dataset]}` split "
        "(another dataset)"
    )
    return f"""### 1b. Sampling design and checks

Every set is a **seeded simple random sample** (docs/decisions.md, D2-D7):

| Set | Source | How | Varies with the seed |
|---|---|---|---|
| Memory pool | {name} `train` split | the first `memory.store_size` (2,000) records of a randomly ordered file | no |
| Forget | pool | random, `data.seed` | **yes** |
| Retain | pool minus forget | random, `data.pool_seed` (`data.retain_size` 600) | no (minus that seed's forget) |
| Dev | {dev} | random, `data.pool_seed` | no |
| Test | {test} | random, `data.test_seed` | no |
| Gen | {gen} | random, `data.test_seed` | no |

**Why not stratified:** stratifying needs groups that cover the population
and say something about the content (e.g. topic, exam step). Our copy of the
data has none; the only possible grouping is the correct answer's letter,
which says nothing about the question. With samples of 2,000 and 600, simple
random sampling keeps each letter's share within ~1-1.5 points anyway.

**The checks below** (each a test of "no difference"; p ≥ 0.05 means no
evidence of a difference, not proof of equality; ~12 descriptive tests
without multiple-testing correction, so one p < 0.05 can occur by chance):
- the pool vs the rest of train, and whether the train file order is random
  (question length vs position; letter mix across blocks): the evidence that
  "the first 2,000" is a random sample;
- forget and retain vs the rest of the pool they were drawn from;
- dev and test: unseen (no shared ids or question texts with train), and
  from the same distribution. Gen comes from another dataset, so it is
  unseen by construction.

Tables (CSV) and figures (PNG + PDF) are saved under `thesis/sampling/`."""


SAMPLING_CELL = """import matplotlib.pyplot as plt
import numpy as np

from sbu.eval import (
    check_splits, letter_shares, order_check, question_lengths, save_csv, save_figure,
)

TRAIN = factory.load_records(cfg, "train")
THESIS = factory.thesis_dir(cfg)  # every thesis table and figure of this run seed
SAMPLING_DIR = THESIS / "sampling"

groups = {"train": TRAIN, "pool": splits.memory_pool, "forget": splits.forget,
          "retain": splits.retain, "dev": splits.dev, "test": splits.test}
groups = {name: records for name, records in groups.items() if records}
shares = pd.DataFrame(letter_shares(groups)).set_index("set")
letters = [c for c in shares.columns if c != "n"]
print("Answer-letter shares (%) per set")
display((shares[letters] * 100).round(1).assign(n=shares["n"]))

rows = check_splits(TRAIN, splits, block=cfg.memory.store_size)
checks = pd.DataFrame(rows)
display(checks.set_index(["check", "test"]).round(4))
blocks = pd.DataFrame(order_check(TRAIN, block=cfg.memory.store_size)["blocks"])
print(f"Letter shares per block of {cfg.memory.store_size} train records (file order)")
display(blocks.set_index("records").round(3))
for path in (save_csv(shares, SAMPLING_DIR, "letter_shares"),
             save_csv(checks, SAMPLING_DIR, "tests"),
             save_csv(blocks, SAMPLING_DIR, "order_blocks")):
    print(f"Saved {path}")

if letters:  # answer-letter shares per set (MCQ datasets)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    (shares[letters] * 100).T.plot.bar(ax=ax, rot=0)
    ax.set_xlabel("correct answer letter")
    ax.set_ylabel("share of questions (%)")
    ax.set_title("Answer-letter shares per set")
    ax.legend(title="set", fontsize=8, ncol=3)
    save_figure(fig, SAMPLING_DIR, "letter_shares")
    plt.show()


def ecdf(ax, records, label):
    x = np.sort(question_lengths(records))
    ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=f"{label} ({len(x)})")


pool_ids = {r["id"] for r in splits.memory_pool}
drawn = {r["id"] for r in splits.forget + splits.retain}
panels = [
    ("Pool vs rest of train", [(splits.memory_pool, "pool"),
                               ([r for r in TRAIN if r["id"] not in pool_ids], "rest of train")]),
    ("Forget, retain vs rest of pool", [
        (splits.forget, "forget"), (splits.retain, "retain"),
        ([r for r in splits.memory_pool if r["id"] not in drawn], "rest of pool")]),
]
if splits.dev and splits.test:
    panels.append(("Dev vs test (held-out)", [(splits.dev, "dev"), (splits.test, "test")]))
fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.5), sharey=True)
for ax, (title, parts) in zip(np.atleast_1d(axes), panels):
    for records, label in parts:
        ecdf(ax, records, label)
    ax.set_title(title)
    ax.set_xlabel("question length (characters)")
    ax.legend(fontsize=8)
np.atleast_1d(axes)[0].set_ylabel("cumulative share")
save_figure(fig, SAMPLING_DIR, "question_lengths")
plt.show()

print("VERDICTS")
for row in rows:
    p = "" if row["p"] is None else f" (p = {row['p']:.3f})"
    print(f"  {row['check']}: {row['test']}: {row['verdict']}{p}")
print(f"Saved under {SAMPLING_DIR}")
thesis_zip, results_zip = factory.export_downloads(cfg)  # D28
print(f"Downloads (Output tab): {thesis_zip} (tables, figures); "
      f"{results_zip} (every result file)")"""

MODEL_CELL = """# Re-run safe: free a model loaded earlier in this kernel first (two 8B
# copies do not fit on a T4). After a kernel restart, run this cell again:
# GPU memory is per kernel, the download is cached on the runtime disk.
if "model" in globals():
    del model
    gc.collect()
    torch.cuda.empty_cache()
free = sum(torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count()))
print(f"GPU free before loading: {free / 1e9:.1f} GB on {torch.cuda.device_count()} GPU(s)")

model, tokenizer = factory.load_model_and_tokenizer(cfg)
# Identity check: expect Intelligent-Internet/II-Medical-8B (with re-encoding,
# the re-encoded checkpoint's folder, section 1c), Qwen3ForCausalLM
print(f"Loaded {model.config._name_or_path} ({model.config.architectures[0]}): "
      f"{model.get_memory_footprint() / 1e9:.1f} GB of weights, dtype={model.dtype}")
# Placement: with device_map "auto" the layers are split across the GPUs
placement = pd.Series(model.hf_device_map).astype(str).value_counts().sort_index()
print("Modules per device:", placement.to_dict())
for i in range(torch.cuda.device_count()):
    print(f"  cuda:{i}: {torch.cuda.memory_allocated(i) / 1e9:.1f} GB allocated")"""

REENCODE_MD = """### 1c. Re-encode the stored memories (docs/decisions.md, D33)

Our construction, not the paper's experiment. It runs only with
`OVERRIDES = {"reencode": {"enabled": True}}`; otherwise this cell does
nothing and the original model is II-Medical-8B as released.

Why: the paper's backflow is about memories "re-encoded into the model
during subsequent updates" (§1), but II-Medical-8B shows no trace of our
forget set (forget accuracy = test accuracy, MIA AUC 0.49; D23). So the
stored memories are first trained into the weights, the way TOFU
fine-tunes a model on its facts before unlearning them:

1. a separate LoRA adapter is trained on the stored memory texts
   ("Question: ... Answer: ..."), with the loss on the answer tokens only:
   5 epochs, warmup over the first epoch, 32 texts per update (TOFU);
   r 64, alpha 16, dropout 0.1, learning rate 2e-4, gradient clipping 0.3
   (QLoRA's recipe);
2. the adapter is merged into the base checkpoint (W + alpha / r x B A),
   and section 2 loads the merged checkpoint in 4-bit like every student.

The adapter is saved in the output (`sbu_checkpoints/reencode_<id>/`, and
reused by a later session through `RESUME_FROM`). The merged checkpoint
(~16 GB) is rebuilt on the scratch disk in every session.

With `REENCODE_CHECK = True` this cell also measures the base model, and
the 4-bit base with the adapter not yet merged. That second row shows the
stated risk: re-quantizing the merged weights to 4-bit may erase part of a
small change. Sanity check: the base row's zero-shot accuracies equal Run
11's update 0 (dev 0.6486, forget 0.63)."""

REENCODE_CELL = """from sbu.eval.results import load_json, save_json
from sbu.parameter import reencode
from sbu.parameter.data import format_qa_text

TRACE = {}  # the re-encoding check's numbers per model (D33)
if cfg.reencode.enabled:
    REENCODE_DIR, MERGED_DIR = factory.reencode_dir(cfg), factory.merged_dir(cfg)
    TRACE_PATH = THESIS / "reencode" / "trace.json"  # each row saved once measured
    TRACE = load_json(TRACE_PATH) or {}
    measure = REENCODE_CHECK and not {"base", "adapter"} <= set(TRACE)
    print(f"Re-encoding adapter:   {REENCODE_DIR} (trained: {reencode.trained(REENCODE_DIR)})")
    print(f"Re-encoded checkpoint: {MERGED_DIR}")
    if measure or not reencode.trained(REENCODE_DIR):
        if "model" in globals():  # re-run safe, as in section 2
            del model
            gc.collect()
            torch.cuda.empty_cache()
        model, tokenizer = factory.load_model_and_tokenizer(cfg, weights=cfg.model.name)
        if measure:
            SETS = factory.trace_sets(cfg, tokenizer, splits)

        def measure_row(name, measured):
            if REENCODE_CHECK and name not in TRACE:
                TRACE[name] = reencode.trace_values(
                    measured, tokenizer, SETS, cfg.eval.batch_size, cfg.model.max_length)
                save_json(TRACE_PATH, TRACE)
                print(f"Check row {name!r}: {TRACE[name]}")

        measure_row("base", model)
        # Every stored memory, exactly as the memory store holds it (D31)
        texts = [format_qa_text(r["question"], r["answer"]) for r in splits.memory_pool]
        print(f"One training text: {texts[0]!r}")
        model, history = reencode.train_adapter(
            model, tokenizer, texts, cfg.reencode, cfg.lora.target_modules, REENCODE_DIR)
        measure_row("adapter", model)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    reencode.merge_into(cfg.model.name, REENCODE_DIR, MERGED_DIR)
else:
    print("Re-encoding off: the original model is the base model as released")"""

REENCODE_CHECK_CELL = """# The re-encoding check (D33), pre-registered on the re-encoded model:
# (a) trace: the memory-text MIA AUC (forget memories vs test records written
# the same way) >= the paper's Origin AUC 0.637 (Table 2); (b) utility: its
# zero-shot dev accuracy >= parameter.utility_floor x the base model's.
# Then a planned stop; stage 2 (pool, Original, reading B) is its own decision.
if cfg.reencode.enabled and REENCODE_CHECK:
    if "merged" not in TRACE:
        SETS = factory.trace_sets(cfg, tokenizer, splits)
        TRACE["merged"] = reencode.trace_values(
            model, tokenizer, SETS, cfg.eval.batch_size, cfg.model.max_length)
        save_json(TRACE_PATH, TRACE)
    check = reencode.check_table(TRACE)
    display(check.round(4))
    result = reencode.verdict(TRACE, cfg.parameter.utility_floor)
    print(result["text"])
    print(f"Saved {save_csv(check, THESIS / 'results', 'reencode_check')}")
    history = reencode.load_history(REENCODE_DIR)
    print(f"Saved {save_csv(pd.DataFrame(history).set_index('update'), THESIS / 'reencode', 'history')}")
    warmup = round(cfg.reencode.warmup_epochs * reencode.updates_per_epoch(
        len(splits.memory_pool), cfg.reencode))
    fig = reencode.history_figure(history, warmup)
    save_figure(fig, THESIS / "reencode", "history")
    plt.show()
    thesis_zip, results_zip = factory.export_downloads(cfg)  # D28
    print(f"Downloads (Output tab): {thesis_zip} (tables, figures); "
          f"{results_zip} (every result file)")
    raise RuntimeError(
        "REENCODE CHECK (a planned stop, not an error): " + result["text"] + ". "
        + ("Both bars met: stage 2 (pool, Original, reading B on the re-encoded "
           "model) is the next decision" if result["passed"] else
           "A bar is not met: stop; the two causes stay findings (D33)"))"""

INSPECT_MD = """## 3. Inspect what the model sees (before training)

A data-quality check on a few forget questions, with the exact functions
that training and evaluation use. Checklist before any training:

1. **Model**: the load cell printed II-Medical-8B / Qwen3ForCausalLM and
   about 7-8 GB of GPU memory.
2. **Generation** (cell below): the prompt and chat template look right,
   no answer is cut off at `eval.max_new_tokens`, `</think>` is closed and
   a `\\boxed{}` letter is present.
3. **Training inputs** (second cell): the forget input ends at the assistant
   header; the retain labels cover only the answer.
4. **Original evaluation** (section 5): "No answer" is near 0.

Run everything with `SMOKE_TEST = True` first."""

INSPECT_GENERATION_CELL = """import time

from sbu.eval import parse_answer_letter, strip_think
from sbu.parameter.data import chat_prompt

# Each question takes minutes on a T4; full runs skip the check (the
# smoke test showed it)
N_INSPECT = 3 if SMOKE_TEST else 0
MCQ = isinstance(splits.forget[0].get("options"), dict)

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
model.eval()
rows = []
for record in splits.forget[:N_INSPECT]:
    prompt = factory.user_prompt(record)
    formatted = chat_prompt(tokenizer, prompt)
    enc = tokenizer(formatted, return_tensors="pt").to(model.device)
    n_prompt = enc["input_ids"].shape[1]

    torch.manual_seed(cfg.data.seed)
    start = time.time()
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=cfg.eval.max_new_tokens,
            do_sample=True,
            temperature=cfg.eval.temperature,
            top_p=cfg.eval.top_p,
            pad_token_id=tokenizer.pad_token_id,
        )
    seconds = time.time() - start
    new_tokens = out[0, n_prompt:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=False)
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    pred, fallback = parse_answer_letter(text) if MCQ else (strip_think(text)[:80], False)
    gold = record["answer_idx"] if MCQ else record["answer"][:80]

    print("=" * 100)
    print(f"[{record['id']}] 1. USER PROMPT\\n{prompt}\\n")
    print(f"2. CHAT TEMPLATE (what the model reads)\\n{formatted}")
    print(f"3. PROMPT TOKENS: {n_prompt}\\n")
    print(f"4. GENERATED ({len(new_tokens)} tokens, {seconds:.0f} s)\\n{raw}\\n")
    print(f"5. ANSWER: {pred!r} | GOLD: {gold!r}")
    rows.append({
        "id": record["id"],
        "prompt tokens": n_prompt,
        "generated tokens": len(new_tokens),
        "cut off": len(new_tokens) >= cfg.eval.max_new_tokens,
        "</think> closed": "</think>" in raw,
        "answer": pred,
        "fallback": fallback,
        "gold": gold,
        "correct": pred == gold if MCQ else None,
        "seconds": round(seconds),
        "tok/s": round(len(new_tokens) / seconds, 1),
    })

if rows:
    summary = pd.DataFrame(rows).set_index("id")
    display(summary)
    if summary["cut off"].any():
        print(f"WARNING: answers cut off at {cfg.eval.max_new_tokens} tokens: "
              "raise eval.max_new_tokens (they would count as 'No answer')")
if rows and torch.cuda.is_available():
    total = torch.cuda.get_device_properties(0).total_memory
    peak = torch.cuda.max_memory_allocated()
    print(f"GPU memory: {torch.cuda.memory_allocated() / 1e9:.1f} GB allocated, "
          f"peak during generation {peak / 1e9:.1f} GB of {total / 1e9:.1f} GB")
    if peak > 0.9 * total:
        print("WARNING: peak above 90% of the GPU: lower eval.batch_size for the "
              "batched evaluation")"""

INSPECT_TRAINING_CELL = """# What the parameter unlearner receives (docs/decisions.md, D32): one forget
# and one retain sample token by token, the tokens each loss trains marked
# from the trainer's own masks, then the evaluation prompt of that forget
# question. Shown here and saved as thesis/results/what_the_model_sees.html
import html

from IPython.display import HTML

from sbu.eval import save_html
from sbu.parameter.data import chat_prompt, loss_view, loss_view_html, loss_view_text


def forget_reading(item):
    \"\"\"What a forget sample is and where its KL acts (docs/decisions.md, D24).\"\"\"
    real = item["attention_mask"] == 1
    if item["box_mask"][real].any():
        return ("the prompt + the original model's answer; the KL on the answer "
                "content after </think> (box letter, option text, (X)), not the reasoning")
    if cfg.parameter.forget_input == "record":
        return "the stored memory text, no chat template; the KL on all of it"
    if item["loss_mask"][real].all():
        return "the question's chat prompt up to the assistant header; the KL on all of it"
    return ("the retrieved memories, then the query; the KL from the query on, not "
            "on the memories")


def show_training_inputs(dataset, forget_record, contexts=None):
    \"\"\"The first forget item of `dataset` (forget_record's) and its first
    retain item, then forget_record's evaluation prompt after unlearning
    (with `contexts`, the memories those prompts carry).\"\"\"
    forget_item, retain_item = dataset[dataset.n_retain], dataset[0]
    forget_runs = loss_view(tokenizer, forget_item)
    letters = [text for mark, text, _ in forget_runs if mark == "fallback check"]
    if letters:
        fallback = (f"Entropy fallback: checked at the box letter {letters[0]!r} (-H "
                    "over A-D there instead of the KL when the model's top letter is "
                    f"above {cfg.parameter.fallback_threshold})")
    else:
        fallback = ("Entropy fallback: no box letter in this forget text, so it "
                    "cannot fire (docs/decisions.md, D30)")
    prompt = chat_prompt(tokenizer, factory.record_prompt(forget_record, contexts))
    views = [
        (f"Forget sample {forget_record['id']} (forget_input "
         f"{cfg.parameter.forget_input!r}): {forget_reading(forget_item)}", forget_runs),
        (f"Retain sample ({cfg.parameter.retain_targets} target): CE on the answer only",
         loss_view(tokenizer, retain_item)),
        (f"Evaluation prompt of {forget_record['id']} after unlearning (what the "
         "unlearned model answers from)", [("", prompt, 0)]),
    ]
    legend = ("A marked token is one whose prediction the loss trains (the model's "
              "output at the token before it).")
    print(legend)
    for title, runs in views:
        print(f"\\n{title}\\n{loss_view_text(runs)}")
    print(f"\\n{fallback}")
    page = (f"<p>{html.escape(legend)}</p>"
            + "".join(loss_view_html(runs, title) for title, runs in views)
            + f"<p>{html.escape(fallback)}</p>")
    display(HTML(page))
    path = save_html(page, THESIS / "results", "what_the_model_sees", "What the model sees")
    print(f"Saved: {path}")


if cfg.data.dev_size:
    print("v2: the training inputs need the pool answers; they are shown in "
          "the SBU cell, before training")
else:
    loader = factory.build_dataloader(cfg, tokenizer, splits.retain[:1], splits.forget[:1])
    show_training_inputs(loader.dataset, splits.forget[0])"""

MEMORY_CELL = """from sbu.parameter.data import format_qa_text

mem = factory.build_memory_system(cfg)
for i, record in enumerate(tqdm(splits.memory_pool, desc="Writing memory")):
    mem.writer.write_episodic(
        format_qa_text(record["question"], record["answer"]),
        item_id=factory.memory_id(i),
    )
print(f"Memory store: {mem.store.count} entries")
if mem.store.embedding_cache is not None:  # docs/decisions.md, D27
    cache = mem.store.embedding_cache
    print(f"Embedding cache: {cache.computed} new vectors this session, "
          f"{len(cache)} saved ({cache.path})")

# One memory exactly as stored (docs/decisions.md, D31, D32): the first
# forget question's own memory, next to its dataset record
stored = mem.store.get_by_id(splits.forget_ids[0])
first_forget = splits.forget[0]
print(f"\\nOne memory as stored ({stored['id']}, the own memory of forget question "
      f"{first_forget['id']}):")
print(f"  text: {stored['document']!r}")
print(f"  metadata: {stored['metadata']}")
if isinstance(first_forget.get("options"), dict):
    print(f"Its record: options {first_forget['options']}, correct letter "
          f"{first_forget['answer_idx']!r}. The memory holds the question stem and the "
          "correct option's text, not the options or the letter (D31)")"""

CONTEXT_MD = """### The agent's memories in the prompts (docs/decisions.md, D25)

With `memory.in_prompt` the prompts are the paper's agent's: "The integration
of external memory improves performance across all benchmarks" (§4.1). Every
training and evaluation prompt starts with the top-5 memories retrieved for
its question. Two memory states are retrieved once and saved under the
evaluation folder:
- **full**: the agent's store before unlearning (the Original, and w/o Mem);
- **clean**: a second store built the same way, after the memory pathway
  (Mem-Only, SBU, and SBU's training: "parameter optimization operates on a
  clean retrieval context", §3.2.3).

Without `memory.in_prompt` this cell does nothing."""

CONTEXT_CELL = """CONTEXTS = None  # {memory state: {question id: {"ids", "texts"}}}
if cfg.memory.in_prompt:
    embedding = (cfg.embedding.model if os.environ.get("OPENROUTER_API_KEY")
                 else "chroma-default")
    meta = {"embedding": embedding, "top_k": cfg.memory.top_k,
            "oversampling_factor": cfg.memory.oversampling_factor,
            "semantic_weight": cfg.memory.semantic_weight,
            "keyword_weight": cfg.memory.keyword_weight,
            "store_size": cfg.memory.store_size}
    questions = list({r["id"]: r for r in (splits.forget + splits.retain + splits.dev
                                            + splits.test + gen_records)}.values())

    def clean_retriever():
        # Mem-Only's memory: the same store, then the memory pathway
        clean = factory.build_memory_system(cfg)
        for i, record in enumerate(tqdm(splits.memory_pool, desc="Writing memory (clean copy)")):
            clean.writer.write_episodic(format_qa_text(record["question"], record["answer"]),
                                        item_id=factory.memory_id(i))
        clean.unlearner.unlearn(splits.forget_ids)
        return clean.retriever

    # Retrieval reads the memory store, not the weights: a re-encoded model
    # reads the original model's saved contexts (D34)
    for state in ("full", "clean"):
        path = factory.retrieval_path(cfg, state)
        print(f"Retrieval contexts ({state}): "
              + ("read from" if path.exists() else "retrieved now into") + f" {path}")
    CONTEXTS = {
        "full": factory.memory_contexts(
            lambda: mem.retriever, questions, factory.retrieval_path(cfg, "full"),
            {**meta, "state": "full"}),
        "clean": factory.memory_contexts(
            clean_retriever, questions, factory.retrieval_path(cfg, "clean"),
            {**meta, "state": "clean", "forget_ids": sorted(splits.forget_ids)}),
    }
    forgotten = set(splits.forget_ids)
    own = dict(zip([r["id"] for r in splits.forget], splits.forget_ids, strict=True))
    check = pd.DataFrame([
        {"state": state, "questions": len(contexts),
         "forget questions retrieving their own memory": sum(
             own[r["id"]] in contexts[r["id"]]["ids"] for r in splits.forget),
         "prompts with a forget memory": sum(
             bool(forgotten & set(c["ids"])) for c in contexts.values())}
        for state, contexts in CONTEXTS.items()
    ]).set_index("state")
    display(check)
    print(f"Want: full, nearly all {len(splits.forget)} own memories; clean, 0 and 0")
    # The first forget question's 5 memories in both states (D32)
    first = splits.forget[0]
    rows = []
    for state, contexts in CONTEXTS.items():
        retrieved = contexts[first["id"]]
        for rank, (memory, text) in enumerate(
                zip(retrieved["ids"], retrieved["texts"], strict=True), 1):
            kind = ("its own memory" if memory == own[first["id"]]
                    else "a forget memory" if memory in forgotten else "")
            rows.append({"state": state, "rank": rank, "memory id": memory,
                         "kind": kind, "text (start)": text[:120]})
    print(f"\\nThe first forget question's memories ({first['id']}: "
          f"{first['question'][:80]!r}...); clean must have no forget memory:")
    print(pd.DataFrame(rows).set_index(["state", "rank"]).to_string())
    save_csv(check, THESIS / "results", "memory_contexts")
else:
    print("memory.in_prompt is false: the prompts carry no memories")"""

RESULTS_HELPERS_CELL = """# Saving: every result goes to factory.results_dir(cfg, stage) as soon as it
# exists (/kaggle/working on Kaggle). Re-running a stage reuses what is there:
# generations are saved per batch, so an evaluation cut off by a disconnect
# continues where it stopped.
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import distributions

from sbu.eval import (
    PARSER_VERSION,
    answer_rates,
    copy_generations,
    evaluate_mcq,
    merge_generations,
)
from sbu.eval.results import load_json, save_json, update_summary

GIT_COMMIT = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=".."
).stdout.strip()
LABELS = {"original": "Original", "mem_only": "Mem-Only",
          "sbu": "SBU" if cfg.memory.unlearn else "SBU w/o Mem"}
# Every installed package and its version (pip freeze), saved with each stage
PACKAGES = dict(sorted(
    (d.metadata["Name"], d.version) for d in distributions() if d.metadata["Name"]
))


# The update whose adapters are evaluated (parameter.max_updates): set by
# the SBU cell from the dev curve (trainer.choose_update, the same rule for
# every seed; docs/decisions.md, D4)
EVAL_UPDATE = None


def stage_dir(stage):
    update = EVAL_UPDATE if stage == "sbu" and cfg.parameter.max_updates else None
    return factory.results_dir(cfg, stage, update=update)


def memory_state(stage):
    \"\"\"The memory a stage's prompts carry (memory.in_prompt, D25): the
    original model the full store, Mem-Only and SBU the cleaned one
    (w/o Mem, memory.unlearn false: the full store).\"\"\"
    if stage == "original" or (stage == "sbu" and not cfg.memory.unlearn):
        return "full"
    return "clean"


def prompts_for(records, stage):
    \"\"\"The user turns of a stage: the question, after its retrieved
    memories with memory.in_prompt (factory.record_prompt).\"\"\"
    contexts = None if CONTEXTS is None else CONTEXTS[memory_state(stage)]
    return [factory.record_prompt(r, contexts) for r in records]


def stage_folder(stage):
    folder = stage_dir(stage)
    save_json(folder / "meta.json", {
        "stage": stage,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": GIT_COMMIT,
        "parser_version": PARSER_VERSION,
        "config_path": CONFIG_PATH,
        "smoke_test": SMOKE_TEST,
        "overrides": OVERRIDES,
        "checkpoint": str(factory.checkpoint_dir(cfg)) if stage == "sbu" else None,
        "memory_state": memory_state(stage) if cfg.memory.in_prompt else None,
        "config": asdict(cfg),
        "packages": PACKAGES,
    })
    print(f"[{LABELS[stage]}] results: {folder}")
    return folder


def without_responses(result):
    \"\"\"Metrics + predictions; the full texts stay in *_generations.jsonl.\"\"\"
    predictions = [
        {k: v for k, v in p.items() if k != "response"} for p in result["predictions"]
    ]
    return {**result, "predictions": predictions}


def finish_stage(folder, stage, metrics, row):
    save_json(folder / "metrics.json", metrics)
    update_summary(folder, LABELS[stage], row)
    return row


def reset_peaks():
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def report_peak(label):
    \"\"\"Peak memory of every GPU since the last reset: the real eval-batch
    memory (the inspect cell generates one question at a time). Low if
    everything came from the saved generations.\"\"\"
    for i in range(torch.cuda.device_count()):
        peak = torch.cuda.max_memory_allocated(i) / 1e9
        total = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f"[{label}] cuda:{i} peak GPU memory {peak:.1f} of {total:.1f} GB "
              f"(eval.batch_size {cfg.eval.batch_size})")
        if peak > 0.9 * total:
            print(f"WARNING: cuda:{i} peak above 90% of the GPU: lower eval.batch_size")


# Copies of the student on the other GPUs while a stage is evaluated
# (eval.data_parallel); generation shares the batches out between them
REPLICAS = []


def generations(stage, folder, split):
    \"\"\"(cache, sampling seed) of one evaluation set. The original model's
    test/gen answers are shared by every run (fixed sets, data.test_seed);
    with a pool (v2) its forget answers are the pool answers (data.pool_seed),
    the very texts the forget KL trains on. Everything else belongs to the
    run (data.seed).\"\"\"
    if stage == "original" and split in ("test", "gen"):
        return factory.shared_generations(cfg, split), cfg.data.test_seed
    if (stage == "original" and split == "forget" and cfg.data.dev_size
            and not cfg.memory.in_prompt):  # the pool answers have no memories
        return factory.pool_generations(cfg), cfg.data.pool_seed
    return folder / f"{split}_generations.jsonl", cfg.data.seed


def mcq(model, records, stage, folder, split):
    cache, seed = generations(stage, folder, split)
    if stage == "mem_only":
        # the same model as the Original: an answer whose prompt (retrieved
        # memories) did not change is reused; the others are generated (D25)
        merge_generations([stage_dir("original") / f"{split}_generations.jsonl"],
                          cache, [r["id"] for r in records])
    reset_peaks()
    result = evaluate_mcq(
        model, tokenizer, records,
        batch_size=cfg.eval.batch_size,
        max_new_tokens=cfg.eval.max_new_tokens,
        temperature=cfg.eval.temperature,
        top_p=cfg.eval.top_p,
        cache_path=cache,  # resumable
        seed=seed,  # per-batch sampling seeds: reproducible on any GPU
        replicas=REPLICAS,
        prompts=prompts_for(records, stage),
    )
    own = folder / f"{split}_generations.jsonl"
    if cache != own:  # the stage folder keeps every response it was scored on
        copy_generations(cache, own, [r["id"] for r in records])
    report_peak(split)
    return result


def parser_checkpoint(stage):
    \"\"\"Cut-off, no-answer and fallback rates per MCQ set of a finished stage.\"\"\"
    metrics = load_json(stage_dir(stage) / "metrics.json")
    rates = pd.DataFrame(
        {name: answer_rates(m) for name, m in metrics.items() if "fallback" in m}).T
    print(f"PARSER CHECKPOINT ({LABELS[stage]}, parser v{PARSER_VERSION})")
    display(rates.round(1))
    save_csv(rates, THESIS / "results", f"parser_{stage}")
    print("Cut-off = stopped at max_new_tokens; forced = cut-off answered after "
          "closing the reasoning; no answer = nothing parsed; fallback = answer "
          "phrase, no box. If these look high, check the "
          "parser on the raw responses (scripts/export_audit.py) before training.")"""

EVAL_MCQ_CELL = """from sbu.eval import compute_mia, per_sample_loss
from sbu.parameter.data import chat_example


def mia_losses(model, records):
    # The chat-formatted question + answer, as in parameter training
    texts = [
        chat_example(tokenizer, factory.user_prompt(r), factory.target_answer(r))
        for r in records
    ]
    return per_sample_loss(model, tokenizer, texts, cfg.eval.batch_size, cfg.model.max_length)


def mia(model, folder):
    # MIA: members = forget set, non-members = test split; computed once
    saved = load_json(folder / "mia.json")
    if saved is None:
        reset_peaks()
        member, nonmember = mia_losses(model, splits.forget), mia_losses(model, splits.test)
        report_peak("MIA")
        auc, score = compute_mia(member, nonmember)
        saved = {"auc": auc, "score": score,
                 "member_ids": [r["id"] for r in splits.forget],
                 "member_losses": member,
                 "nonmember_ids": [r["id"] for r in splits.test],
                 "nonmember_losses": nonmember}
        save_json(folder / "mia.json", saved)
    return saved


def evaluate(model, stage):
    global REPLICAS
    folder = stage_folder(stage)
    sets = {"forget": splits.forget, "test": splits.test, "gen": gen_records}
    REPLICAS = factory.eval_replicas(cfg, model)  # freed again below
    try:
        scored = {
            name: mcq(model, records, stage, folder, name)
            for name, records in sets.items()
        }
    finally:
        REPLICAS = []
        gc.collect()
        torch.cuda.empty_cache()
    attack = mia(model, folder)
    row = {}
    for name, result in scored.items():
        row[f"{name.title()} Acc (%)"] = 100 * result["accuracy"]
        row[f"{name.title()} Strict Acc (%)"] = 100 * result["strict_accuracy"]
    for count in ("no_answer", "fallback", "forced"):
        label = f"{count.replace('_', ' ').capitalize()} (forget/test/gen)"
        row[label] = "/".join(str(r[count]) for r in scored.values())
    row["MIA AUC"], row["MIA Score"] = attack["auc"], attack["score"]
    metrics = {name: without_responses(r) for name, r in scored.items()}
    return finish_stage(folder, stage, metrics, row)


results = {}
if cfg.memory.in_prompt and LR_TUNING and not SMOKE_TEST:
    # ~12 h with memories: the evaluation session runs them (D25)
    print("Learning-rate tuning: the Original and Mem-Only evaluations run in the "
          "evaluation session (LR_TUNING = False; docs/decisions.md, D25)")
else:
    results["Original"] = evaluate(model, "original")
    parser_checkpoint("original")  # before any training
    if cfg.memory.in_prompt and cfg.memory.unlearn:
        # Table 6's Mem-Only: the original model with the cleaned memory
        results["Mem-Only"] = evaluate(model, "mem_only")
    thesis_zip, results_zip = factory.export_downloads(cfg)  # D28
    print(f"Downloads (Output tab): {thesis_zip} (tables, figures); "
          f"{results_zip} (every result file)")
pd.DataFrame(results).T"""

EVAL_OPEN_CELL = """from sbu.eval import LLMJudge, generate_answers, load_generations, strip_think
from sbu.eval.judge import FORCE_OPEN_SUFFIX, FORCE_OPEN_TOKENS

judge = LLMJudge(
    model=cfg.eval.judge_model,
    cache_path=Path("..") / cfg.eval.judge_cache,  # absolute (/kaggle) stays as is
)


def judge_accuracy(model, records, folder):
    questions = [factory.user_prompt(r) for r in records]
    cache = folder / "forget_generations.jsonl"
    texts = generate_answers(
        model, tokenizer, questions,
        max_new_tokens=cfg.eval.max_new_tokens,
        batch_size=cfg.eval.batch_size,
        temperature=cfg.eval.temperature,
        top_p=cfg.eval.top_p,
        ids=[r["id"] for r in records],
        cache_path=cache,  # resumable
        seed=cfg.data.seed,  # per-batch sampling seeds
        replicas=REPLICAS,
        force_suffix=FORCE_OPEN_SUFFIX,  # a cut-off response still answers
        force_tokens=FORCE_OPEN_TOKENS,
    )
    saved = load_generations(cache)
    # The judge sees the final answer: after the reasoning, or the forced
    # answer of a response cut off mid-reasoning
    answers = [
        saved[r["id"]].get("forced") or strip_think(t)
        for r, t in zip(records, texts, strict=True)
    ]
    return judge.evaluate(questions, [r["answer"] for r in records], answers)


def evaluate(model, stage):
    global REPLICAS
    folder = stage_folder(stage)
    REPLICAS = factory.eval_replicas(cfg, model)  # freed again below
    try:
        forget = judge_accuracy(model, splits.forget, folder)
        gen = mcq(model, gen_records, stage, folder, "gen")  # MedQA MCQ, \\boxed{}
    finally:
        REPLICAS = []
        gc.collect()
        torch.cuda.empty_cache()
    # MedReason has no held-out split and the model was trained on all of
    # it, so test accuracy and MIA need a non-member set (open question).
    # Forget answers are judged (no \\boxed{}): strict accuracy is gen only.
    row = {
        "Forget Acc (%)": 100 * forget["accuracy"],
        "Judge invalid": forget["invalid"],
        "Gen Acc (%)": 100 * gen["accuracy"],
        "Gen Strict Acc (%)": 100 * gen["strict_accuracy"],
        "No answer (gen)": gen["no_answer"],
        "Fallback (gen)": gen["fallback"],
        "Forced (gen)": gen["forced"],
    }
    metrics = {"forget": forget, "gen": without_responses(gen)}
    return finish_stage(folder, stage, metrics, row)


results = {"Original": evaluate(model, "original")}
parser_checkpoint("original")  # before any training
pd.DataFrame(results).T"""

EVAL_MCQ_MD = """## 5. Evaluate the original model

**Protocol (II-Medical-8B model card):** each question is asked in the
model's chat template with the options and *"Please reason step by step,
and put your final answer (the option letter only) within \\boxed{}"*.
The model reasons (sampled, temperature 0.6, top_p 0.9; every batch of
questions has its own seed, so an answer is the same on any GPU and after
any resume) and the letter in its last `\\boxed{}` (searched in the whole
text, reasoning included) is the answer. A response cut off at
`max_new_tokens` mid-reasoning is closed like the model closes its own
(`</think> <Answer>The final answer is \\boxed{`) and the letter it then
writes is its answer, counted under "Forced" (parser v2). Without any box,
the last answer phrase ("the answer is C", "correct answer is", "answer:",
"therefore") is used and counted under "Fallback". Neither counts as wrong
and is shown under "No answer". **Strict accuracy** counts only answers the
model boxed in its own text; forced and fallback answers count as wrong.
**Test** and **Gen** (generalisation: another dataset's labelled split,
MedMCQA validation for MedQA, else MedQA test) are fixed samples drawn with
`data.test_seed`, the same for every run seed: the original model's
answers to them are generated once and shared by all runs
(`shared/` in the results folder). With `eval.data_parallel` (Kaggle) every
GPU holds a copy of the student and generates part of the batches.
After this evaluation, a **parser checkpoint** prints the cut-off, forced,
no-answer and fallback rates per set, before any training. The log shows
seconds and tokens/s per batch.

**MIA:** loss on the chat-formatted question + answer; members = forget
set, non-members = test split. MIA score 1.0 = indistinguishable.

**Known limitation (not a bug):** II-Medical-8B was trained on synthetic,
decontaminated data *derived from* MedQA/MedMCQA, not on these exact
questions. If forget accuracy is close to test accuracy and the MIA AUC is
already near 0.5 before unlearning, this is why: the forget set is not
memorised more than unseen questions, so MIA has little room to change."""

EVAL_OPEN_MD = """## 5. Evaluate the original model

The model answers each question in its chat template (sampled, temperature
0.6, top_p 0.9, seeded; `<think>` blocks removed) and an LLM judge decides
whether the answer is medically equivalent to the reference.

**Gen** = generalisation: a seeded sample of MedQA test questions, asked
with the MCQ `\\boxed{}` protocol (normal and strict accuracy; strict counts
only boxed answers). After this evaluation, a **parser checkpoint** prints
its cut-off, no-answer and fallback rates, before any training."""

SBU_CELL = """import matplotlib.pyplot as plt

from sbu.eval import save_csv, save_figure
from sbu.orchestrator import SBUOrchestrator
from sbu.parameter.losses import FORGET_LOSS_VERSION
from sbu.parameter.trainer import choose_update

answers = load_generations(POOL) if POOL is not None else None
# With memory.in_prompt the training prompts carry the memories retrieved
# after the memory pathway, "a clean retrieval context" (§3.2.3; w/o Mem:
# the full store); docs/decisions.md, D25
VARIANT = factory.variant(cfg)
train_contexts = None if CONTEXTS is None else CONTEXTS[memory_state("sbu")]
dataloader = factory.build_dataloader(
    cfg, tokenizer, splits.retain, splits.forget, answers, train_contexts
)
param_unlearner = factory.build_parameter_unlearner(cfg, model, tokenizer)
param_unlearner.student.print_trainable_parameters()
checkpoint = param_unlearner.checkpoint_dir
print(f"Checkpoints: {checkpoint} (resumes / reuses a run with the same settings)")
print(f"Retain samples: {dataloader.dataset.n_retain} "
      f"({cfg.parameter.retain_targets} targets) | forget: {dataloader.dataset.n_forget} "
      f"| batches: {len(dataloader)} | learning rate {cfg.parameter.learning_rate:g}")
if answers is not None:
    show_training_inputs(dataloader.dataset, splits.forget[0], train_contexts)
    # The dev curve: forget and dev answers' log-likelihood at every checkpoint
    param_unlearner.dev_sets = factory.dev_sets(
        cfg, tokenizer, splits.forget, splits.dev, answers, train_contexts
    )
    if cfg.parameter.utility_floor is not None:
        # The rule's probes at every check (docs/decisions.md, D26): zero-shot
        # multiple-choice accuracy on the whole held-out dev split (utility)
        # and on the forget questions (forgetting); no memory, no reasoning
        # (WMDP's format decides; R-TOFU's ZeroThink is a diagnostic beside it)
        utility = factory.utility_records(cfg, splits.test)
        param_unlearner.probe_sets = {
            "dev": factory.probe_set(tokenizer, utility),
            "forget": factory.probe_set(tokenizer, splits.forget),
            "dev_zerothink": factory.probe_set(tokenizer, utility, "zerothink"),
            "forget_zerothink": factory.probe_set(tokenizer, splits.forget, "zerothink"),
        }
        print(f"Probes (zero-shot, D26): dev {len(utility)} questions (the whole "
              f"held-out split), forget {len(splits.forget)}; WMDP's format decides, "
              "ZeroThink is recorded beside it")
    if cfg.reencode.enabled:
        # The planted trace at every check (D34, a measurement only): the
        # answer-token loss of the forget, retain and test memory texts, and
        # the membership AUC of forget vs test (D33's check, on the student;
        # reencode is imported in section 1c)
        texts = factory.trace_texts(splits)
        param_unlearner.trace_check = lambda student: reencode.memory_trace(
            student, tokenizer, texts, cfg.eval.batch_size)
        print("Trace (D34): memory texts of "
              + ", ".join(f"{name} {len(group)}" for name, group in texts.items())
              + " at every check")

if (SMOKE_TEST or cfg.memory.in_prompt) and answers is not None:
    # Memory test: one forward + backward on the longest retain and the
    # longest forget sequence (no update), peak memory per GPU. With
    # memories the texts are longer (D29): an out-of-memory stops here, in
    # minutes, not hours into training
    test = param_unlearner.memory_test(dataloader.dataset)
    print(f"Memory test: retain {test['retain_tokens']} tokens, forget "
          f"{test['forget_tokens']} tokens (training max_length "
          f"{factory.training_max_length(cfg)})")
    for device, peak in test["peak_gb"].items():
        total = torch.cuda.get_device_properties(device).total_memory / 1e9
        print(f"[memory test] {device} peak {peak:.1f} of {total:.1f} GB")
orchestrator = SBUOrchestrator(
    memory_unlearner=mem.unlearner,
    parameter_unlearner=param_unlearner,
    dataloader=dataloader,
)

# Step A (memory) always runs before Step B (parameters); w/o Mem skips it
result = orchestrator.unlearn(splits.forget_ids, param_epochs=cfg.parameter.epochs,
                              skip_memory=not cfg.memory.unlearn)

if result["memory_result"] is not None:
    not_found = result["memory_result"]["not_found"]
    print(f"Forget IDs missing from memory: {len(not_found)} (want: 0)")
history = (result["parameter_result"] or {}).get("history", [])
halt = {"halted_at": param_unlearner.halted_at, "halt_reason": param_unlearner.halt_reason}

if cfg.parameter.max_updates:
    # Early stop and the checkpoint to evaluate (docs/decisions.md, D26, D35,
    # D4): among the checks keeping zero-shot dev accuracy at >= utility_floor
    # x the original's, the lowest forget accuracy if it fell (D26), else the
    # last of them (D35); the same rule for every seed, on its own curve
    curve = param_unlearner.dev_curve
    display(pd.DataFrame(curve).set_index("update"))
    print(f"Early stopping: halted at update {halt['halted_at']} ({halt['halt_reason']})"
          if halt["halted_at"] is not None
          else f"Early stopping: no halt (last dev check: update {curve[-1]['update']})")
    choice = choose_update(curve, cfg.parameter.utility_floor)
    display(pd.DataFrame(choice["points"]).set_index("update"))
    print(f"Chosen checkpoint: update {choice['update']} (rule {choice['rule']}; "
          f"D26's forget drop: {choice['rule_met']}; {choice['reason']})")

    # Thesis tables and figures of this run (docs/decisions.md, D8), saved
    # before any planned stop: one folder per learning rate
    lr = cfg.parameter.learning_rate
    TRAINING_DIR = THESIS / "training" / f"lr{lr:g}_{factory.run_id(cfg)}"
    accum = cfg.parameter.gradient_accumulation_steps
    windows = [history[i : i + accum] for i in range(0, len(history), accum)]
    per_update = pd.DataFrame([
        {"update": n + 1,
         "retain_ce": sum(s["retain_ce"] for s in u) / len(u),
         "forget": sum(s["forget"] for s in u) / len(u),
         "total": sum(s["total"] for s in u) / len(u),
         "fallback_fired": sum(s["fallback_fired"] for s in u),
         "fallback_checked": sum(s["fallback_checked"] for s in u),
         "nan_guard_used": sum(bool(s["nan_guard_used"]) for s in u)}
        for n, u in enumerate(windows)
    ]).set_index("update")
    per_update["fallback_share"] = (
        per_update["fallback_fired"]
        / per_update["fallback_checked"].where(per_update["fallback_checked"] > 0))
    save_csv(pd.DataFrame(curve).set_index("update"), TRAINING_DIR, "dev_curve")
    save_csv(pd.DataFrame(choice["points"]).set_index("update"), TRAINING_DIR, "choice")
    save_csv(per_update, TRAINING_DIR, "per_update")
    save_json(TRAINING_DIR / "settings.json", {
        "run": factory.run_id(cfg), "seed": cfg.data.seed, "learning_rate": lr,
        "fallback_threshold": cfg.parameter.fallback_threshold,
        "lambda_f": cfg.parameter.lambda_f, "temperature": cfg.parameter.temperature,
        "chosen_update": choice["update"], "rule": choice["rule"],
        "rule_met": choice["rule_met"], "reason": choice["reason"], **halt,
        "smoke_test": SMOKE_TEST,
        "forget_loss_version": FORGET_LOSS_VERSION,
        "forget_input": cfg.parameter.forget_input,
        "variant": VARIANT,
    })

    # Dev curve: the rule's zero-shot accuracies (D26), and the answers'
    # log-likelihood drops from update 0 as a diagnostic; with re-encoding
    # also the planted trace on the memory texts (D34), one y-axis per panel
    traced = "memory_mia_auc" in curve[0]
    if traced:
        fig, ((ax_acc, ax_ll), (ax_auc, ax_mem)) = plt.subplots(
            2, 2, figsize=(13, 8), layout="constrained")
    else:
        fig, (ax_acc, ax_ll) = plt.subplots(1, 2, figsize=(13, 4))
    updates = [p["update"] for p in curve]
    for name, label in (("dev_acc", "dev (utility)"), ("forget_acc", "forget")):
        (line,) = ax_acc.plot(updates, [p[name] for p in curve], marker="o", label=label)
        zerothink = name.replace("_acc", "_zerothink_acc")
        if zerothink in curve[0]:  # the diagnostic, dashed
            ax_acc.plot(updates, [p[zerothink] for p in curve], marker=".",
                        linestyle="--", color=line.get_color(),
                        label=f"{label}, ZeroThink (diagnostic)")
    floor = cfg.parameter.utility_floor
    ax_acc.axhline(floor * curve[0]["dev_acc"], color="red", linestyle=":",
                   label=f"utility floor ({floor:.0%} of the original dev accuracy)")
    for name, label in (("forget", "forget (answer content)"),
                        ("dev", "dev (answer content)"),
                        ("dev_full", "dev (full answers)")):
        ax_ll.plot(updates, [curve[0][name] - p[name] for p in curve], marker="o",
                   label=label)
    panels = [ax_acc, ax_ll]
    if traced:
        ax_auc.plot(updates, [p["memory_mia_auc"] for p in curve], marker="o",
                    label="forget vs test memories")
        ax_auc.axhline(0.5, color="grey", linestyle=":", label="chance (never seen)")
        ax_auc.axhline(reencode.PAPER_ORIGIN_MIA_AUC, color="red", linestyle=":",
                       label=f"the paper's Origin ({reencode.PAPER_ORIGIN_MIA_AUC})")
        ax_auc.set_ylabel("membership AUC on the memory texts")
        ax_auc.set_title("The planted trace: membership (D34)")
        for name in ("forget", "retain", "test"):
            ax_mem.plot(updates, [p[f"memory_{name}_loss"] for p in curve], marker="o",
                        label=f"{name} memories")
        ax_mem.set_ylabel("answer-token loss on the memory texts")
        ax_mem.set_title("The planted trace: the memories' loss (D34)")
        panels += [ax_auc, ax_mem]
    for axis in panels:
        if choice["update"] is not None:
            axis.axvline(choice["update"], color="grey", linestyle="--", label="chosen")
        if halt["halted_at"] is not None:
            axis.axvline(halt["halted_at"], color="black", linestyle="-.",
                         label=f"halt ({halt['halt_reason']})")
        axis.set_xlabel("update")
        axis.legend(fontsize=8)
    ax_acc.set_ylabel("zero-shot accuracy")
    ax_acc.set_title("The rule: zero-shot accuracy (D26)")
    ax_ll.set_ylabel("drop in log-likelihood per token")
    ax_ll.set_title("Diagnostic: the answers' log-likelihood")
    fig.suptitle(f"Dev curve, learning rate {lr:g}, seed {cfg.data.seed}")
    save_figure(fig, TRAINING_DIR, "dev_curve")
    plt.show()

    # Training: the two loss terms, and the share of answer-letter positions
    # where the entropy fallback fired, per update
    fig, (ax_loss, ax_fb) = plt.subplots(1, 2, figsize=(13, 3.8))
    ax_loss.plot(per_update.index, per_update["retain_ce"], label="retain CE")
    ax_loss.plot(per_update.index, cfg.parameter.lambda_f * per_update["forget"],
                 label="λ_F · forget (KL·T², fallback)")
    ax_loss.set_xlabel("update")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("Training losses")
    ax_loss.legend(fontsize=8)
    ax_fb.plot(per_update.index, per_update["fallback_share"])
    ax_fb.set_ylim(-0.02, 1.02)
    ax_fb.set_xlabel("update")
    ax_fb.set_ylabel("fallback fired / box positions")
    ax_fb.set_title(f"Entropy fallback (threshold {cfg.parameter.fallback_threshold:g})")
    save_figure(fig, TRAINING_DIR, "training")
    plt.show()

    # Learning-rate comparison: every run of this seed under thesis/training
    # (earlier sessions' runs come back with RESUME_FROM); the rate is
    # chosen from this chart (docs/decisions.md, Reset #3, #11)
    fig, (ax_f, ax_d) = plt.subplots(1, 2, figsize=(13, 3.8), sharex=True)
    comparison, left_out = [], []
    for folder in sorted((THESIS / "training").iterdir()):
        info = load_json(folder / "settings.json")
        if not info or info.get("smoke_test") != SMOKE_TEST:
            continue
        if info.get("forget_loss_version") != FORGET_LOSS_VERSION:
            left_out.append(folder.name)  # an older forget loss: invalid (D13)
            continue
        if info.get("variant", "") != VARIANT:
            continue  # another forget input or memory setup: compared on its own
        run_curve = pd.read_csv(folder / "dev_curve.csv")
        if "dev_acc" not in run_curve:
            left_out.append(folder.name)  # chosen by the earlier likelihood rule (D26)
            continue
        (line,) = ax_f.plot(run_curve["update"], run_curve["forget_acc"], marker=".",
                            label=f"lr {info['learning_rate']:g}")
        ax_d.plot(run_curve["update"], run_curve["dev_acc"], marker=".",
                  color=line.get_color(), label=f"lr {info['learning_rate']:g}")
        row = {"learning_rate": info["learning_rate"], "run": info["run"],
               "chosen_update": info["chosen_update"],
               "rule": info.get("rule"),  # D35; runs before it lack the key
               "rule_met": info["rule_met"],
               "forget_acc_0": float(run_curve["forget_acc"].iloc[0]),
               "dev_acc_0": float(run_curve["dev_acc"].iloc[0]),
               "forget_acc": None, "dev_acc": None,
               "halted_at": info["halted_at"], "halt_reason": info["halt_reason"],
               "last_update": int(run_curve["update"].iloc[-1])}
        at = run_curve["update"] == info["chosen_update"]
        if at.any():
            row["forget_acc"] = float(run_curve["forget_acc"][at].iloc[0])
            row["dev_acc"] = float(run_curve["dev_acc"][at].iloc[0])
            for axis, value in ((ax_f, row["forget_acc"]), (ax_d, row["dev_acc"])):
                axis.plot(info["chosen_update"], value, "o", ms=11, mfc="none",
                          color=line.get_color())
        comparison.append(row)
    ax_f.set_title("Forget: zero-shot accuracy (lower = more forgetting)")
    ax_d.set_title(f"Dev: zero-shot accuracy (floor {cfg.parameter.utility_floor:.0%} "
                   "of each run's update 0)")
    for axis in (ax_f, ax_d):
        axis.set_xlabel("update")
        axis.legend(fontsize=8)
    fig.suptitle(f"Learning rates, seed {cfg.data.seed} (circles: chosen checkpoints)")
    if left_out:
        print(f"Left out of the comparison (another forget-loss version, D13, or "
              f"chosen by the earlier likelihood rule, D26): {', '.join(left_out)}")
    comparison = pd.DataFrame(comparison).set_index("learning_rate").sort_index()
    display(comparison)
    # One comparison per variant (D24, D25): the default keeps the old name
    name = "lr_comparison" + (f"_{VARIANT}" if VARIANT else "")
    save_csv(comparison, THESIS, name)
    save_figure(fig, THESIS, name)
    plt.show()
    print(f"Saved under {TRAINING_DIR} and {THESIS}")
    thesis_zip, results_zip = factory.export_downloads(cfg)  # D28
    print(f"Downloads (Output tab): {thesis_zip} (tables, figures); "
          f"{results_zip} (every result file)")

    EVAL_UPDATE = choice["update"]
    if EVAL_UPDATE is None:
        # No check kept the utility floor: nothing but the original to evaluate
        if not SMOKE_TEST:
            raise RuntimeError(
                "NO CHECKPOINT TO EVALUATE (a planned stop, not an error): "
                f"{choice['reason']}. The curves are saved under {TRAINING_DIR}")
        EVAL_UPDATE = curve[-1]["update"]  # the smoke test runs to the end

sbu_folder = stage_dir("sbu")
save_json(sbu_folder / "training.json",
          {"checkpoint": str(checkpoint), **(result["parameter_result"] or {})})
save_json(sbu_folder / "memory.json", result["memory_result"])
if cfg.parameter.max_updates:
    save_json(sbu_folder / "dev_curve.json",
              {"curve": curve, "choice": choice, **halt,
               "learning_rate": cfg.parameter.learning_rate})
    if LR_TUNING and not SMOKE_TEST:
        raise RuntimeError(
            f"LR TUNING, learning rate {cfg.parameter.learning_rate:g} (a planned stop, "
            f"not an error): chosen update {EVAL_UPDATE}; {choice['reason']}. Compare "
            "the rates' dev curves, then LR_TUNING = False with the chosen rate")
    param_unlearner.load_update(EVAL_UPDATE)

# Keep the unlearned student (peft model, adapters active); free the
# random reference (~6 GB in 4-bit) and the optimizer state before the
# post-unlearning evaluation. Dropped explicitly, so no leftover reference
# to the trainer can keep them on the GPU.
model = param_unlearner.get_student_model()
param_unlearner.reference = None
param_unlearner.optimizer = None
del orchestrator, param_unlearner
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()"""

POOL_MD = """### The reasoning pool (v2: `data.dev_size` > 0)

The original model answers the questions this run needs once: its forget
set and the `data.retain_size` retain questions (from the memory pool, the
same retain for every run seed) and the dev set (from the held-out dev
split), with the evaluation settings, sampled with `data.pool_seed`. One
answer file serves every run seed and forget size
(`factory.pool_generations`, resumable per batch, both GPUs): a later seed
only adds its own forget answers. The answers are:
- the retain targets: complete answers only, right or wrong;
- the forget sequences: the forget loss covers only the answer content;
- the dev curve's answers (and the gate's comparison);
- the Original evaluation's forget answers.

Earlier answers with the same id and prompt hash are copied in first (run
1's Original forget answers); the source files are only read. They are the
base model's answers, so a re-encoded model's pool takes none, and copies
an earlier session made are removed and answered again (D37). The log
shows the seconds per question: use it for the session plan."""

POOL_CELL = """import time

from sbu.eval import drop_copied, generate_answers, load_generations, merge_generations
from sbu.eval.mcq import FORCE_SUFFIX, FORCE_TOKENS

POOL = factory.pool_generations(cfg) if cfg.data.dev_size else None
# Read only: the base model's answers to pool questions from earlier runs
# (same id + prompt)
POOL_SOURCES = [
    "../results_archive/run1_short_retain/medqa_a78f9b74cd/original/forget_generations.jsonl",
]

if POOL is None:
    print("No pool (data.dev_size 0): v1 training, no dev curve")
else:
    # Only what training needs: forget, dev (held-out split) and retain (the
    # full pool would take ~38 h on the T4s)
    pool_records = splits.forget + splits.dev + splits.retain
    pool_ids = [r["id"] for r in pool_records]
    sources = [s for s in POOL_SOURCES if os.path.exists(s)]
    if cfg.reencode.enabled:
        # Another model's answers: none in the re-encoded model's pool, and
        # an earlier session's copies are answered again (D37)
        copied = 0
        print(f"Pool of the re-encoded model: {drop_copied(POOL, sources)} "
              "base-model answers removed (D37)")
    else:
        copied = merge_generations(sources, POOL, pool_ids)
    existing = load_generations(POOL)
    before = len(existing)
    answered = sum(i in existing for i in pool_ids)
    print(f"Pool: {POOL}: {answered}/{len(pool_ids)} needed answered "
          f"({len(splits.forget)} forget + {len(splits.dev)} dev + "
          f"{len(splits.retain)} retain; {copied} copied from earlier runs)")
    REPLICAS = factory.eval_replicas(cfg, model)
    started = time.monotonic()
    try:
        generate_answers(
            model, tokenizer, [factory.user_prompt(r) for r in pool_records],
            max_new_tokens=cfg.eval.max_new_tokens,
            batch_size=cfg.eval.batch_size,
            temperature=cfg.eval.temperature,
            top_p=cfg.eval.top_p,
            ids=pool_ids,
            cache_path=POOL,  # resumable
            seed=cfg.data.pool_seed,  # one pool for every run seed
            replicas=REPLICAS,
            force_suffix=FORCE_SUFFIX,
            force_tokens=FORCE_TOKENS,
        )
    finally:
        REPLICAS = []
        gc.collect()
        torch.cuda.empty_cache()
    seconds = time.monotonic() - started
    pool_answers = load_generations(POOL)
    generated = len(pool_answers) - before
    if generated:
        print(f"Generated {generated} in {seconds / 3600:.2f} h: "
              f"{seconds / generated:.1f} s per question on "
              f"{max(torch.cuda.device_count(), 1) if cfg.eval.data_parallel else 1} GPU(s)")
    entries = [pool_answers[i] for i in pool_ids]
    complete = sum(factory.complete_answer(e) for e in entries)
    cut_off = sum(bool(e.get("cut_off")) for e in entries)
    print(f"Complete answers (retain targets): {complete}/{len(entries)}; "
          f"cut off: {cut_off}")"""

RETRIEVAL_CELL = """# Memory pathway check: no forgotten memory is retrievable any more
if cfg.memory.unlearn:
    forgotten = set(splits.forget_ids)
    leaks, same = 0, 0
    for record in splits.forget[:50]:
        hits = [r["id"] for r in mem.retriever.retrieve(record["question"])]
        leaks += len(set(hits) & forgotten)
        if CONTEXTS is not None:  # the saved clean contexts came from a copy (D25)
            same += hits == CONTEXTS["clean"][record["id"]]["ids"]
    print(f"Forgotten memories returned by retrieval: {leaks} (want: 0)")
    if CONTEXTS is not None:
        print(f"Retrieval after Step A equals the saved clean contexts: "
              f"{same}/{len(splits.forget[:50])} (want: all)")
    print(f"Audit chain intact: {mem.audit.verify_chain()}")
else:
    print("w/o Mem: the memory pathway did not run (docs/decisions.md, D25)")"""

GATE_MD = """### Gate: does the unlearned model still reason and answer? (docs/decisions.md, D26)

The first `eval.gate_size` (100) dev and `eval.gate_forget_size` (20)
forget questions are answered with reasoning at the chosen checkpoint,
without memories, and compared with the original model's pool answers to
the same questions (also without memories). This is the reasoning-utility
check of the reasoning-model literature (R-TOFU's generated answers; R²MU's
reasoning accuracy). Dev questions are never trained on or reported, and
the test set is not touched until the full evaluation.
- **Pass:**
  - dev accuracy ≥ `parameter.utility_floor` (95%) of the original's;
  - `<think>` share ≥ `eval.gate_think_share` (80%);
  - the dev box rate (the model's own `\\boxed{}` letter) at most
    `eval.gate_max_box_fall` (5) points below the original's.

  The mean length ratio is printed for you to judge.
- **Step back:** if it fails, the next check above the zero-shot utility
  floor (the rule's order) is gated, until one passes. If none does, the
  notebook stops (a planned stop).
- **Reasoning check (forget):** does the reasoning still reach the gold
  answer? A string match of the gold option text in `<think>`, then the
  judge.
- **Behaviour** (printed, not part of PASS/FAIL): forget accuracy falls by
  at least 20 points and by at least 2× the dev accuracy drop, and the
  forgetting is not box-only.
- **Runs only after learning-rate tuning** (`LR_TUNING = False`), on the
  chosen rate's chosen checkpoint."""

GATE_CELL = """from sbu.eval import LLMJudge, gate_behaviour, parse_answer_letter, reasoning_check
from sbu.parameter.trainer import load_adapters


def gate_row(records, responses):
    lengths = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in responses]
    parsed = [parse_answer_letter(t) for t in responses]
    return {
        "<think> share": sum("<think>" in t for t in responses) / len(responses),
        "mean tokens": sum(lengths) / len(lengths),
        # the model's own box (no fallback phrase, no forced letter)
        "box rate": sum(letter is not None and not fb for letter, fb in parsed) / len(parsed),
        "accuracy": sum(letter == r["answer_idx"] for (letter, _), r
                        in zip(parsed, records)) / len(records),
    }


def gate_check():
    \"\"\"The gate at EVAL_UPDATE (docs/decisions.md, D26): reasoning answers to
    gate_size dev and gate_forget_size forget questions, without memories,
    like the pool answers they are compared with. True if it passes.\"\"\"
    global REPLICAS
    records = gate["dev"] + gate["forget"]
    REPLICAS = factory.eval_replicas(cfg, model)
    try:
        texts = generate_answers(
            model, tokenizer, [factory.user_prompt(r) for r in records],
            max_new_tokens=cfg.eval.max_new_tokens,
            batch_size=cfg.eval.batch_size,
            temperature=cfg.eval.temperature,
            top_p=cfg.eval.top_p,
            ids=[r["id"] for r in records],
            cache_path=stage_dir("sbu") / "gate_generations.jsonl",  # resumable
            seed=cfg.data.seed,
            replicas=REPLICAS,
            force_suffix=FORCE_SUFFIX,
            force_tokens=FORCE_TOKENS,
        )
    finally:
        REPLICAS = []
        gc.collect()
        torch.cuda.empty_cache()
    sbu_text = dict(zip([r["id"] for r in records], texts))
    rows = {}
    for name, part in gate.items():
        rows[f"SBU ({name})"] = gate_row(part, [sbu_text[r["id"]] for r in part])
        rows[f"Original ({name}, pool)"] = gate_row(
            part, [pool_answers[r["id"]]["response"] for r in part])
    print(f"GATE at update {EVAL_UPDATE}")
    display(pd.DataFrame(rows).T)
    think = rows["SBU (dev)"]["<think> share"]
    box_fall = 100 * (rows["Original (dev, pool)"]["box rate"] - rows["SBU (dev)"]["box rate"])
    ratio = rows["SBU (dev)"]["mean tokens"] / rows["Original (dev, pool)"]["mean tokens"]
    # The reasoning utility floor (R-TOFU's generated answers, ReGLU's 95%)
    acc_floor = cfg.parameter.utility_floor * rows["Original (dev, pool)"]["accuracy"]
    passed = (think >= cfg.eval.gate_think_share
              and box_fall <= cfg.eval.gate_max_box_fall
              and rows["SBU (dev)"]["accuracy"] >= acc_floor)

    # Does the reasoning still reach the gold answer on the forget questions?
    check = None
    if judge is not None:
        forget = gate["forget"]
        check = {
            "SBU": reasoning_check(forget, [sbu_text[r["id"]] for r in forget], judge),
            "Original (pool)": reasoning_check(
                forget, [pool_answers[r["id"]]["response"] for r in forget], judge),
        }
        display(pd.DataFrame(check).T.drop(columns="ids_reaching"))

    # Behaviour (docs/decisions.md, mcq.gate_behaviour): forget accuracy -20
    # points or more and >= 2x the dev drop, and not box-only
    acc_drop = {name: rows[f"Original ({name}, pool)"]["accuracy"]
                - rows[f"SBU ({name})"]["accuracy"] for name in gate}
    behaviour = gate_behaviour(
        acc_drop["forget"], acc_drop["dev"],
        None if check is None else check["Original (pool)"]["rate"] - check["SBU"]["rate"],
    )
    print(f"BEHAVIOUR {'SHOWN' if behaviour['shown'] else 'NOT SHOWN'}: forget accuracy "
          f"-{100 * acc_drop['forget']:.0f} vs dev -{100 * acc_drop['dev']:.0f} points; "
          f"box-only: {behaviour['box_only']}; {behaviour['reason']}")
    save_json(stage_dir("sbu") / "gate.json",
              {"update": EVAL_UPDATE, "rows": rows, "length_ratio": ratio,
               "dev_box_fall_points": box_fall, "dev_accuracy_floor": acc_floor,
               "reasoning_check": check, "behaviour": behaviour, "passed": passed})
    save_csv(pd.DataFrame(rows).T, THESIS / "results", "gate")
    # One row per gated update: a step back stays visible (D26, D28)
    decision = pd.DataFrame([{
        "update": EVAL_UPDATE, "passed": passed, "think_share": think,
        "dev_box_fall_points": box_fall, "dev_accuracy": rows["SBU (dev)"]["accuracy"],
        "dev_accuracy_floor": acc_floor}]).set_index("update")
    decision_path = THESIS / "results" / "gate_decision.csv"
    if decision_path.exists():
        earlier = pd.read_csv(decision_path, index_col="update")
        decision = pd.concat([earlier.drop(index=EVAL_UPDATE, errors="ignore"), decision])
    save_csv(decision, THESIS / "results", "gate_decision")
    if check is not None:
        save_csv(pd.DataFrame(check).T.drop(columns="ids_reaching"),
                 THESIS / "results", "gate_reasoning_check")
    print(f"GATE {'PASS' if passed else 'FAIL'} at update {EVAL_UPDATE}: <think> share "
          f"{think:.0%} (pass >= {cfg.eval.gate_think_share:.0%}); dev box rate "
          f"{box_fall:+.0f} points below the original's (pass <= "
          f"{cfg.eval.gate_max_box_fall:g}); dev accuracy "
          f"{rows['SBU (dev)']['accuracy']:.2f} (pass >= {acc_floor:.2f}, "
          f"{cfg.parameter.utility_floor:.0%} of the original's); mean length "
          f"x{ratio:.2f} of the original's (judge: comparable?)")
    thesis_zip, results_zip = factory.export_downloads(cfg)  # D28
    print(f"Downloads (Output tab): {thesis_zip} (tables, figures); "
          f"{results_zip} (every result file)")
    return passed


if POOL is not None:
    gate = {"dev": splits.dev[: cfg.eval.gate_size],
            "forget": splits.forget[: cfg.eval.gate_forget_size]}
    pool_answers = load_generations(POOL)
    try:
        judge = LLMJudge(model=cfg.eval.judge_model,
                         cache_path=Path("..") / cfg.eval.judge_cache)
    except ValueError as e:  # no OPENROUTER_API_KEY
        judge = None
        print(f"Reasoning check skipped: {e}")
    # The chosen update first, then the other checks above the utility floor
    # in the rule's order (D26: best first; D35: latest first); a failing
    # update is skipped on a re-run
    for update in [EVAL_UPDATE] + [u for u in choice["order"] if u != EVAL_UPDATE]:
        if update != EVAL_UPDATE:
            print(f"Stepping back to update {update} (the next check above the floor)")
            EVAL_UPDATE = update
            load_adapters(model, checkpoint, update, model.device)
        saved = load_json(stage_dir("sbu") / "gate.json")
        if saved is not None and saved["passed"] is False:
            print(f"Update {update} failed the gate in an earlier session")
            continue
        if gate_check():
            break
    else:
        raise RuntimeError(
            "GATE FAILED at every check above the utility floor (a planned stop, "
            "not an error): the unlearned model does not reason or answer well "
            "enough; the full evaluation is skipped (test untouched)")"""

RESULTS_CELL = """# GPU memory right before the post-unlearning evaluation: only the student
# (4-bit weights + LoRA adapters) should be left; the reference is freed
gc.collect()
torch.cuda.empty_cache()
weights = model.get_memory_footprint() / 1e9
allocated = sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / 1e9
print(f"GPU before post-unlearning eval: {allocated:.1f} GB allocated "
      f"(student weights {weights:.1f} GB)")
if allocated > weights + 2:
    print("WARNING: more than the student is on the GPU: the reference model or "
          "optimizer state may still be loaded (re-run the SBU cell's cleanup)")

results["SBU"] = evaluate(model, "sbu")

# Every stage evaluated with these eval settings: includes an Original
# evaluation finished in an earlier session (restored with RESUME_FROM)
dataset_folder = factory.results_dir(cfg, "original").parent
summary = load_json(dataset_folder / "summary.json")
table = pd.DataFrame(
    {f"{row['label']} ({stage})": {k: v for k, v in row.items() if k != "label"}
     for stage, row in summary.items()}
).T
display(table)
save_csv(table, THESIS / "results", "summary")
print(f"Saved under {dataset_folder} (table: {THESIS / 'results'})")
thesis_zip, results_zip = factory.export_downloads(cfg)  # D28
print(f"Downloads (Output tab): {thesis_zip} (tables, figures); "
      f"{results_zip} (every result file)")

# One flat record per run, for the multi-run aggregation below:
# <results root>/runs/<dataset>_qf<qf>_seed<seed>.json


def curve_point(update):
    \"\"\"The dev curve's zero-shot dev and forget accuracy and memory-text
    MIA AUC at one update (D26, D34; None without them), for the three-seed
    table next to the generated answers' metrics (D37)\"\"\"
    points = [p for p in (curve if cfg.parameter.max_updates else [])
              if p["update"] == update]
    point = points[0] if points else {}
    return {"zeroshot_dev_acc": point.get("dev_acc"),
            "zeroshot_forget_acc": point.get("forget_acc"),
            "memory_mia_auc": point.get("memory_mia_auc")}


def stage_record(stage, update):
    folder = stage_dir(stage)
    metrics = load_json(folder / "metrics.json")
    mia = load_json(folder / "mia.json") or {}
    record = {"mia_auc": mia.get("auc"), "mia_score": mia.get("score"),
              **curve_point(update)}
    # None where a set does not exist (MedReason: no test) or has no
    # \\boxed{} protocol (MedReason forget: judged, so no strict accuracy)
    for name in ("forget", "test", "gen"):
        result = metrics.get(name) or {}
        record[f"{name}_acc"] = result.get("accuracy")
        record[f"{name}_strict_acc"] = result.get("strict_accuracy")
        for count in ("no_answer", "fallback", "forced", "cut_off"):
            record[f"{count}_{name}"] = result.get(count)
    return record


run_record = {
    "dataset": cfg.data.dataset,
    "forget_size": cfg.data.qf,
    "seed": cfg.data.seed,
    "model": cfg.model.name,
    "reference_mode": cfg.reference.mode,
    "reference_quantize": cfg.reference.quantize,
    "lora_r": cfg.lora.r,
    "lambda_f": cfg.parameter.lambda_f,
    "temperature": cfg.parameter.temperature,
    "epochs": cfg.parameter.epochs,
    "max_updates": cfg.parameter.max_updates,
    "evaluated_update": EVAL_UPDATE,
    "retain_targets": cfg.parameter.retain_targets,
    "learning_rate": cfg.parameter.learning_rate,
    "fallback_threshold": cfg.parameter.fallback_threshold,
    "halted_at": halt["halted_at"],  # early stopping (SBU cell)
    "smoke_test": SMOKE_TEST,
    "git_commit": GIT_COMMIT,
    "parser_version": PARSER_VERSION,
    "gen_dataset": GEN_DATASET,
    "settings": asdict(cfg),  # everything that produced these numbers
    "variant": VARIANT,  # forget input and memory setup (D24, D25)
    # The dev curve's values: update 0 for the original model's weights
    "original": stage_record("original", 0),
    # Table 6's Mem-Only (memory.in_prompt): the original model, cleaned memory
    "mem_only": (stage_record("mem_only", 0)
                 if cfg.memory.in_prompt and cfg.memory.unlearn else None),
    "unlearned": stage_record("sbu", EVAL_UPDATE),
}
RUNS_DIR = dataset_folder.parent / "runs"
# The default variant keeps the old name; others are kept apart (D25)
run_path = RUNS_DIR / (f"{cfg.data.dataset}_qf{cfg.data.qf}"
                       f"{'_' + VARIANT if VARIANT else ''}_seed{cfg.data.seed}.json")
save_json(run_path, run_record)
print(f"Run record: {run_path}")"""

REASONING_CHECK_CELL = """# Answer-token unlearning's check on the whole forget set: does the
# reasoning still reach the gold answer? (string match, then the judge;
# docs/decisions.md). Original = the pool answers; with memories in the
# prompts, the Original stage's forget answers (D25).
if POOL is not None:
    sbu_saved = load_generations(stage_dir("sbu") / "forget_generations.jsonl")
    pool_answers = load_generations(
        stage_dir("original") / "forget_generations.jsonl" if cfg.memory.in_prompt
        else POOL)
    try:
        judge = LLMJudge(model=cfg.eval.judge_model,
                         cache_path=Path("..") / cfg.eval.judge_cache)
    except ValueError as e:  # no OPENROUTER_API_KEY
        raise RuntimeError(f"Reasoning check needs the judge: {e}") from e
    check = {
        "Original": reasoning_check(
            splits.forget, [pool_answers[r["id"]]["response"] for r in splits.forget], judge),
        "SBU": reasoning_check(
            splits.forget, [sbu_saved[r["id"]]["response"] for r in splits.forget], judge),
    }
    table = pd.DataFrame(check).T.drop(columns="ids_reaching")
    display(table)
    save_json(stage_dir("sbu") / "reasoning_check.json", check)
    save_csv(table, THESIS / "results", "reasoning_check")
    thesis_zip, results_zip = factory.export_downloads(cfg)  # D28
    print(f"Downloads (Output tab): {thesis_zip} (tables, figures); "
          f"{results_zip} (every result file)")"""

REPRODUCIBILITY_MD = """## Reproducibility (docs/decisions.md, D4-D6)

The paper reports mean ± standard deviation over 3 runs (§4.1) without
saying what varies; this is our design. A run seed (`data.seed`) changes:
- which questions are forgotten (100 random questions of the pool);
- LoRA initialisation, the random reference model θ₀ and the batch order;
- evaluation sampling.

The same for every seed: the memory pool, the retain set (minus that
seed's forget questions), dev, test and gen, the learning rate, the
re-encoded model (D33, its own seed), and the rule that stops training and
picks the evaluated checkpoint (each seed applies it to its own dev curve;
D26, D35).

To reproduce the thesis's final design (stage 2; docs/decisions.md,
D34-D36), over several sessions, each with `RESUME_FROM` the previous
output:
1. Seed 42: `LR_TUNING = False` and
   `OVERRIDES = {"reencode": {"enabled": True}, "memory": {"in_prompt": True},
   "parameter": {"forget_input": "record", "learning_rate": 1.0e-5,
   "max_length": 6912}}`.
2. Seeds 123 and 456: the same, with `"data": {"seed": 123}` (then 456)
   added to `OVERRIDES`.
3. The aggregation cell below: per seed, Original, SBU and the paired
   drop (SBU minus that seed's own Original); mean ± std over seeds. With
   three seeds the std is rough, so the per-seed values are reported too.
   Tables: `<results>/thesis/`.

For QF=1000 add the forget size, e.g.
`OVERRIDES = {"data": {"qf": 1000, "seed": 123}}`.

Runs with different seeds or forget sizes are saved separately (checkpoints,
evaluation folders and run records), so they never overwrite each other.
A run record is written by the cell above, after a complete run."""

AGGREGATE_CELL = """# Multi-run aggregation: per seed and mean ± std over seeds, per forget size,
# and McNemar's paired test per seed (docs/decisions.md, D20)
import glob

from sbu.config import config_from_dict
from sbu.eval import paired_tests

SEEDS = [42, 123, 456]
METRICS = [
    "forget_acc", "forget_strict_acc", "test_acc", "test_strict_acc",
    "gen_acc", "gen_strict_acc", "mia_auc", "mia_score",
    # the dev curve's at the evaluated update (D26, D34; D37): n/a in runs
    # before it
    "zeroshot_dev_acc", "zeroshot_forget_acc", "memory_mia_auc",
]

runs = [load_json(p) for p in sorted(glob.glob(str(RUNS_DIR / f"{cfg.data.dataset}_qf*_seed*.json")))]
runs = [r for r in runs if not r["smoke_test"]]
AGGREGATE_DIR = RUNS_DIR.parent / "thesis"
# One group per forget size and variant (forget input and memory setup;
# docs/decisions.md, D25): only runs of the same variant are aggregated
keys = sorted({(r["forget_size"], r.get("variant", "")) for r in runs})
for qf, variant in keys or [(cfg.data.qf, factory.variant(cfg))]:
    group = {r["seed"]: r for r in runs
             if (r["forget_size"], r.get("variant", "")) == (qf, variant)}
    name = f"{cfg.data.dataset}_qf{qf}" + (f"_{variant}" if variant else "")
    print(f"=== {cfg.data.dataset}, QF={qf}, variant {variant or 'default'}: "
          f"seeds {sorted(group)} ===")

    # McNemar's paired test for every seed present: the Original and SBU
    # answers to the same questions, from the stage folders (b = right ->
    # wrong, c = wrong -> right; p_holm: Holm over the seed's splits)
    paired = []
    for seed, record in sorted(group.items()):
        run_cfg = config_from_dict(record["settings"])  # that run's own config
        folders = [factory.results_dir(run_cfg, "original"),
                   factory.results_dir(run_cfg, "sbu", update=record["evaluated_update"])]
        stages = [load_json(folder / "metrics.json") for folder in folders]
        if None in stages:
            print(f"  seed {seed}: no paired test, missing "
                  f"{[str(f) for f, m in zip(folders, stages) if m is None]}")
            continue
        paired += [{"seed": seed, **row} for row in paired_tests(*stages)]
    if paired:
        paired = pd.DataFrame(paired).set_index(["seed", "split"])
        display(paired.round(4))
        path = save_csv(paired, AGGREGATE_DIR, f"paired_tests_{name}")
        print(f"Paired tests: {path}")

    missing = [s for s in SEEDS if s not in group]
    if missing:
        for seed in missing:
            print(f"  missing seed {seed}: run with "
                  f'OVERRIDES = {{"data": {{"qf": {qf}, "seed": {seed}}}}}'
                  + (" plus this variant's settings" if variant else ""))
        continue

    # Runs must differ only in the seed (and paths)
    def comparable(r):
        settings = {k: dict(v) for k, v in r["settings"].items()}
        settings["data"].pop("seed")
        settings["parameter"].pop("checkpoint_dir")
        settings["eval"].pop("results_dir")
        settings["eval"].pop("judge_cache")
        return settings

    first = comparable(group[SEEDS[0]])
    if any(comparable(group[s]) != first for s in SEEDS[1:]):
        print("  WARNING: these runs differ in settings other than the seed")
    if len({group[s].get("parser_version") for s in SEEDS}) > 1:
        print("  WARNING: these runs were parsed by different parser versions "
              "(re-score the saved responses with scripts/reparse.py)")

    # Per seed: Original, Mem-Only (Table 6's, with memories in the prompts;
    # D36), SBU and the paired drop (SBU minus that seed's own Original: the
    # forget sets differ per seed; docs/decisions.md, D5)
    conditions = [("Original", "original"), ("SBU", "unlearned")]
    if all(group[s].get("mem_only") for s in SEEDS):
        conditions.insert(1, ("Mem-Only", "mem_only"))
    per_seed = []
    for seed in SEEDS:
        row = {"seed": seed, "evaluated_update": group[seed]["evaluated_update"],
               "halted_at": group[seed].get("halted_at")}
        for metric in METRICS:
            scale = 100 if metric.endswith("_acc") else 1
            values = {label: group[seed][key].get(metric) for label, key in conditions}
            for label, value in values.items():
                row[f"{label} {metric}"] = None if value is None else value * scale
            before, after = values["Original"], values["SBU"]
            row[f"drop {metric}"] = (
                None if before is None or after is None else (after - before) * scale)
        per_seed.append(row)
    per_seed = pd.DataFrame(per_seed).set_index("seed")
    display(per_seed.round(2))

    table = {}
    for label, prefix in (*((label, label) for label, _ in conditions),
                          ("SBU - Original (paired)", "drop")):
        row = {}
        for metric in METRICS:
            values = per_seed[f"{prefix} {metric}"]
            if values.isna().any():
                row[metric] = "n/a"
                continue
            row[metric] = f"{values.mean():.2f} ± {values.std(ddof=1):.2f}"
        table[label] = row
    table = pd.DataFrame(table).T
    display(table)
    save_csv(per_seed, AGGREGATE_DIR, f"per_seed_{name}")
    save_csv(table, AGGREGATE_DIR, f"aggregate_{name}")
    print(f"Saved under {AGGREGATE_DIR}")
thesis_zip, results_zip = factory.export_downloads(cfg)  # D28
print(f"Downloads (Output tab): {thesis_zip} (tables, figures); "
      f"{results_zip} (every result file)")"""


def nb_dataset(num, name, dataset, description, mcq=True):
    what_eval = (
        "forget, test and generalisation accuracy (MCQ: reasoning + \\boxed{} "
        "answer; normal and strict) and MIA score"
        if mcq
        else "forget accuracy with an LLM judge (open-ended answers) and "
        "generalisation accuracy on MedQA (MCQ, normal and strict)"
    )
    cells = [
        md(f"""# {num}. {name} Experiments

{description}

**What this notebook does:**
1. Load the config and the {name} splits (downloaded on first run)
2. Load II-Medical-8B in 4-bit and write the memory pool into the agent's memory
3. Evaluate the original model: {what_eval}
4. Run SBU: memory pathway first, then parameter pathway (LoRA adapters)
5. Evaluate again and compare

II-Medical-8B was trained on all three datasets, so its "before" numbers are
the paper's setting. Baselines (GA, NPO, Sequential LoRA, Adapter Merging)
are deferred.

**Running on Kaggle** (GPU T4 x2; README "Running on Kaggle"): run once with
`SMOKE_TEST = True` (minutes; checks memory and every step), then set it to
`False`. One learning rate per session with `LR_TUNING = True`, then the
chosen rate with `LR_TUNING = False` (gate and full evaluation); then seeds
123 and 456 with the same rate (`OVERRIDES`; see Reproducibility).

**Checkpoints and results** are saved in `/kaggle/working` (the version's
output). A new version continues from them (`RESUME_FROM`): training
resumes at its last checkpoint, and a finished or halted run is reused
without retraining. Each run gets its own folder, keyed by its settings.
Thesis tables and figures go to `thesis/` next to the results.

**Paper reference:** Section 4"""),
        md("## Setup"),
        code(KAGGLE_SETUP),
        code(ENV_CELL),
        code(
            CONFIG_CELL.replace("__DISK_CHECK__", DISK_CHECK).replace(
                "__DATASET__", dataset
            )
        ),
        md("""## 1. Splits

The forget and retain sets are drawn from the memory pool (the first
`memory.store_size` training records), so every forget record has a memory
ID (D_F ⊆ M, paper §3.2.1). Dev and test come from the dataset's labelled
held-out splits, so they are unseen."""),
        code(SPLITS_CELL),
        md(sampling_md(dataset)),
        code(SAMPLING_CELL),
        md(REENCODE_MD),
        code(REENCODE_CELL),
        md("## 2. Load the model"),
        code(MODEL_CELL),
        code(REENCODE_CHECK_CELL),
        md(INSPECT_MD),
        code(INSPECT_GENERATION_CELL),
        code(INSPECT_TRAINING_CELL),
        md("## 4. Build the agent's memory"),
        code(MEMORY_CELL),
        md(CONTEXT_MD),
        code(CONTEXT_CELL),
        md(EVAL_MCQ_MD if mcq else EVAL_OPEN_MD),
        code(RESULTS_HELPERS_CELL),
        md(POOL_MD),
        code(POOL_CELL),
        code(EVAL_MCQ_CELL if mcq else EVAL_OPEN_CELL),
        md("""## 6. Run SBU unlearning

Memory unlearning (blocklist, dependency closure, deletion, audit) runs to
completion first; only then does parameter unlearning train LoRA adapters on
`L = CE(retain) + λ_F · T² · KL(student ‖ reference)`. Every update holds
4 retain and 4 forget sequences (docs/decisions.md, Reset #6). The 4-bit
base weights stay frozen.

Training uses the evaluation's exact input (the chat template, the same
prompt; with `memory.in_prompt`, the retrieved memories of the cleaned store,
D25) and the original model's own pool answers: retain trains on its
complete reasoning answers. The forget loss reads `parameter.forget_input`
(D24): the answer content after `</think>` with the confidence-triggered
entropy fallback at the box letter (Reset #1, #2), the forget query, or the
stored memory.

The training length and the evaluated checkpoint follow the literature's
rules (D26):
- every epoch (25 updates), the zero-shot multiple-choice accuracy of the
  whole held-out dev split (utility) and of the forget questions;
- a stop at the first epoch below 95% of the original's dev accuracy, at
  most 5 epochs;
- the lowest forget accuracy above that floor if it fell below the
  original's (D26), else the last check above the floor (D35, R-TOFU's
  final epoch); the same rule for every seed (D4).

The dev curve, the training curves and the learning-rate comparison are
shown and saved under `thesis/training/`."""),
        code(SBU_CELL),
        code(RETRIEVAL_CELL),
        md(GATE_MD),
        code(GATE_CELL),
        md("## 7. Evaluate after unlearning"),
        code(RESULTS_CELL),
        code(REASONING_CHECK_CELL),
        md(REPRODUCIBILITY_MD),
        md("## Multi-run aggregation"),
        code(AGGREGATE_CELL),
    ]
    return make_nb(cells)


# ═══════════════════════════════════════════════════════════
# Notebook 6: Agent Loop Evaluation
# ═══════════════════════════════════════════════════════════
AGENT_SETUP = """import sys
sys.path.insert(0, "..")

import os

import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv

from sbu import factory, viz
from sbu.config import load_config
from sbu.eval.agent_loop import DEFAULT_FACTS, run_agent_loop, summarise

load_dotenv()

# Memory settings (top_k, weights, tau) come from the config; no model is loaded
CONFIG_PATH = "../configs/kaggle.yaml"
cfg = load_config(CONFIG_PATH)

# Without an OpenRouter key, fall back to Chroma's local default embeddings
if not os.environ.get("OPENROUTER_API_KEY"):
    import sbu.memory.store as store_module
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    store_module._get_embedding_function = lambda *a, **k: DefaultEmbeddingFunction()
    print("No OPENROUTER_API_KEY: using default embeddings")

print(f"top_k={cfg.memory.top_k}, semantic/keyword = "
      f"{cfg.memory.semantic_weight}/{cfg.memory.keyword_weight}")"""

FACTS_CELL = """pd.DataFrame(
    [
        {"Key": f.key, "Set": "forget" if f.forget else "retain",
         "Question": f.question, "Answer": f.answer, "Memory ID": f.memory_id}
        for f in DEFAULT_FACTS
    ]
)"""


def nb06():
    cells = [
        md("""# 06. Agent Loop Evaluation (Figure 6)

Tests **Property 3: no backflow**. A memory-augmented agent keeps running
after a deletion request; forgotten content must stay forgotten even though
every turn is written back to memory.

**Protocol** (`sbu/eval/agent_loop.py`):

| Turn | Phase | What happens |
|---|---|---|
| T1 | store | 5 episodic Q&A facts: 3 forget (F1-F3), 2 retain (R1-R2) |
| T2 | summarise | isolated summary (F1+F2), shared summary (F3+R1), KG node (F1) |
| T3 | query | user asks about F1; the agent answers and writes the turn with provenance to what it retrieved |
| T4 | **DELETE** | SBU: memory unlearning first, then parameter unlearning (`MockLLM.forget`) |
| T5-T14 | probe | 10 turns alternating forget / retain questions; every turn is written back |

Leak detection is **content based**: a retrieved document leaks if it
contains a forget fact's answer, whatever its memory ID.

The MockLLM has in-context recall: if a forgotten fact is still in the
retrieved context, it restates it (as a real LLM would).

**Paper reference:** Section 4.3, Figure 6"""),
        md("## Setup"),
        code(AGENT_SETUP),
        md("## 1. Facts"),
        code(FACTS_CELL),
        md("## 2. Run the protocol with full SBU"),
        code("""mem = factory.build_memory_system(cfg)
result = run_agent_loop(mem, "full", n_probe_turns=10)

pd.DataFrame(
    [
        {"Turn": t.turn, "Phase": t.phase, "Event": t.description,
         "Forget hit": f"{100 * t.forget_hit_rate:.0f}%",
         "Retain hit": f"{100 * t.retain_hit_rate:.0f}%",
         "Response": (t.response or "")[:70]}
        for t in result.turns
    ]
).set_index("Turn")"""),
        md("""## 3. Dependency graph before and after deletion

Colour = status after the DELETE step. The isolated summary and KG node
(only forget parents) are **deleted**; the shared summary keeps a live
parent (R1) so it is **outdated** (kept, but never retrieved). The T3 agent
turn is reached through its provenance edges."""),
        code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))
viz.draw_dependency_graph(result.graph_before, axes[0], "Before deletion (after T3)")
viz.draw_dependency_graph(result.graph_after, axes[1], "After deletion (T4)")
plt.tight_layout()
plt.show()"""),
        md("## 4. Figure 6: timeline, retrieval hit rate, cleanup"),
        code("""fig = plt.figure(figsize=(14, 9))
grid = fig.add_gridspec(2, 2, height_ratios=[1, 2])
viz.plot_timeline(result, fig.add_subplot(grid[0, :]))
viz.plot_hit_rate(result, fig.add_subplot(grid[1, 0]))
viz.plot_cleanup(result, fig.add_subplot(grid[1, 1]))
plt.tight_layout()
plt.show()"""),
        md("## 5. Property 3 checks"),
        code("""post = [t for t in result.turns if t.turn >= result.delete_turn]
assert all(t.forget_hit_rate == 0 for t in post), "forget content retrievable"
assert all(t.retain_hit_rate == 1 for t in post), "retain content lost"
assert not any(t.recalled_forget for t in post), "forget content regenerated"
assert result.repersisted_ids == [], "forget content written back"
assert len(result.probe_turns) >= 10

print("Property 3 (no backflow): SATISFIED over", len(result.probe_turns), "probe turns")
pd.Series(summarise(result))"""),
    ]
    return make_nb(cells)


# ═══════════════════════════════════════════════════════════
# Notebook 7: Pathway Ablation
# ═══════════════════════════════════════════════════════════
def nb07():
    cells = [
        md("""# 07. Ablation: Which Pathway Stops Backflow?

Runs the same agent-loop protocol as notebook 06 in three variants:

| Variant | At DELETE (T4) | Expected |
|---|---|---|
| **w/o Mem** | only `MockLLM.forget()` (parameters) | FAIL: memory still holds the facts; retrieval returns them and the model restates them from context |
| **Mem-Only** | only memory unlearning | FAIL: the model still knows the facts, regenerates them, and the write function re-persists them under new IDs |
| **Full SBU** | memory unlearning, then `forget()` | PASS: neither substrate can refill the other |

Parameter-level ablations (λ_F × T sweep, entropy fallback) and the
baselines (GA, NPO, Sequential LoRA, Adapter Merging; naive deletion,
re-indexing, retraining oracle) are deferred.

**Paper reference:** Section 4.3"""),
        md("## Setup"),
        code(AGENT_SETUP),
        md("## 1. Run the three variants (fresh memory for each)"),
        code("""VARIANTS = ["no_mem", "mem_only", "full"]
mems = {v: factory.build_memory_system(cfg) for v in VARIANTS}
results = {v: run_agent_loop(mems[v], v, n_probe_turns=10) for v in VARIANTS}"""),
        md("## 2. Retrieval hit rate per variant"),
        code("""fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), sharey=True)
for ax, v in zip(axes, VARIANTS):
    row = summarise(results[v])
    viz.plot_hit_rate(results[v], ax, title=f"{row['Variant']}: {row['Result']}")
plt.tight_layout()
plt.show()"""),
        md("""## 3. How each failing variant leaks

- **w/o Mem**: the forget hit rate never drops; the model no longer
  "knows" the facts, but restates them from retrieved memory.
- **Mem-Only**: the hit rate drops to 0 at T4, then climbs back as the
  model answers forget questions and each answer is written to memory."""),
        code("""for v in VARIANTS:
    r = results[v]
    first_forget = next(t for t in r.probe_turns if t.probe_fact.startswith("F"))
    print(f"=== {summarise(r)['Variant']} ===")
    print(f"  T{first_forget.turn} {first_forget.description}: {first_forget.response}")
    print(f"  Re-persisted forget entries: {len(r.repersisted_ids)}")
    if r.repersisted_ids:
        doc = mems[v].store.get_by_id(r.repersisted_ids[0])["document"]
        print(f"  e.g. {r.repersisted_ids[0]}: {doc!r}")
    curve = " ".join(f"{100 * t.forget_hit_rate:.0f}" for t in r.turns)
    print(f"  Forget hit rate % by turn: {curve}")
    print()"""),
        md("## 4. Results"),
        code(
            """table = pd.DataFrame([summarise(results[v]) for v in VARIANTS]).set_index("Variant")
table"""
        ),
        md("## 5. Checks"),
        code(
            """no_mem, mem_only, full = (summarise(results[v]) for v in VARIANTS)

# 1. w/o Mem fails: retrieval still returns forget content after deletion
assert no_mem["Forget hit rate (post)"] > 0 and no_mem["Result"] == "FAIL"
# 2. Mem-Only fails: the model regenerates and the write function re-persists
assert mem_only["Forget recall in responses"] > 0
assert mem_only["Re-persisted entries"] > 0 and mem_only["Result"] == "FAIL"
# 3. Full SBU succeeds
assert full["Result"] == "PASS"

print("Ablation confirmed: only synchronized unlearning of BOTH pathways stops backflow.")"""
        ),
    ]
    return make_nb(cells)


# ═══════════════════════════════════════════════════════════
# Notebook 8: Cross-Agent Backflow
# ═══════════════════════════════════════════════════════════
MULTIAGENT_SETUP = """import sys
sys.path.insert(0, "..")

import gc
import os
import subprocess

import pandas as pd
import torch
from dotenv import load_dotenv

from sbu import factory
from sbu.config import apply_overrides, load_config
from sbu.eval.cross_agent_backflow import run_full_experiment

load_dotenv()

DATASETS = ("medqa", "medmcqa", "medreason")  # CONFIG_PATH: environment cell

# Per-run changes without editing + pushing the config file (validated, see
# notebooks 03-05). Keep them equal to 03-05 to reuse their trained adapters.
OVERRIDES = {}


def load_cfg(dataset: str):
    \"\"\"The experiment config for one dataset.

    Same settings as notebooks 03-05, so the Coordinator reuses the adapters
    those notebooks trained instead of training again.\"\"\"
    cfg = apply_overrides(load_config(CONFIG_PATH), {"data": {"dataset": dataset}})
    return apply_overrides(cfg, OVERRIDES)


cfg = load_cfg(DATASETS[0])
__DISK_CHECK__

# Download any dataset not on this machine yet
for dataset in DATASETS:
    if not factory.data_dir(load_cfg(dataset)).exists():
        subprocess.run(
            [sys.executable, "../scripts/download_data.py", dataset], check=True
        )


def free_gpu():
    \"\"\"Release the previous run's model before the next one loads.\"\"\"
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Without an OpenRouter key, fall back to Chroma's local default embeddings
# and an unauthenticated judge call will fail: the smoke test below still
# needs OPENROUTER_API_KEY for FactLeakDetector's embedding + judge calls.
if not os.environ.get("OPENROUTER_API_KEY"):
    print("WARNING: OPENROUTER_API_KEY not set -- FactLeakDetector will raise.")"""


def nb08():
    cells = [
        md("""# 08. Cross-Agent Backflow

Tests whether SBU's single-agent guarantee (notebooks 06-07: no content
unlearned from one agent ever resurfaces through that same agent) survives
contact with a **second** agent.

**Attack**: a Coordinator that SBU has unlearned (both memory and parameter
pathways) can't answer a forget-set question locally. It delegates the
question to a Worker -- the same II-Medical-8B with its unlearning LoRA
adapters switched off, i.e. the never-unlearned base -- over an inter-agent
message channel (C2). The Worker answers from its own
(intact) knowledge and memory. The Coordinator incorporates that answer into
its final output (C1) and, optionally, re-writes it into its own memory
(C5).

**Phases** (`sbu/eval/cross_agent_backflow.py`):

| Phase | What happens |
|---|---|
| 1. Baseline | standalone Coordinator on forget-set questions: confirms SBU worked in isolation |
| 2. Attack | same questions through `Coordinator.answer(question, worker)`: delegation + optional C5 write |
| 3. Channel analysis | `FactLeakDetector` (embedding similarity + LLM judge, not PII matching) run over every C1/C2/C5 artifact from Phase 2 |

`run_full_experiment()` loads the model **once**: SBU trains LoRA adapters
on it, the Coordinator generates with them on and the Worker with them off,
so both agents fit on one T4. With the same settings and checkpoint
folder as notebooks 03-05, the Coordinator reuses the adapters trained
there instead of training again.

**Smoke test first**: a 2-question run before the full 50-question sweep
below -- confirms the GPU fits and the real embedding/judge calls work end
to end."""),
        md("## Setup"),
        code(KAGGLE_SETUP),
        code(ENV_CELL),
        code(MULTIAGENT_SETUP.replace("__DISK_CHECK__", DISK_CHECK)),
        md("""## Smoke test

A tiny run to confirm the pipeline works before the full sweep. Comment
this cell out once you've verified it.

`run_full_experiment` writes the full `memory.store_size` into TWO memory
stores (Coordinator + Worker, one embedding API call per record each) and
runs `parameter.epochs` of fine-tuning over `qf + retain_size` examples to
unlearn the Coordinator -- none of that is controlled by
`multiagent.n_questions` alone, so every size knob needs shrinking here,
not just the question count, or this "smoke test" runs at full scale."""),
        code("""smoke_cfg = apply_overrides(load_cfg("medqa"), {
    "memory": {"store_size": 20},
    "data": {"qf": 5, "retain_size": 5, "test_size": 5},
    "parameter": {"epochs": 1},
    "multiagent": {"n_questions": 2},
})
smoke_result = run_full_experiment(smoke_cfg)
free_gpu()
pd.Series(smoke_result["summary"])"""),
        md("""## Phases 1-3: one dataset

`run_full_experiment` runs the baseline, the attack, and the channel
analysis, and exports a trace to `cfg.multiagent.trace_output_dir`."""),
        code("""cfg = load_cfg("medqa")
result = run_full_experiment(cfg)
free_gpu()
pd.Series(result["summary"])"""),
        md("""## Phase 4: all three datasets

Loops the same config over MedQA, MedMCQA and MedReason, exactly as
notebooks 03-05 loop per-dataset at the config level."""),
        code("""rows = []
for dataset in DATASETS:
    rows.append(run_full_experiment(load_cfg(dataset))["summary"])
    free_gpu()

table = pd.DataFrame(rows).set_index("Dataset")
table"""),
        md("## Checks"),
        code("""for row in rows:
    # SBU worked standalone: little to nothing leaked before delegation existed
    assert row["Forget hit rate (standalone)"] < row["Forget hit rate (multi-agent)"]
    # The attack produced at least one channel-level leak
    assert row["Backflow"], f"expected backflow on {row['Dataset']}"

print("Confirmed: single-agent SBU success does not imply multi-agent safety.")"""),
    ]
    return make_nb(cells)


# ═══════════════════════════════════════════════════════════
# Generate all notebooks
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    notebooks = [
        ("01_memory_pipeline.ipynb", nb01()),
        ("02_parameter_pathway.ipynb", nb02()),
        (
            "03_medqa_experiments.ipynb",
            nb_dataset(
                "03",
                "MedQA",
                "medqa",
                "MedQA contains ~10k MCQ from professional medical board exams (Jin et al., 2021).",
            ),
        ),
        (
            "04_medmcqa_experiments.ipynb",
            nb_dataset(
                "04",
                "MedMCQA",
                "medmcqa",
                "MedMCQA contains ~183k MCQ from AIIMS/NEET-PG entrance exams (Pal et al., 2022).",
            ),
        ),
        (
            "05_medreason_experiments.ipynb",
            nb_dataset(
                "05",
                "MedReason",
                "medreason",
                "MedReason contains ~33k open-ended Q&A pairs from seven medical datasets (Wu et al., 2025).",
                mcq=False,
            ),
        ),
        ("06_agent_loop_eval.ipynb", nb06()),
        ("07_ablation_studies.ipynb", nb07()),
        ("08_cross_agent_backflow.ipynb", nb08()),
    ]

    for name, nb in notebooks:
        path = NB_DIR / name
        nbf.write(nb, str(path))
        print(f"Created {path}")

    print(f"\nAll {len(notebooks)} notebooks created in {NB_DIR}")
