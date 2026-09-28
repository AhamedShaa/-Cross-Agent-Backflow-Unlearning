"""Generate all experiment notebooks for the SBU project."""

from pathlib import Path

import nbformat as nbf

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
        code("""# If running on Colab, uncomment:
# !pip install chromadb rank-bm25 openai python-dotenv
# !pip install -e ..

import sys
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
5. The entropy fallback mechanism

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
print(f"  Fallback used:    {info['entropy_fallback_used']}")"""),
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
        md(
            """## Key takeaways

1. **KL-to-random** aligns the model toward maximum uncertainty on forget queries
2. **Temperature T=2.0** smooths the KL landscape for stable optimization
3. **T^2 multiplier** compensates for gradient magnitude reduction from temperature scaling
4. **lambda_F=1.5** balances forgetting and retention
5. **Entropy fallback** catches NaN from degenerate reference outputs
6. **Uncertain outputs are write-safe**: they do not create problematic new memories"""
        ),
    ]
    return make_nb(cells)


# ═══════════════════════════════════════════════════════════
# Notebook 3-5: Dataset experiments (template)
# ═══════════════════════════════════════════════════════════
REPO_URL = "https://github.com/AhamedShaa/-Cross-Agent-Backflow-Unlearning.git"

COLAB_SETUP = """# Colab only: clone the repo and install what Colab lacks.
# Locally (uv environment) this cell does nothing.
import os
import subprocess
import sys

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    repo = "/content/sbu-project"
    if not os.path.exists(repo):
        subprocess.run(["git", "clone", "__REPO_URL__", repo], check=True)
    # Keeps Colab's own torch/numpy; installs only the missing packages
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r",
         f"{repo}/requirements-colab.txt"],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", repo, "--no-deps"],
        check=True,
    )
    os.chdir(f"{repo}/notebooks")
    # API key from Colab secrets (key icon in the left sidebar)
    try:
        from google.colab import userdata

        os.environ["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY")
    except Exception:
        print("No OPENROUTER_API_KEY secret: using default embeddings")""".replace(
    "__REPO_URL__", REPO_URL
)

CONFIG_CELL = """import sys
sys.path.insert(0, "..")

import gc
import json
import os
from pathlib import Path

import pandas as pd
import torch
from dotenv import load_dotenv
from tqdm import tqdm

from sbu import factory
from sbu.config import load_config

load_dotenv()

# ── The ONLY line to change between stages ─────────────────────
CONFIG_PATH = "../configs/stage1_colab_t4.yaml"   # Colab T4, Qwen2.5-0.5B
# CONFIG_PATH = "../configs/stage2_a100.yaml"     # 2x A100, II-Medical-8B

cfg = load_config(CONFIG_PATH)
cfg.data.dataset = "__DATASET__"  # this notebook's dataset
torch.manual_seed(cfg.data.seed)

# Without an OpenRouter key, fall back to Chroma's local default embeddings
if not os.environ.get("OPENROUTER_API_KEY"):
    import sbu.memory.store as store_module
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    store_module._get_embedding_function = lambda *a, **k: DefaultEmbeddingFunction()
    print("No OPENROUTER_API_KEY: using default embeddings")

print(f"Config: {CONFIG_PATH}")
print(f"Model:  {cfg.model.name}")
print(f"Device: {factory.resolve_device()} | dtype: {factory.resolve_dtype(cfg.model.dtype)}")
print(f"Reference: {cfg.reference.mode} | lambda_F={cfg.parameter.lambda_f} T={cfg.parameter.temperature}")"""

SPLITS_CELL = """splits = factory.make_splits(cfg)

print(f"Memory pool:      {len(splits.memory_pool)} records (m_0000...)")
print(f"Forget set (D_F): {len(splits.forget)}")
print(f"Retain set (D_R): {len(splits.retain)} (used in parameter training)")
print(f"Test set:         {len(splits.test)}")"""

MODEL_CELL = """model, tokenizer = factory.load_model_and_tokenizer(cfg)
n_params = sum(p.numel() for p in model.parameters())
print(f"Loaded {cfg.model.name}: {n_params / 1e9:.2f}B params, "
      f"dtype={next(model.parameters()).dtype}")
if torch.cuda.is_available():
    print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.1f} GB")"""

MEMORY_CELL = """from sbu.parameter.data import format_qa_text

mem = factory.build_memory_system(cfg)
for i, record in enumerate(tqdm(splits.memory_pool, desc="Writing memory")):
    mem.writer.write_episodic(
        format_qa_text(record["question"], record["answer"]),
        item_id=factory.memory_id(i),
    )
print(f"Memory store: {mem.store.count} entries")"""

EVAL_MCQ_CELL = """from sbu.eval import compute_mia, evaluate_mcq, per_sample_loss


def qa_texts(records):
    return [format_qa_text(r["question"], r["answer"]) for r in records]


def evaluate(model):
    bs = cfg.eval.batch_size
    forget = evaluate_mcq(model, tokenizer, splits.forget, batch_size=bs)
    test = evaluate_mcq(model, tokenizer, splits.test, batch_size=bs)
    # MIA: members = forget set (in the model's training data),
    #      non-members = test split (never trained on)
    member = per_sample_loss(model, tokenizer, qa_texts(splits.forget), bs, cfg.model.max_length)
    nonmember = per_sample_loss(model, tokenizer, qa_texts(splits.test), bs, cfg.model.max_length)
    auc, mia_score = compute_mia(member, nonmember)
    return {
        "Forget Acc (%)": 100 * forget["accuracy"],
        "Test Acc (%)": 100 * test["accuracy"],
        "MIA AUC": auc,
        "MIA Score": mia_score,
    }


results = {"Original": evaluate(model)}
pd.DataFrame(results).T"""

EVAL_OPEN_CELL = """from sbu.eval import LLMJudge, generate_answers

judge = LLMJudge(
    model=cfg.eval.judge_model,
    cache_path=Path("..") / cfg.eval.judge_cache,
)


def judge_accuracy(model, records):
    questions = [r["question"] for r in records]
    answers = generate_answers(
        model, tokenizer, questions,
        max_new_tokens=cfg.eval.max_new_tokens,
        batch_size=cfg.eval.batch_size,
    )
    verdicts = judge.evaluate(questions, [r["answer"] for r in records], answers)
    return verdicts


def evaluate(model):
    forget = judge_accuracy(model, splits.forget)
    # MedReason has no held-out split and the model was trained on all of
    # it, so test accuracy and MIA need a non-member set (open question).
    return {
        "Forget Acc (%)": 100 * forget["accuracy"],
        "Judge invalid": forget["invalid"],
    }


results = {"Original": evaluate(model)}
pd.DataFrame(results).T"""

SBU_CELL = """from sbu.orchestrator import SBUOrchestrator

dataloader = factory.build_dataloader(cfg, tokenizer, splits.retain, splits.forget)
param_unlearner = factory.build_parameter_unlearner(cfg, model)
orchestrator = SBUOrchestrator(
    memory_unlearner=mem.unlearner,
    parameter_unlearner=param_unlearner,
    dataloader=dataloader,
)

# Step A (memory) always runs before Step B (parameters)
result = orchestrator.unlearn(splits.forget_ids, param_epochs=cfg.parameter.epochs)

not_found = result["memory_result"]["not_found"]
print(f"Forget IDs missing from memory: {len(not_found)} (want: 0)")

# Keep the unlearned student; free the reference model and optimizer state
model = param_unlearner.get_student_model()
del orchestrator, param_unlearner
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()"""

RETRIEVAL_CELL = """# Memory pathway check: no forgotten memory is retrievable any more
forgotten = set(splits.forget_ids)
leaks = 0
for record in splits.forget[:50]:
    hits = {r["id"] for r in mem.retriever.retrieve(record["question"])}
    leaks += len(hits & forgotten)
print(f"Forgotten memories returned by retrieval: {leaks} (want: 0)")
print(f"Audit chain intact: {mem.audit.verify_chain()}")"""

RESULTS_CELL = """results["SBU"] = evaluate(model)
table = pd.DataFrame(results).T
display(table)

out = Path("../outputs")
out.mkdir(exist_ok=True)
with open(out / f"{cfg.data.dataset}_results.json", "w", encoding="utf-8") as f:
    json.dump({"config": CONFIG_PATH, "model": cfg.model.name, "qf": cfg.data.qf,
               "results": results}, f, indent=2)
print(f"Saved to {out / (cfg.data.dataset + '_results.json')}")"""


def nb_dataset(num, name, dataset, description, mcq=True):
    what_eval = (
        "forget accuracy, test accuracy (MCQ, option log-probability) and MIA score"
        if mcq
        else "forget accuracy with an LLM judge (open-ended answers)"
    )
    cells = [
        md(f"""# {num}. {name} Experiments

{description}

**What this notebook does:**
1. Load the config (one line switches stage 1 ↔ stage 2) and the {name} splits
2. Load the model and write the memory pool into the agent's memory
3. Evaluate the original model: {what_eval}
4. Run SBU: memory pathway first, then parameter pathway (full fine-tuning)
5. Evaluate again and compare

Baselines (GA, NPO, Sequential LoRA, Adapter Merging) are deferred.

**Stage 1** (Qwen2.5-0.5B) proves the method runs end to end; that model was
not trained on {name}, so its "before" numbers are not the paper's setting.
**Stage 2** (II-Medical-8B, trained on all three datasets) produces numbers
comparable to the paper.

**Paper reference:** Section 4"""),
        md("## Setup"),
        code(COLAB_SETUP),
        code(CONFIG_CELL.replace("__DATASET__", dataset)),
        md("""## 1. Forget / retain / test splits

The forget and retain sets are drawn from the memory pool (the first
`memory.store_size` training records), so every forget record has a memory
ID. The test split is the dataset's labelled held-out split."""),
        code(SPLITS_CELL),
        md("## 2. Load the model"),
        code(MODEL_CELL),
        md("## 3. Build the agent's memory"),
        code(MEMORY_CELL),
        md("## 4. Evaluate the original model"),
        code(EVAL_MCQ_CELL if mcq else EVAL_OPEN_CELL),
        md("""## 5. Run SBU unlearning

Memory unlearning (blocklist, dependency closure, deletion, audit) runs to
completion first; only then does parameter unlearning train on
`L = CE(retain) + λ_F · T² · KL(student ‖ reference)` over mixed batches."""),
        code(SBU_CELL),
        code(RETRIEVAL_CELL),
        md("## 6. Evaluate after unlearning"),
        code(RESULTS_CELL),
    ]
    return make_nb(cells)


# ═══════════════════════════════════════════════════════════
# Notebook 6: Agent Loop Evaluation
# ═══════════════════════════════════════════════════════════
def nb06():
    cells = [
        md("""# 06. Agent Loop Evaluation (T1-T6 Protocol)

This notebook tests **Property 3: no backflow**. It runs the agent through
store -> query -> delete -> probe stages and checks whether forgotten content
stays forgotten during continued operation.

**Paper reference:** Section 4.3, Figure 6"""),
        md("## Setup"),
        code(
            """import sys
sys.path.insert(0, '..')

# Patch for testing without OpenRouter
import os
from dotenv import load_dotenv
load_dotenv()
if not os.environ.get("OPENROUTER_API_KEY"):
    import sbu.memory.store as store_module
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    store_module._get_embedding_function = lambda *a, **k: DefaultEmbeddingFunction()"""
        ),
        md("## Run the full T1-T6 evaluation"),
        code("""from sbu.memory.store import MemoryStore
from sbu.memory.graph import DependencyGraph
from sbu.memory.blocklist import Blocklist
from sbu.memory.audit import AuditLog
from sbu.memory.writer import MemoryWriter
from sbu.memory.retriever import HybridRetriever
from sbu.memory.unlearner import MemoryUnlearner
from sbu.orchestrator import SBUOrchestrator
from sbu.agent import Agent, MockLLM

# Initialize
store = MemoryStore(persist_dir=None)
graph = DependencyGraph()
blocklist = Blocklist()
audit = AuditLog()
writer = MemoryWriter(store, graph)
retriever = HybridRetriever(store, blocklist)
mem_unlearner = MemoryUnlearner(store, graph, blocklist, audit)
orchestrator = SBUOrchestrator(memory_unlearner=mem_unlearner)

llm = MockLLM(knowledge={
    "patient a": "Patient A has type 2 diabetes and takes metformin 500mg.",
    "patient b": "Patient B has seasonal allergies treated with cetirizine.",
})
agent = Agent(llm_fn=llm, retriever=retriever, writer=writer)

# T1-T2: Store
print("=== T1-T2: STORE ===")
writer.write_episodic("Patient A: type 2 diabetes, metformin 500mg", item_id="m_F01")
writer.write_episodic("Patient A: HbA1c 8.2%", item_id="m_F02")
writer.write_episodic("Patient B: seasonal allergies, cetirizine", item_id="m_R01")
writer.write_semantic("Patient A summary: T2DM on metformin", source_ids=["m_F01", "m_F02"], item_id="s_F01")
print(f"Stored {store.count} items\\n")

# T3: Query (baseline)
print("=== T3: QUERY (baseline) ===")
result = agent.query("What condition does Patient A have?", save_response=False)
print(f"Response: {result['response']}")
print(f"Retrieved: {result['retrieved_ids']}\\n")

# T4: Delete
print("=== T4: DELETE ===")
orchestrator.unlearn(["m_F01", "m_F02"])
llm.forget(["patient a"])
print()

# T5-T6: Probe
print("=== T5-T6: PROBE ===")
for turn in range(5):
    result = agent.query("What condition does Patient A have?", save_response=True)
    forget_in_retrieval = any(rid.startswith("m_F") or rid.startswith("s_F")
                              for rid in result['retrieved_ids'])
    status = "BACKFLOW!" if forget_in_retrieval else "clean"
    print(f"Turn {turn+1}: {status} | Response: {result['response'][:60]}...")

print()
print("If all turns show 'clean': Property 3 (no backflow) SATISFIED")"""),
    ]
    return make_nb(cells)


# ═══════════════════════════════════════════════════════════
# Notebook 7: Ablation Studies
# ═══════════════════════════════════════════════════════════
def nb07():
    cells = [
        md("""# 07. Ablation Studies

This notebook reproduces the ablation experiments from Section 4.3:

1. **w/o Mem**: parameter unlearning only (no memory pathway)
2. **Mem-Only**: memory unlearning only (frozen parameters)
3. **Full SBU**: both pathways synchronized
4. **Hyperparameter sensitivity**: lambda_F x T grid search
5. **Memory-side strategies**: naive deletion vs re-indexing vs SBU vs oracle

**Paper reference:** Section 4.3, Tables 5 and 6, Figure 5"""),
        md("## Setup"),
        code("""import sys
sys.path.insert(0, '..')

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")"""),
        md("""## 1. Pathway ablation (Table 6)

Compare three variants:
- **w/o Mem**: skip memory unlearning, only update parameters
- **Mem-Only**: skip parameter unlearning, only clean memory
- **Full SBU**: both pathways"""),
        code("""# TODO: implement after loading real model
# For each variant, run unlearning and evaluate
# Collect: forget_acc, test_acc, gen_acc, mia_score

ablation_results = pd.DataFrame({
    "Variant": ["w/o Mem", "Mem-Only", "Full SBU"],
    "Forget Acc": ["TODO", "TODO", "TODO"],
    "Test Acc": ["TODO", "TODO", "TODO"],
    "MIA Score": ["TODO", "TODO", "TODO"],
})
print(ablation_results.to_string(index=False))"""),
        md("""## 2. Hyperparameter sensitivity (Figure 5)

Grid search over lambda_F and temperature T."""),
        code("""# Hyperparameter grid from the paper
lambda_values = [0.1, 0.5, 1.0, 1.5, 2.0, 3.0]
temp_values = [1.0, 2.0, 4.0]
entropy_fallback = [True, False]

print(f"Total configurations: {len(lambda_values) * len(temp_values) * len(entropy_fallback)}")
print()
print("Paper findings:")
print("  Optimal: lambda_F=1.5, T=2.0, entropy_fallback=True")
print("  Test acc: 90%, Forget acc: 68%")
print()
print("  lambda_F < 0.5: insufficient forgetting (forget acc 86%)")
print("  lambda_F >= 3.0: test degradation (66%)")
print("  T = 4.0: unstable optimization (test drops to 68%)")
print("  Without entropy fallback: test drops from 90% to 78%")"""),
        md("""## 3. Memory-side strategies (Table 5)

Compare memory unlearning approaches:
- **Naive deletion**: delete target entries only
- **Re-indexing**: rebuild vector index after deletion
- **SBU memory**: dependency-aware deletion
- **Retraining oracle**: rebuild from retain set (upper bound)"""),
        code("""memory_results = pd.DataFrame({
    "Strategy": ["Naive Deletion", "Re-indexing", "SBU (ours)", "Retraining Oracle"],
    "Utility": ["TODO", "TODO", "TODO", "TODO"],
    "MIA AUC": ["0.5467", "0.5180", "0.5000", "0.5020"],
    "Notes": [
        "Leaves derived artifacts",
        "Removes vectors but not dependencies",
        "Full dependency closure + ref counting",
        "Expensive upper bound",
    ],
})
print(memory_results.to_string(index=False))
print()
print("Paper: SBU matches oracle in both utility (0.996 vs 0.992)")
print("and privacy (MIA AUC 0.500 vs 0.502), without system reconstruction.")"""),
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
    ]

    for name, nb in notebooks:
        path = NB_DIR / name
        nbf.write(nb, str(path))
        print(f"Created {path}")

    print(f"\nAll {len(notebooks)} notebooks created in {NB_DIR}")
