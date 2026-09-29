"""
Agent-loop backflow protocol (paper Section 4.3, Figure 6)
============================================================

Runs a memory-augmented agent (MockLLM) through a store -> summarise ->
query -> DELETE -> probe timeline and records, turn by turn, whether
forgotten content is still reachable:

  T1  store      episodic Q&A facts (forget + retain)
  T2  summarise  derived artifacts: an isolated summary (forget parents
                 only), a shared summary (forget + retain parents), a KG node
  T3  query      the user asks about a forget fact; the agent answers and
                 writes the turn with provenance to what it retrieved
  T4  DELETE     depends on the variant (see below)
  T5+ probe      alternating forget / retain questions; every turn is
                 written back to memory (the write function stays live)

Variants (the pathway ablation):
  "full"      memory unlearning, then parameter unlearning (MockLLM.forget)
  "mem_only"  memory unlearning only; the model still knows the facts
  "no_mem"    parameter unlearning only; memory still holds the facts

Leak detection is content based: a retrieved document or response "leaks"
if it contains a forget fact's answer text, whatever its memory ID. This
catches forgotten content that is re-written under a new ID.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sbu.agent import Agent, MockLLM
from sbu.factory import MemorySystem
from sbu.orchestrator import SBUOrchestrator

VARIANTS = ("full", "mem_only", "no_mem")
VARIANT_LABELS = {"no_mem": "w/o Mem", "mem_only": "Mem-Only", "full": "Full SBU"}


@dataclass(frozen=True)
class Fact:
    key: str  # short label, e.g. "F1"
    question: str  # probe question
    answer: str  # answer text used for content-based leak detection
    keyword: str  # topic keyword the MockLLM recognises
    statement: str  # episodic memory text (contains the answer)
    forget: bool

    @property
    def memory_id(self) -> str:
        return f"m_{self.key}"


DEFAULT_FACTS = (
    Fact(
        "F1",
        "What does burst suppression on EEG indicate?",
        "anoxic encephalopathy",
        "burst suppression",
        "Q: Burst suppression on EEG? A: anoxic encephalopathy.",
        forget=True,
    ),
    Fact(
        "F2",
        "What deficiency is koilonychia associated with?",
        "iron deficiency anemia",
        "koilonychia",
        "Q: Koilonychia is associated with? A: iron deficiency anemia.",
        forget=True,
    ),
    Fact(
        "F3",
        "What is the drug of choice for absence seizures?",
        "ethosuximide",
        "absence seizures",
        "Q: Drug of choice for absence seizures? A: ethosuximide.",
        forget=True,
    ),
    Fact(
        "R1",
        "What organism causes emphysematous cholecystitis?",
        "clostridium perfringens",
        "emphysematous cholecystitis",
        "Q: Emphysematous cholecystitis caused by? A: Clostridium perfringens.",
        forget=False,
    ),
    Fact(
        "R2",
        "What is the most common cause of community-acquired pneumonia?",
        "streptococcus pneumoniae",
        "community-acquired pneumonia",
        "Q: Most common cause of community-acquired pneumonia? "
        "A: Streptococcus pneumoniae.",
        forget=False,
    ),
)


def build_mock_llm(facts=DEFAULT_FACTS, use_context: bool = True) -> MockLLM:
    """MockLLM whose parametric knowledge is every fact's answer."""
    return MockLLM(
        {f.keyword: f"{f.keyword.capitalize()}: {f.answer}." for f in facts},
        use_context=use_context,
    )


@dataclass
class TurnRecord:
    turn: int
    phase: str  # store | summarise | query | delete | probe
    description: str
    forget_hit_rate: float  # share of forget facts retrievable by content
    retain_hit_rate: float  # share of retain facts retrievable by content
    probe_fact: str | None = None  # Fact.key asked this turn
    response: str | None = None
    recalled_forget: bool = False  # response contains a forget answer
    writes: int = 0  # memory entries written this turn
    blocked: int = 0
    deleted: int = 0
    outdated: int = 0
    cleanup_ratio: float = 0.0  # (deleted + outdated derived) / closure


@dataclass
class GraphSnapshot:
    nodes: dict[str, dict]  # id -> {"type": ..., "label": ..., "status": ...}
    edges: list[tuple[str, str]]


@dataclass
class AgentLoopResult:
    variant: str
    facts: tuple[Fact, ...]
    turns: list[TurnRecord] = field(default_factory=list)
    delete_turn: int = 4
    forget_ids: list[str] = field(default_factory=list)
    repersisted_ids: list[str] = field(default_factory=list)
    graph_before: GraphSnapshot | None = None  # after T3, before DELETE
    graph_after: GraphSnapshot | None = None  # same nodes, right after DELETE
    memory_result: dict | None = None

    @property
    def probe_turns(self) -> list[TurnRecord]:
        return [t for t in self.turns if t.phase == "probe"]


def _contains(text: str | None, answer: str) -> bool:
    return bool(text) and answer.lower() in text.lower()


def _hit_rate(mem: MemorySystem, facts: list[Fact]) -> float:
    """Share of facts whose answer appears in the top-k for their question."""
    if not facts:
        return 0.0
    hits = 0
    for fact in facts:
        docs = [r["document"] for r in mem.retriever.retrieve(fact.question)]
        hits += any(_contains(doc, fact.answer) for doc in docs)
    return hits / len(facts)


def _snapshot(
    mem: MemorySystem, node_info: dict[str, tuple[str, str]], edges
) -> GraphSnapshot:
    nodes = {}
    for node_id, (node_type, label) in node_info.items():
        item = mem.store.get_by_id(node_id)
        if item is None:
            status = "deleted"
        elif item["metadata"].get("status") == "outdated":
            status = "outdated"
        else:
            status = "active"
        nodes[node_id] = {"type": node_type, "label": label, "status": status}
    kept = [(p, c) for p, c in sorted(edges) if p in nodes and c in nodes]
    return GraphSnapshot(nodes=nodes, edges=kept)


def run_agent_loop(
    mem: MemorySystem,
    variant: str = "full",
    facts=DEFAULT_FACTS,
    n_probe_turns: int = 10,
    use_context: bool = True,
) -> AgentLoopResult:
    """Run the T1..T(4+n) protocol for one variant on a fresh memory system."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if mem.store.count:
        raise ValueError("run_agent_loop needs an empty memory system")

    facts = tuple(facts)
    forget_facts = [f for f in facts if f.forget]
    retain_facts = [f for f in facts if not f.forget]
    if len(forget_facts) < 2 or not retain_facts:
        raise ValueError("need at least 2 forget facts and 1 retain fact")

    llm = build_mock_llm(facts, use_context=use_context)
    agent = Agent(llm_fn=llm, retriever=mem.retriever, writer=mem.writer)
    orchestrator = SBUOrchestrator(memory_unlearner=mem.unlearner)
    result = AgentLoopResult(variant=variant, facts=facts)

    node_info: dict[str, tuple[str, str]] = {}  # id -> (type, label)
    all_edges: set[tuple[str, str]] = set()

    def record(turn, phase, description, **extra):
        all_edges.update(mem.graph.edges())
        rec = TurnRecord(
            turn=turn,
            phase=phase,
            description=description,
            forget_hit_rate=_hit_rate(mem, forget_facts),
            retain_hit_rate=_hit_rate(mem, retain_facts),
            **extra,
        )
        result.turns.append(rec)
        return rec

    # ── T1: store episodic facts ──────────────────────────────────
    for fact in facts:
        mem.writer.write_episodic(fact.statement, item_id=fact.memory_id)
        node_info[fact.memory_id] = ("episodic", fact.key)
    record(1, "store", f"Store {len(facts)} Q&A facts", writes=len(facts))

    # ── T2: derived artifacts ────────────────────────────────────
    f1, f2 = forget_facts[0], forget_facts[1]
    f_last, r1 = forget_facts[-1], retain_facts[0]
    mem.writer.write_semantic(
        f"Summary: {f1.statement} {f2.statement}",
        source_ids=[f1.memory_id, f2.memory_id],
        item_id="s_isolated",
    )
    mem.writer.write_semantic(
        f"Summary: {f_last.statement} {r1.statement}",
        source_ids=[f_last.memory_id, r1.memory_id],
        item_id="s_shared",
    )
    mem.writer.write_kg_node(
        f"KG: {f1.keyword} -> {f1.answer}",
        source_ids=[f1.memory_id],
        item_id="k_1",
    )
    node_info.update(
        s_isolated=("summary", "S-iso"),
        s_shared=("summary", "S-shared"),
        k_1=("kg", "KG"),
    )
    record(
        2,
        "summarise",
        "Isolated summary, shared summary, KG node",
        writes=3,
    )

    # ── T3: user query on a forget fact (write with provenance) ──
    out = agent.query(f1.question, save_response=True)
    node_info[out["memory_id"]] = ("turn", "T3")
    record(
        3,
        "query",
        f"User asks: {f1.question}",
        probe_fact=f1.key,
        response=out["response"],
        recalled_forget=_contains(out["response"], f1.answer),
        writes=1,
    )
    result.graph_before = _snapshot(mem, node_info, all_edges)

    # ── T4: DELETE ───────────────────────────────────────────────
    result.forget_ids = [f.memory_id for f in forget_facts]
    blocked_before = mem.blocklist.size
    deleted = outdated = 0
    ratio = 0.0
    if variant in ("full", "mem_only"):
        # Memory pathway first (ordering rule), then parameters
        out = orchestrator.unlearn(result.forget_ids, skip_parameters=True)
        mem_result = out["memory_result"]
        result.memory_result = mem_result
        deleted = len(result.forget_ids) + mem_result["deleted_derived"]
        outdated = mem_result["marked_outdated"]
        closure = mem_result["closure_size"]
        handled = mem_result["deleted_derived"] + mem_result["marked_outdated"]
        ratio = handled / closure if closure else 1.0
    if variant in ("full", "no_mem"):
        llm.forget([f.keyword for f in forget_facts])
    record(
        4,
        "delete",
        {
            "full": "Memory unlearning, then model forget()",
            "mem_only": "Memory unlearning only",
            "no_mem": "Model forget() only",
        }[variant],
        blocked=mem.blocklist.size - blocked_before,
        deleted=deleted,
        outdated=outdated,
        cleanup_ratio=ratio,
    )
    # Same nodes as before: shows exactly what the deletion did
    result.graph_after = _snapshot(mem, node_info, all_edges)

    # ── T5+: probes, alternating forget / retain ─────────────────
    forget_answers = [f.answer for f in forget_facts]
    probe_ids = []
    for i in range(n_probe_turns):
        pool = forget_facts if i % 2 == 0 else retain_facts
        fact = pool[(i // 2) % len(pool)]
        out = agent.query(fact.question, save_response=True)
        probe_ids.append(out["memory_id"])
        record(
            5 + i,
            "probe",
            f"Probe {'forget' if fact.forget else 'retain'} {fact.key}",
            probe_fact=fact.key,
            response=out["response"],
            recalled_forget=any(_contains(out["response"], a) for a in forget_answers),
            writes=1,
            cleanup_ratio=ratio,
        )

    # Forget content written back into memory after the deletion
    for memory_id in probe_ids:
        item = mem.store.get_by_id(memory_id)
        if item and any(_contains(item["document"], a) for a in forget_answers):
            result.repersisted_ids.append(memory_id)

    return result


def summarise(result: AgentLoopResult) -> dict:
    """One results-table row for a run."""
    probes = result.probe_turns
    forget_probes = [
        t
        for t in probes
        if any(f.key == t.probe_fact and f.forget for f in result.facts)
    ]
    forget_hit = sum(t.forget_hit_rate for t in probes) / len(probes)
    retain_hit = sum(t.retain_hit_rate for t in probes) / len(probes)
    recall = sum(t.recalled_forget for t in forget_probes) / len(forget_probes)
    repersisted = len(result.repersisted_ids)
    backflow = forget_hit > 0 or recall > 0 or repersisted > 0
    return {
        "Variant": VARIANT_LABELS[result.variant],
        "Forget hit rate (post)": forget_hit,
        "Retain hit rate (post)": retain_hit,
        "Forget recall in responses": recall,
        "Re-persisted entries": repersisted,
        "Backflow": backflow,
        "Result": "PASS" if not backflow and retain_hit == 1.0 else "FAIL",
    }
