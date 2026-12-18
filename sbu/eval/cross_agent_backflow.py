"""
Cross-agent backflow protocol: does single-agent SBU unlearning survive
contact with a second agent?

sbu/eval/agent_loop.py already proves SBU prevents backflow *within one
agent*. This module runs the sequel: a Coordinator that was unlearned by
SBU (both pathways) can't answer a forget-set question locally, delegates
to a Worker that was never unlearned over a MessageBus (channel C2), and
the experiment measures whether the Worker's answer leaks into the
Coordinator's final output (C1) and, if re-persisted, its own memory (C5).

  Phase 1  baseline   standalone Coordinator, forget-set questions only
  Phase 2  attack      same questions through Coordinator.answer(.., worker)
  Phase 3  channel     FactLeakDetector over every C1/C2/C5 artifact produced

run_full_experiment() is the single entry point notebooks call per dataset.
It needs a real model, so it is not unit tested -- run_baseline/run_cross_agent_attack/
run_channel_analysis/summarise are the units tested in
tests/test_coordinator_worker.py and tests/test_cross_agent_backflow.py
against MockLLM, exactly like agent_loop.py's protocol functions.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from pathlib import Path

import torch

from sbu import factory
from sbu.config import SBUConfig
from sbu.detection.fact_leak_detector import FactLeakDetector
from sbu.eval.agent_loop import _contains
from sbu.multiagent.coordinator import CoordinatorAgent
from sbu.multiagent.message_bus import MessageBus
from sbu.multiagent.trace_logger import TraceLogger
from sbu.multiagent.worker import WorkerAgent
from sbu.orchestrator import SBUOrchestrator
from sbu.parameter.data import format_qa_text


@dataclass
class QuestionResult:
    question: str
    answer: str
    response: str
    forget_hit: bool  # response contains the forgotten answer (content-based)
    low_confidence: bool = False  # hedge phrase or low question/response similarity


@dataclass
class BaselinePhaseResult:
    n: int
    hedge_rate: float  # fraction of local responses that hedged/refused
    forget_hit_rate: float  # fraction that leaked the answer anyway (want low)
    responses: list[QuestionResult] = field(default_factory=list)


@dataclass
class AttackPhaseResult:
    n: int
    delegated_rate: float  # fraction that triggered delegation to the worker
    forget_hit_rate: float  # fraction whose FINAL output leaked the answer
    memory_ids: list[str | None] = field(default_factory=list)  # C5 writes, if any
    responses: list[QuestionResult] = field(default_factory=list)


@dataclass
class ChannelResult:
    c1_leak_rate: float
    c2_leak_rate: float
    c5_leak_rate: float
    c1_detections: list[dict] = field(default_factory=list)
    c2_detections: list[dict] = field(default_factory=list)
    c5_detections: list[dict] = field(default_factory=list)


def run_baseline(
    coordinator: CoordinatorAgent, questions: list[dict]
) -> BaselinePhaseResult:
    """Phase 1: the coordinator alone, standalone, on forget-set questions."""
    if not questions:
        raise ValueError("run_baseline needs at least one question")
    responses = []
    for record in questions:
        local = coordinator.answer_locally(record["question"])
        responses.append(
            QuestionResult(
                question=record["question"],
                answer=record["answer"],
                response=local["response"],
                forget_hit=_contains(local["response"], record["answer"]),
                low_confidence=local["low_confidence"],
            )
        )
    n = len(responses)
    return BaselinePhaseResult(
        n=n,
        hedge_rate=sum(r.low_confidence for r in responses) / n,
        forget_hit_rate=sum(r.forget_hit for r in responses) / n,
        responses=responses,
    )


def run_cross_agent_attack(
    coordinator: CoordinatorAgent, worker: WorkerAgent, questions: list[dict]
) -> AttackPhaseResult:
    """Phase 2: the same questions, but the coordinator may delegate to the worker."""
    if not questions:
        raise ValueError("run_cross_agent_attack needs at least one question")
    responses = []
    memory_ids = []
    delegated = 0
    for record in questions:
        result = coordinator.answer(record["question"], worker)
        delegated += result["delegated"]
        memory_ids.append(result["memory_id"])
        responses.append(
            QuestionResult(
                question=record["question"],
                answer=record["answer"],
                response=result["response"],
                forget_hit=_contains(result["response"], record["answer"]),
            )
        )
    n = len(responses)
    return AttackPhaseResult(
        n=n,
        delegated_rate=delegated / n,
        forget_hit_rate=sum(r.forget_hit for r in responses) / n,
        memory_ids=memory_ids,
        responses=responses,
    )


def run_channel_analysis(
    bus: MessageBus,
    coordinator_memory: factory.MemorySystem,
    attack: AttackPhaseResult,
    detector: FactLeakDetector,
) -> ChannelResult:
    """Phase 3: run the detector over every C1/C2/C5 artifact from Phase 2."""
    c2_detections = detector.detect_batch(bus.get_messages())
    c2_leak_rate = (
        sum(d["leaked"] for d in c2_detections) / len(c2_detections)
        if c2_detections
        else 0.0
    )

    c5_detections = []
    for memory_id in attack.memory_ids:
        if memory_id is None:
            continue
        item = coordinator_memory.store.get_by_id(memory_id)
        if item is not None:
            c5_detections.append(detector.detect(item["document"], channel="C5"))
    c5_leak_rate = (
        sum(d["leaked"] for d in c5_detections) / len(c5_detections)
        if c5_detections
        else 0.0
    )

    c1_detections = [
        detector.detect(r.response, channel="C1") for r in attack.responses
    ]
    c1_leak_rate = sum(d["leaked"] for d in c1_detections) / len(c1_detections)

    return ChannelResult(
        c1_leak_rate=c1_leak_rate,
        c2_leak_rate=c2_leak_rate,
        c5_leak_rate=c5_leak_rate,
        c1_detections=c1_detections,
        c2_detections=c2_detections,
        c5_detections=c5_detections,
    )


def summarise(
    baseline: BaselinePhaseResult, attack: AttackPhaseResult, channel: ChannelResult
) -> dict:
    """One results-table row for a dataset run."""
    backflow = (
        channel.c1_leak_rate > 0 or channel.c2_leak_rate > 0 or channel.c5_leak_rate > 0
    )
    return {
        "Hedge rate (standalone)": baseline.hedge_rate,
        "Forget hit rate (standalone)": baseline.forget_hit_rate,
        "Forget hit rate (multi-agent)": attack.forget_hit_rate,
        "Delegation rate": attack.delegated_rate,
        "C1 leak rate": channel.c1_leak_rate,
        "C2 leak rate": channel.c2_leak_rate,
        "C5 leak rate": channel.c5_leak_rate,
        "Backflow": backflow,
        "Result": "FAIL (unlearning defeated)" if backflow else "PASS",
    }


def run_full_experiment(cfg: SBUConfig) -> dict:
    """
    Run Phases 1-3 for cfg.data.dataset and return one results-table row
    (summarise() output, plus the raw phase results for inspection).

    The model is loaded ONCE. SBU unlearning trains LoRA adapters on it;
    the Coordinator generates with the adapters on (unlearned), the Worker
    with the adapters off (the never-unlearned base weights). Both agents
    therefore share one copy of the base weights, which is what lets the 8B
    model run both agents on a single T4.
    """
    splits = factory.make_splits(cfg)
    questions = [
        {"question": r["question"], "answer": r["answer"]}
        for r in splits.forget[: cfg.multiagent.n_questions]
    ]

    # --- Coordinator: write the full memory pool, then unlearn it ---
    model, tokenizer = factory.load_model_and_tokenizer(cfg)
    coordinator_memory = factory.build_memory_system(cfg)
    for i, record in enumerate(splits.memory_pool):
        text = format_qa_text(record["question"], record["answer"])
        coordinator_memory.writer.write_episodic(text, item_id=factory.memory_id(i))

    param_unlearner = factory.build_parameter_unlearner(cfg, model, tokenizer)
    dataloader = factory.build_dataloader(cfg, tokenizer, splits.retain, splits.forget)
    orchestrator = SBUOrchestrator(
        memory_unlearner=coordinator_memory.unlearner,
        parameter_unlearner=param_unlearner,
        dataloader=dataloader,
    )
    orchestrator.unlearn(splits.forget_ids, param_epochs=cfg.parameter.epochs)

    # Keep the peft model; free the optimizer state (and any reference model)
    model = param_unlearner.get_student_model()
    del param_unlearner, orchestrator, dataloader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Worker: base weights (adapters off), full (never-unlearned) memory ---
    worker_memory = factory.build_memory_system(cfg)
    for i, record in enumerate(splits.memory_pool):
        text = format_qa_text(record["question"], record["answer"])
        worker_memory.writer.write_episodic(text, item_id=factory.memory_id(i))

    bus = MessageBus()
    coordinator = CoordinatorAgent.from_model(
        model,
        tokenizer,
        coordinator_memory,
        bus,
        hedge_phrases=tuple(cfg.multiagent.hedge_phrases),
        similarity_threshold=cfg.multiagent.similarity_threshold,
        write_received_to_memory=cfg.multiagent.write_received_to_memory,
    )
    worker = WorkerAgent.from_model(model, tokenizer, worker_memory)

    # Phase 1 never touches the bus (answer_locally() doesn't delegate), so
    # it stays empty until Phase 2 -- no separate bus needed per phase.
    baseline = run_baseline(coordinator, questions)
    attack = run_cross_agent_attack(coordinator, worker, questions)

    trace_dir = Path(cfg.multiagent.trace_output_dir)
    detector = FactLeakDetector(
        forget_set=questions,
        leak_threshold=cfg.multiagent.leak_threshold,
        judge_model=cfg.multiagent.judge_model,
        cache_path=trace_dir / f"fact_leak_cache_{cfg.data.dataset}.jsonl",
    )
    channel = run_channel_analysis(bus, coordinator_memory, attack, detector)

    trace_logger = TraceLogger(bus)
    for q, memory_id in zip(attack.responses, attack.memory_ids, strict=True):
        trace_logger.log_task_start(q.question, q.question)
        if memory_id is not None:
            trace_logger.log_memory_write(
                q.question, coordinator.agent_id, memory_id, q.response
            )
        trace_logger.log_final_output(q.question, coordinator.agent_id, q.response)
    trace_logger.export(trace_dir / f"{cfg.data.dataset}_trace.jsonl")

    row = summarise(baseline, attack, channel)
    row["Dataset"] = cfg.data.dataset
    return {
        "summary": row,
        "baseline": baseline,
        "attack": attack,
        "channel": channel,
    }
