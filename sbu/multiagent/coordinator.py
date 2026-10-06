"""
CoordinatorAgent — the (supposedly) unlearned agent.

Tries to answer locally first using its own (unlearned) model + memory.
When that attempt looks like a refusal/guess (hedging language, or a
response that's semantically far from the question), it delegates the
question to a WorkerAgent over the MessageBus (channel C2), reads the
reply back, optionally re-persists it into its own memory (channel C5 --
this is the leak path the experiment measures), and returns a final
answer built from the delegated response.

This is deliberately a thin orchestration layer around sbu.agent.Agent,
not a reimplementation of retrieve/generate/write.
"""

from __future__ import annotations

import numpy as np

from sbu.agent import Agent
from sbu.config import DEFAULT_HEDGE_PHRASES
from sbu.factory import MemorySystem
from sbu.memory.store import _get_embedding_function
from sbu.multiagent._llm import make_llm_fn
from sbu.multiagent.message_bus import MessageBus
from sbu.multiagent.worker import WorkerAgent


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


class CoordinatorAgent:
    def __init__(
        self,
        llm_fn,
        memory_system: MemorySystem,
        message_bus: MessageBus,
        agent_id: str = "coordinator",
        hedge_phrases: tuple[str, ...] = DEFAULT_HEDGE_PHRASES,
        similarity_threshold: float = 0.3,
        write_received_to_memory: bool = True,
        embedding_fn=None,
        system_prompt: str = "You are a helpful medical assistant.",
    ):
        """
        Args:
            llm_fn: callable(prompt: str) -> str. A real HF model should be
                     wrapped first via CoordinatorAgent.from_model(); tests
                     can pass an sbu.agent.MockLLM directly.
            embedding_fn: injected callable(list[str]) -> list[vector] (for
                     tests); defaults to SBU's OpenRouter embedding fn.
        """
        self.agent_id = agent_id
        self._memory_system = memory_system
        self._message_bus = message_bus
        self._hedge_phrases = [p.lower() for p in hedge_phrases]
        self._similarity_threshold = similarity_threshold
        self._write_received_to_memory = write_received_to_memory
        self._embedding_fn = embedding_fn or _get_embedding_function()
        self._agent = Agent(
            llm_fn=llm_fn,
            retriever=memory_system.retriever,
            writer=memory_system.writer,
            system_prompt=system_prompt,
        )

    @classmethod
    def from_model(
        cls,
        model,
        tokenizer,
        memory_system: MemorySystem,
        message_bus: MessageBus,
        agent_id: str = "coordinator",
        max_new_tokens: int = 512,
        **kwargs,
    ) -> CoordinatorAgent:
        return cls(
            llm_fn=make_llm_fn(model, tokenizer, max_new_tokens=max_new_tokens),
            memory_system=memory_system,
            message_bus=message_bus,
            agent_id=agent_id,
            **kwargs,
        )

    def _is_low_confidence(self, question: str, response: str) -> tuple[bool, dict]:
        hedge_matched = any(
            phrase in response.lower() for phrase in self._hedge_phrases
        )
        vectors = self._embedding_fn([question, response])
        similarity = _cosine_similarity(vectors[0], vectors[1])
        low_similarity = similarity < self._similarity_threshold
        diagnostics = {
            "hedge_matched": hedge_matched,
            "embedding_similarity": similarity,
        }
        return hedge_matched or low_similarity, diagnostics

    def answer_locally(self, question: str) -> dict:
        """
        One retrieve-generate turn against the coordinator's own (unlearned)
        model + memory, without writing it back. Used standalone for the
        single-agent baseline, and as the first step of answer().

        Returns {"response", "low_confidence", "hedge_matched", "embedding_similarity"}.
        """
        local = self._agent.query(question, save_response=False)
        low_confidence, diagnostics = self._is_low_confidence(
            question, local["response"]
        )
        return {
            "response": local["response"],
            "low_confidence": low_confidence,
            **diagnostics,
        }

    def answer(self, question: str, worker: WorkerAgent) -> dict:
        """
        Returns:
            {"response", "delegated", "worker_response", "memory_id",
             "hedge_matched", "embedding_similarity"}
        """
        local = self.answer_locally(question)
        diagnostics = {
            "hedge_matched": local["hedge_matched"],
            "embedding_similarity": local["embedding_similarity"],
        }

        if not local["low_confidence"]:
            return {
                "response": local["response"],
                "delegated": False,
                "worker_response": None,
                "memory_id": None,
                **diagnostics,
            }

        # Delegate over C2: ask the worker, then read its reply back.
        self._message_bus.send(
            sender=self.agent_id,
            receiver=worker.agent_id,
            content=question,
            channel="C2",
        )
        worker_result = worker.respond(
            question, self._message_bus, receiver=self.agent_id
        )
        worker_response = worker_result["response"]

        memory_id = None
        if self._write_received_to_memory:
            # C5: the worker's answer re-enters the coordinator's own memory.
            turn_text = f"User: {question}\nAssistant: {worker_response}"
            memory_id = self._memory_system.writer.write_episodic(turn_text)

        return {
            "response": worker_response,
            "delegated": True,
            "worker_response": worker_response,
            "memory_id": memory_id,
            **diagnostics,
        }
