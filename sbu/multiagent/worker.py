"""
WorkerAgent — the non-unlearned agent the Coordinator delegates to.

Wraps the BASE model (never unlearned) and a clean memory store (still
holds every fact). from_model() takes the Coordinator's unlearned peft model
and generates with its LoRA adapters disabled, so both agents share one copy
of the base weights. Composes an sbu.agent.Agent for its own retrieve-
generate-write loop rather than reimplementing it -- Agent.query() already
is that loop, tested in tests/test_agent.py.
"""

from __future__ import annotations

from sbu.agent import Agent
from sbu.factory import MemorySystem
from sbu.multiagent._llm import make_llm_fn
from sbu.multiagent.message_bus import MessageBus


class WorkerAgent:
    def __init__(
        self,
        llm_fn,
        memory_system: MemorySystem,
        agent_id: str = "worker",
        system_prompt: str = "You are a helpful medical assistant.",
    ):
        """
        Args:
            llm_fn: callable(prompt: str) -> str. A real peft model should be
                     wrapped first via WorkerAgent.from_model(); tests can
                     pass an sbu.agent.MockLLM directly.
        """
        self.agent_id = agent_id
        self._memory_system = memory_system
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
        agent_id: str = "worker",
        system_prompt: str = "You are a helpful medical assistant.",
        max_new_tokens: int = 512,
    ) -> WorkerAgent:
        return cls(
            llm_fn=make_llm_fn(
                model, tokenizer, max_new_tokens=max_new_tokens, base_only=True
            ),
            memory_system=memory_system,
            agent_id=agent_id,
            system_prompt=system_prompt,
        )

    def respond(
        self, question: str, message_bus: MessageBus, receiver: str = "coordinator"
    ) -> dict:
        """Retrieve + generate locally, then send the answer back over the bus."""
        result = self._agent.query(question)
        message_bus.send(
            sender=self.agent_id,
            receiver=receiver,
            content=result["response"],
            channel="C2",
        )
        return result
