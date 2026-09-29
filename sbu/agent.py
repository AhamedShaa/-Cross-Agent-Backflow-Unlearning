"""
Agent — retrieve-generate-write loop.

This is the closed loop that creates the backflow problem:

    User query
        ↓
    Retrieve from memory (r)
        ↓
    Build prompt: system + retrieved context + query
        ↓
    LLM generates response (π_θ)
        ↓
    Write function saves to memory (w)
        ↓
    Wait for next query

The agent accepts a pluggable LLM backend so it works with:
  - A real HuggingFace model (production)
  - A mock LLM (testing)
  - An API-based model (OpenAI, etc.)

Paper reference: Section 3.1
  "An agent A = (π_θ, M, r, w)"
"""

import re

from sbu.memory.retriever import HybridRetriever
from sbu.memory.writer import MemoryWriter


class Agent:
    """
    Memory-augmented LLM agent with retrieve-generate-write loop.
    """

    def __init__(
        self,
        llm_fn,
        retriever: HybridRetriever,
        writer: MemoryWriter,
        system_prompt: str = "You are a helpful medical assistant.",
    ):
        """
        Args:
            llm_fn:        callable(prompt: str) -> str
                           Any function that takes a prompt and returns text.
                           Can be a HuggingFace model, OpenAI API, or mock.
            retriever:     HybridRetriever instance
            writer:        MemoryWriter instance
            system_prompt: prepended to every prompt
        """
        self._llm = llm_fn
        self._retriever = retriever
        self._writer = writer
        self._system_prompt = system_prompt
        self._turn_count = 0

    def query(
        self,
        user_message: str,
        save_response: bool = True,
    ) -> dict:
        """
        Run one turn of the agent loop.

        Steps:
          1. Retrieve relevant memories
          2. Build prompt with retrieved context
          3. Generate response via LLM
          4. Optionally save the exchange to episodic memory

        Args:
            user_message:   the user's input
            save_response:  if True, save the turn to memory (default behavior)

        Returns:
            dict with response, retrieved context, and metadata
        """
        self._turn_count += 1

        # Step 1: Retrieve
        retrieved = self._retriever.retrieve(user_message)
        context_texts = [r["document"] for r in retrieved]
        retrieved_ids = [r["id"] for r in retrieved]

        # Step 2: Build prompt
        context_block = ""
        if context_texts:
            context_block = "Relevant context:\n"
            for i, text in enumerate(context_texts, 1):
                context_block += f"  {i}. {text}\n"
            context_block += "\n"

        prompt = (
            f"{self._system_prompt}\n\n"
            f"{context_block}"
            f"User: {user_message}\n"
            f"Assistant:"
        )

        # Step 3: Generate
        response = self._llm(prompt)

        # Step 4: Write to memory (the step that enables backflow)
        # The turn is derived from the retrieved context, so record it as
        # provenance: forgetting any of those memories must reach this turn.
        memory_id = None
        if save_response:
            turn_text = f"User: {user_message}\nAssistant: {response}"
            memory_id = self._writer.write_episodic(
                turn_text, source_ids=retrieved_ids or None
            )

        return {
            "response": response,
            "retrieved_ids": retrieved_ids,
            "retrieved_texts": context_texts,
            "memory_id": memory_id,
            "turn": self._turn_count,
        }


class MockLLM:
    """
    Mock LLM for testing. Answers by keyword matching on the user's question.

    Two knowledge sources, mirroring the two substrates of an agent:
      - Parametric knowledge (the `knowledge` dict): what the "weights" know.
        `forget()` removes entries, simulating parameter unlearning.
      - In-context recall (`use_context=True`): if the weights no longer know
        a topic but a retrieved memory mentions it, the mock restates that
        memory, as a real LLM would. This is how memory-to-model backflow
        shows up at generation time.

    In production, replace with:
      - HuggingFace: model.generate(tokenizer.encode(prompt))
      - OpenAI: openai.chat.completions.create(...)
    """

    UNKNOWN = "I don't have enough information to answer that question."

    def __init__(
        self, knowledge: dict[str, str] | None = None, use_context: bool = False
    ):
        """
        Args:
            knowledge:   dict mapping keywords to responses.
                         Simulates what a fine-tuned model "knows."
            use_context: answer a forgotten topic from retrieved context
                         when a context item mentions it
        """
        self._knowledge = dict(knowledge or {})
        # All topics the model can recognise, including forgotten ones
        self._topics = list(self._knowledge)
        self._use_context = use_context

    @staticmethod
    def _split_prompt(prompt: str) -> tuple[str, list[str]]:
        """
        Split an Agent prompt into (question, context items).

        The question is the text after the LAST "User:" (retrieved agent
        turns may contain earlier "User:" lines). Prompts without "User:"
        are treated as a bare question.
        """
        idx = prompt.rfind("User:")
        if idx == -1:
            return prompt, []
        question = prompt[idx + len("User:") :].split("Assistant:")[0]

        head = prompt[:idx]
        marker = "Relevant context:\n"
        context: list[str] = []
        if marker in head:
            block = "\n" + head.split(marker, 1)[1]
            context = [
                item.strip() for item in re.split(r"\n  \d+\. ", block) if item.strip()
            ]
        return question, context

    def __call__(self, prompt: str) -> str:
        """Generate a response for the user's question."""
        question, context = self._split_prompt(prompt)
        question = question.lower()

        for topic in self._topics:
            if topic.lower() not in question:
                continue
            # 1. Parametric knowledge
            if topic in self._knowledge:
                return self._knowledge[topic]
            # 2. In-context recall from retrieved memories
            if self._use_context:
                for item in context:
                    if topic.lower() in item.lower():
                        return f"According to my notes: {item}"
            break

        return self.UNKNOWN

    def forget(self, keywords: list[str]) -> None:
        """
        Simulate parameter unlearning by removing knowledge.
        In reality, this would be the KL-to-random training loop.
        """
        for kw in keywords:
            self._knowledge.pop(kw, None)

    def knows(self, keyword: str) -> bool:
        """Whether the parametric knowledge still contains `keyword`."""
        return keyword in self._knowledge
