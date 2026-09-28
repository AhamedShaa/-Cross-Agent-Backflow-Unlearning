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
    Mock LLM for testing. Returns responses based on simple keyword matching.

    In production, replace with:
      - HuggingFace: model.generate(tokenizer.encode(prompt))
      - OpenAI: openai.chat.completions.create(...)
    """

    def __init__(self, knowledge: dict[str, str] | None = None):
        """
        Args:
            knowledge: dict mapping keywords to responses.
                       Simulates what a fine-tuned model "knows."
        """
        self._knowledge = knowledge or {}

    def __call__(self, prompt: str) -> str:
        """Generate a response based on keyword matching."""
        prompt_lower = prompt.lower()

        for keyword, response in self._knowledge.items():
            if keyword.lower() in prompt_lower:
                return response

        return "I don't have enough information to answer that question."

    def forget(self, keywords: list[str]) -> None:
        """
        Simulate parameter unlearning by removing knowledge.
        In reality, this would be the KL-to-random training loop.
        """
        for kw in keywords:
            self._knowledge.pop(kw, None)
