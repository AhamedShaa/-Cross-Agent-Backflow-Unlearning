"""
SBU Orchestrator — Synchronized Backflow Unlearning
====================================================

This is the top-level coordinator that ties memory and parameter
pathways together. It enforces the ONE rule that makes the whole
system correct:

    MEMORY CLEANUP FIRST, THEN PARAMETER UPDATE.

Why this order is a correctness requirement (not a preference):
  If parameter training runs while memory is still dirty,
  the retriever can inject forget content into the training context.
  Gradients computed against dirty context push the model to RETAIN
  the content being erased. Memory-first is the only safe sequence.

The orchestrator also handles:
  - Incremental deletion (new requests on top of previous ones)
  - Skipping parameter pathway when LLM was not fine-tuned
  - Logging the full unlearning operation

Paper reference: Section 3.2.3 (Unified Optimization), Algorithm 1
"""

from sbu.memory.unlearner import MemoryUnlearner


class SBUOrchestrator:
    """
    Top-level unlearning coordinator.

    Usage:
        orchestrator = SBUOrchestrator(memory_components, param_unlearner)
        result = orchestrator.unlearn(forget_ids, ...)
    """

    def __init__(
        self,
        memory_unlearner: MemoryUnlearner,
        parameter_unlearner=None,  # None = skip parameter pathway
        dataloader=None,  # DataLoader for parameter training
    ):
        """
        Args:
            memory_unlearner:    the memory pathway (always required)
            parameter_unlearner: the parameter pathway (optional)
                                 Skip when LLM was not fine-tuned on forget data.
            dataloader:          DataLoader for parameter training batches

        Note: the dataloader is fixed at construction and is NOT derived
        from the forget_ids passed to unlearn(). The caller is responsible
        for building its forget split from the same records.
        """
        self._mem_unlearner = memory_unlearner
        self._param_unlearner = parameter_unlearner
        self._dataloader = dataloader

    def unlearn(
        self,
        forget_ids: list[str],
        param_epochs: int = 3,
        skip_parameters: bool = False,
        skip_memory: bool = False,
    ) -> dict:
        """
        Execute the full SBU unlearning protocol.

        Algorithm 1:
          Step A: Memory unlearning (runs to completion)
          Step B: Parameter unlearning (runs on clean retrieval context)

        Args:
            forget_ids:      raw episodic memory IDs to forget
            param_epochs:    training epochs for parameter pathway
            skip_parameters: if True, only run memory pathway
                            (use when LLM was not fine-tuned on forget data)
            skip_memory:     if True, only run the parameter pathway: the
                            paper's "w/o Mem" ablation (Table 6;
                            docs/decisions.md, D25), on the full memory

        Returns:
            dict with results from both pathways
        """
        result = {
            "forget_ids": forget_ids,
            "memory_result": None,
            "parameter_result": None,
            "parameter_skipped": False,
        }

        # ═══════════════════════════════════════════════════════
        # STEP A: MEMORY UNLEARNING (always runs first)
        # ═══════════════════════════════════════════════════════
        #
        # After this completes:
        #   - Blocklist prevents retrieval of forget content
        #   - Dependency closure is pruned
        #   - Vector index is clean
        #   - Audit log records the operation
        #
        # The retrieval context is now SAFE for parameter training.

        if skip_memory:
            print("[SBU] Step A: Memory Unlearning — SKIPPED (w/o Mem)")
        else:
            print("[SBU] Step A: Memory Unlearning")
            mem_result = self._mem_unlearner.unlearn(forget_ids)
            result["memory_result"] = mem_result

            print(f"  Blocked {len(forget_ids)} IDs")
            print(f"  Closure: {mem_result['closure_size']} derived nodes")
            print(f"  Deleted: {mem_result['deleted_derived']} derived nodes")
            print(f"  Outdated: {mem_result['marked_outdated']} shared nodes")
            print(f"  Blocklist size: {mem_result['blocklist_size']}")
            print("[SBU] Memory pathway complete.\n")

        # ═══════════════════════════════════════════════════════
        # STEP B: PARAMETER UNLEARNING (runs on clean context)
        # ═══════════════════════════════════════════════════════
        #
        # This step is optional. Skip when:
        #   - LLM was not fine-tuned on the forget data
        #   - Using an off-the-shelf model (GPT-4, Claude, etc.)
        #
        # When it runs:
        #   - Mixed-batch training: CE on retain + KL-to-random on forget
        #   - Reference model is frozen random initialization
        #   - Retrieval context is already clean (Step A completed)

        if skip_parameters:
            print("[SBU] Step B: Parameter Unlearning — SKIPPED")
            print("  (LLM was not fine-tuned on forget data)")
            result["parameter_skipped"] = True

        elif self._param_unlearner is None or self._dataloader is None:
            print("[SBU] Step B: Parameter Unlearning — SKIPPED")
            print("  (No parameter unlearner or dataloader provided)")
            result["parameter_skipped"] = True

        else:
            print(f"[SBU] Step B: Parameter Unlearning ({param_epochs} epochs)")
            history = self._param_unlearner.unlearn(
                self._dataloader, epochs=param_epochs
            )
            result["parameter_result"] = {
                "epochs": param_epochs,
                "final_loss": history[-1]["total"] if history else None,
                "steps": len(history),
                # Per batch: the losses, the entropy fallback's fired/checked
                # answer-letter positions and the NaN guard
                "history": history,
            }
            print("[SBU] Parameter pathway complete.\n")

        # ═══════════════════════════════════════════════════════
        # DONE: Both pathways complete.
        # ═══════════════════════════════════════════════════════
        #
        # The system is now clean:
        #   - Memory has no forget content (blocked + deleted)
        #   - Weights have no forget content (KL-to-random)
        #   - Neither substrate can refill the other
        #   - The backflow loop is broken

        print("[SBU] Unlearning complete.")
        return result
