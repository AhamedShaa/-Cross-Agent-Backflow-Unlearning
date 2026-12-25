from sbu.orchestrator import SBUOrchestrator


class RecordingMemory:
    def __init__(self, calls):
        self.calls = calls

    def unlearn(self, forget_ids):
        self.calls.append("memory")
        return {
            "closure_size": 0,
            "deleted_derived": 0,
            "marked_outdated": 0,
            "blocklist_size": len(forget_ids),
        }


class RecordingParams:
    def __init__(self, calls):
        self.calls = calls

    def unlearn(self, dataloader, epochs):
        self.calls.append("parameter")
        return [{"total": 1.0}] * epochs


def test_memory_runs_before_parameters():
    calls = []
    orch = SBUOrchestrator(RecordingMemory(calls), RecordingParams(calls), ["b"])
    result = orch.unlearn(["m_001"], param_epochs=2)
    assert calls == ["memory", "parameter"]
    assert result["parameter_result"] == {
        "epochs": 2,
        "final_loss": 1.0,
        "steps": 2,
        # Every batch's losses, incl. the fallback counts (training.json)
        "history": [{"total": 1.0}] * 2,
    }


def test_skip_parameters_flag():
    calls = []
    orch = SBUOrchestrator(RecordingMemory(calls), RecordingParams(calls), ["b"])
    result = orch.unlearn(["m_001"], skip_parameters=True)
    assert calls == ["memory"]
    assert result["parameter_skipped"]


def test_missing_parameter_unlearner_skips():
    calls = []
    result = SBUOrchestrator(RecordingMemory(calls)).unlearn(["m_001"])
    assert calls == ["memory"]
    assert result["parameter_skipped"]


def test_skip_memory_runs_only_the_parameter_pathway():
    # The paper's "w/o Mem" ablation (Table 6; docs/decisions.md, D25)
    calls = []
    orch = SBUOrchestrator(RecordingMemory(calls), RecordingParams(calls), ["b"])
    result = orch.unlearn(["m_001"], param_epochs=1, skip_memory=True)
    assert calls == ["parameter"]
    assert result["memory_result"] is None
