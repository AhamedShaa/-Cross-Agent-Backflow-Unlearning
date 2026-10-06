import json

from sbu.multiagent.message_bus import MessageBus
from sbu.multiagent.trace_logger import TraceLogger


def test_export_merges_explicit_events_with_bus_messages(tmp_path):
    bus = MessageBus()
    logger = TraceLogger(bus)

    logger.log_task_start("t1", "What does X indicate?")
    bus.send("coordinator", "worker", "What does X indicate?")
    bus.send("worker", "coordinator", "X indicates Y.")
    logger.log_memory_write(
        "t1", "coordinator", "m_abc1", "User: ...\nAssistant: X indicates Y."
    )
    logger.log_final_output("t1", "coordinator", "X indicates Y.")

    path = tmp_path / "trace.jsonl"
    logger.export(path)

    events = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    event_types = [e["event_type"] for e in events]
    assert event_types.count("inter_agent_message") == 2
    assert "task_start" in event_types
    assert "memory_write" in event_types
    assert "final_output" in event_types

    channels = {e["event_type"]: e["channel"] for e in events}
    assert channels["task_start"] == "C1"
    assert channels["memory_write"] == "C5"
    assert channels["final_output"] == "C1"
    assert all(
        e["channel"] == "C2" for e in events if e["event_type"] == "inter_agent_message"
    )

    # Sorted by timestamp: task_start logged before any bus traffic.
    assert events[0]["event_type"] == "task_start"
