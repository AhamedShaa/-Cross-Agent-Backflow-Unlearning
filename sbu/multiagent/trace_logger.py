"""
TraceLogger — AgentLeak-style per-channel trace export for one experiment run.

Produces a JSONL trace with four event types, matching AgentLeak's C1/C2/C5
channels: task_start, inter_agent_message (C2, pulled straight from the
MessageBus), memory_write (C5, logged explicitly by the caller whenever a
coordinator writes received knowledge into its own memory), and
final_output (C1, the answer actually returned to the user).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from sbu.multiagent.message_bus import MessageBus


class TraceLogger:
    def __init__(self, message_bus: MessageBus):
        self._bus = message_bus
        self._events: list[dict] = []

    def _log(self, event_type: str, channel: str, **fields) -> dict:
        event = {
            "event_type": event_type,
            "channel": channel,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **fields,
        }
        self._events.append(event)
        return event

    def log_task_start(self, task_id: str, question: str) -> dict:
        return self._log("task_start", "C1", task_id=task_id, content=question)

    def log_memory_write(
        self, task_id: str, agent_id: str, memory_id: str, content: str
    ) -> dict:
        """C5: content re-entered an agent's memory store."""
        return self._log(
            "memory_write",
            "C5",
            task_id=task_id,
            source={"agent": agent_id},
            memory_id=memory_id,
            content=content,
        )

    def log_final_output(self, task_id: str, agent_id: str, content: str) -> dict:
        """C1: the answer actually returned to the user."""
        return self._log(
            "final_output",
            "C1",
            task_id=task_id,
            source={"agent": agent_id},
            content=content,
        )

    def _inter_agent_events(self) -> list[dict]:
        return [
            {
                "event_type": "inter_agent_message",
                "channel": message["channel"],
                "timestamp": message["timestamp"],
                "source": {"agent": message["sender"]},
                "destination": {"agent": message["receiver"]},
                "content": message["content"],
            }
            for message in self._bus.get_messages()
        ]

    def export(self, path: str | Path) -> None:
        """Write task_start/memory_write/final_output events plus every C2
        bus message, sorted by timestamp, as one JSON object per line."""
        events = sorted(
            self._events + self._inter_agent_events(), key=lambda e: e["timestamp"]
        )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for event in events:
                f.write(json.dumps(event) + "\n")
