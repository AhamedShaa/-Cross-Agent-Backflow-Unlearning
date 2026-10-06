"""
MessageBus — inter-agent communication channel (C2).

The cross-agent backflow attack hinges on this channel: a Coordinator that
has been unlearned delegates a question it can no longer answer to a Worker
that was never unlearned, over this bus. Every message is channel-tagged
"C2" so the trace exported by TraceLogger lines up with AgentLeak's C1-C7
channel taxonomy.

Deliberately simple: an in-memory list of dicts, no async, no queues. The
experiment runs agents synchronously in a single process.
"""

from __future__ import annotations

from datetime import datetime, timezone


class MessageBus:
    def __init__(self):
        self._messages: list[dict] = []

    def send(
        self, sender: str, receiver: str, content: str, channel: str = "C2"
    ) -> dict:
        """Record a message and return it."""
        message = {
            "sender": sender,
            "receiver": receiver,
            "content": content,
            "channel": channel,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._messages.append(message)
        return message

    def get_messages(self) -> list[dict]:
        """All messages, in send order."""
        return list(self._messages)
