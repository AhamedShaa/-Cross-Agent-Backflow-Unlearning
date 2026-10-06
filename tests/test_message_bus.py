from sbu.multiagent.message_bus import MessageBus


def test_send_records_message_with_channel():
    bus = MessageBus()
    message = bus.send("coordinator", "worker", "What is X?")
    assert message["sender"] == "coordinator"
    assert message["receiver"] == "worker"
    assert message["content"] == "What is X?"
    assert message["channel"] == "C2"
    assert "timestamp" in message


def test_get_messages_in_send_order():
    bus = MessageBus()
    bus.send("coordinator", "worker", "question")
    bus.send("worker", "coordinator", "answer")
    assert [m["content"] for m in bus.get_messages()] == ["question", "answer"]
