import pytest
from sbu.memory.blocklist import Blocklist
from sbu.memory.graph import DependencyGraph
from sbu.memory.audit import AuditLog


@pytest.fixture
def blocklist():
    return Blocklist()


@pytest.fixture
def graph():
    return DependencyGraph()


@pytest.fixture
def audit():
    return AuditLog()
