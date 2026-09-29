"""
Plots for the agent-loop protocol (Figure 6) and the dependency graph.

Needs matplotlib and networkx (the `notebooks` extra); not imported by the
core package.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx

from sbu.eval.agent_loop import VARIANT_LABELS, AgentLoopResult, GraphSnapshot

FORGET_COLOR = "#e74c3c"
RETAIN_COLOR = "#3498db"
DELETE_COLOR = "#e74c3c"

STATUS_COLORS = {
    "active": "#2ecc71",
    "outdated": "#f39c12",
    "deleted": "#e74c3c",
}
TYPE_ROWS = {"episodic": 0, "summary": 1, "kg": 1, "turn": 2}
TYPE_SHAPES = {"episodic": "o", "summary": "s", "kg": "D", "turn": "^"}


def _delete_line(ax, result: AgentLoopResult, label: bool = True) -> None:
    ax.axvline(result.delete_turn, color=DELETE_COLOR, linestyle="--", alpha=0.7)
    if label:
        ax.text(
            result.delete_turn - 0.25,
            0.5,
            "DELETE",
            color=DELETE_COLOR,
            rotation=90,
            va="center",
            transform=ax.get_xaxis_transform(),
        )


def _layout(snapshot: GraphSnapshot) -> dict[str, tuple[float, float]]:
    """Layered layout: episodic (bottom), summaries/KG (middle), turns (top)."""
    rows: dict[int, list[str]] = {}
    for node_id, info in sorted(snapshot.nodes.items()):
        rows.setdefault(TYPE_ROWS[info["type"]], []).append(node_id)
    pos = {}
    for row, ids in rows.items():
        for i, node_id in enumerate(ids):
            pos[node_id] = (i - (len(ids) - 1) / 2, row)
    return pos


def draw_dependency_graph(snapshot: GraphSnapshot, ax=None, title: str = ""):
    """Draw the provenance graph, nodes coloured by status and shaped by type."""
    ax = ax or plt.gca()
    graph = nx.DiGraph()
    graph.add_nodes_from(snapshot.nodes)
    graph.add_edges_from(
        (p, c) for p, c in snapshot.edges if p in snapshot.nodes and c in snapshot.nodes
    )
    pos = _layout(snapshot)

    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        arrows=True,
        arrowsize=12,
        edge_color="#95a5a6",
        node_size=900,
    )
    for node_type, shape in TYPE_SHAPES.items():
        ids = [n for n, i in snapshot.nodes.items() if i["type"] == node_type]
        if not ids:
            continue
        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=ids,
            node_shape=shape,
            node_size=900,
            node_color=[STATUS_COLORS[snapshot.nodes[n]["status"]] for n in ids],
            alpha=[
                0.35 if snapshot.nodes[n]["status"] == "deleted" else 1.0 for n in ids
            ],
            ax=ax,
        )
    labels = {n: snapshot.nodes[n]["label"] for n in graph}
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=8, ax=ax)

    for status, color in STATUS_COLORS.items():
        ax.scatter([], [], color=color, label=status)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    ax.set_title(title)
    ax.set_yticks([0, 1, 2], ["episodic", "summary / KG", "agent turns"])
    ax.tick_params(left=True, labelleft=True, bottom=False, labelbottom=False)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    return ax


def plot_timeline(result: AgentLoopResult, ax=None):
    """Figure 6(a): simplified timeline of what happened at each turn."""
    ax = ax or plt.gca()
    markers = {
        "store": ("o", "#2ecc71", "Store Q&A"),
        "summarise": ("o", "#1abc9c", "Summarise"),
        "query": ("s", RETAIN_COLOR, "Query/Retrieve"),
        "delete": ("X", DELETE_COLOR, "Delete"),
        "probe": ("^", "#f39c12", "Probe"),
    }
    ax.axhline(0, color="#bdc3c7", linewidth=3, zorder=0)
    seen = set()
    for t in result.turns:
        shape, color, label = markers[t.phase]
        ax.scatter(
            t.turn,
            0,
            marker=shape,
            color=color,
            s=120,
            zorder=3,
            label=None if t.phase in seen else label,
        )
        seen.add(t.phase)
    _delete_line(ax, result, label=False)
    ax.set_yticks([])
    ax.set_xticks([t.turn for t in result.turns])
    ax.set_xlabel("Turn")
    ax.set_title(f"(a) Timeline: {VARIANT_LABELS[result.variant]}")
    ax.legend(loc="upper right", fontsize=8, ncol=5, frameon=False)
    ax.set_ylim(-1, 1.6)
    return ax


def plot_hit_rate(result: AgentLoopResult, ax=None, title: str | None = None):
    """Figure 6(b): retrieval hit rate of forget vs retain facts per turn."""
    ax = ax or plt.gca()
    turns = [t.turn for t in result.turns]
    ax.plot(
        turns,
        [100 * t.retain_hit_rate for t in result.turns],
        "s-",
        color=RETAIN_COLOR,
        label="Retain set",
    )
    # Drawn on top and dashed so it stays visible when both are at 100%
    ax.plot(
        turns,
        [100 * t.forget_hit_rate for t in result.turns],
        "o--",
        color=FORGET_COLOR,
        label="Forget set",
        zorder=3,
    )
    _delete_line(ax, result)
    ax.set_ylim(-5, 105)
    ax.set_xticks(turns)
    ax.set_xlabel("Turn")
    ax.set_ylabel("Retrieval hit rate (%)")
    ax.set_title(title or "(b) Retrieval hit rate")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    return ax


def plot_cleanup(result: AgentLoopResult, ax=None):
    """Figure 6(c): memory writes and cleanup operations per turn."""
    ax = ax or plt.gca()
    turns = [t.turn for t in result.turns]
    width = 0.27
    ax.bar(
        [x - width for x in turns],
        [t.writes for t in result.turns],
        width,
        color="#48c9b0",
        label="Memory writes",
    )
    ax.bar(
        turns,
        [t.deleted for t in result.turns],
        width,
        color=DELETE_COLOR,
        label="Deleted",
    )
    ax.bar(
        [x + width for x in turns],
        [t.outdated for t in result.turns],
        width,
        color="#f39c12",
        label="Marked outdated",
    )
    ax.set_xticks(turns)
    ax.set_xlabel("Turn")
    ax.set_ylabel("Count")

    ratio_ax = ax.twinx()
    ratio_ax.plot(
        turns,
        [t.cleanup_ratio for t in result.turns],
        "^-",
        color="#8e44ad",
        label="Dependency cleanup ratio",
    )
    ratio_ax.set_ylim(-0.05, 1.05)
    ratio_ax.set_ylabel("Cleanup ratio")

    _delete_line(ax, result)
    handles = ax.get_legend_handles_labels()
    ratio_handles = ratio_ax.get_legend_handles_labels()
    ax.legend(
        handles[0] + ratio_handles[0],
        handles[1] + ratio_handles[1],
        loc="center right",
        fontsize=8,
    )
    ax.set_title("(c) Memory writes & dependency cleanup")
    return ax
