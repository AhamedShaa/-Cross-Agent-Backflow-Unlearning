import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from sbu import factory, viz  # noqa: E402
from sbu.config import config_from_dict  # noqa: E402
from sbu.eval.agent_loop import run_agent_loop  # noqa: E402


def test_all_plots_render(fake_embeddings, capsys):
    result = run_agent_loop(
        factory.build_memory_system(config_from_dict({})), "mem_only", n_probe_turns=4
    )
    fig, axes = plt.subplots(2, 3)
    viz.draw_dependency_graph(result.graph_before, axes[0, 0], "before")
    viz.draw_dependency_graph(result.graph_after, axes[0, 1], "after")
    viz.plot_timeline(result, axes[0, 2])
    viz.plot_hit_rate(result, axes[1, 0])
    viz.plot_cleanup(result, axes[1, 1])
    fig.canvas.draw()
    plt.close(fig)
