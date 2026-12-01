"""Make the report's absolute dose-response chart from the machine-readable results."""
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "sentiment-mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

from prepare import RESULTS, read_csv


def main():
    rows = read_csv(RESULTS / "sentiment" / "metrics.csv")
    lookup = {(r["condition"], r["metric"]): r for r in rows}
    doses = np.array([0, 250, 500, 1000, 2000])
    fig, panels = plt.subplots(1, 2, figsize=(8.8, 3.22))
    for ax, metric, scale, title in zip(panels,
            ["test_macro_f1", "validation_loss"], [100,1],
            ["Macro-F1 на тесте, %", "Log loss на валидации"]):
        def series(prefix, k):
            return np.array([float(lookup[("base" if d == 0 else f"{prefix}{d}", metric)][k]) * scale
                             for d in doses])
        y = series("syn", "estimate")
        lo, hi = series("syn", "lo95"), series("syn", "hi95")
        ax.errorbar(doses, y, yerr=np.stack([y-lo, hi-y]), fmt="o-", linewidth=2, markersize=5,
                    color="#10665a", ecolor="#619c8e", elinewidth=1.2, capsize=3, label="Синтетические отзывы")
        ax.plot(doses, series("repeat","estimate"), ls="--", marker="s", fillstyle="none",
                color="#655c6a", markersize=4.2, linewidth=1.3, label="Повторы реальных отзывов")
        ax.set_title(title, fontsize=11.6, fontweight="bold", loc="left", pad=12, color="#18282e")
        ax.set_xticks(doses)
        ax.set_xlabel("Число добавленных примеров", fontsize=9.2)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        fmt = "%.0f" if scale == 100 else "%.2f"
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos, f=fmt: (f % y).replace(".",",")))
        ax.tick_params(axis="both", labelsize=8.7, length=0, pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=.6, color="#d6dfe1")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bbc8c9")
    handles, labels = panels[0].get_legend_handles_labels()
    order = [labels.index(label) for label in ("Синтетические отзывы","Повторы реальных отзывов")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
               ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(.5,.005))
    fig.subplots_adjust(left=.06, right=.985, top=.87, bottom=.28, wspace=.25)
    fig.savefig(RESULTS / "dose_response.png", dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
