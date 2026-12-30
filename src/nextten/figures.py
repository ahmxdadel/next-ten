"""README figure: what the better label is worth at each training size."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    r = json.load(open("results/labels.json"))
    n = [x["matches"] for x in r]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
    for key, name, color, marker in (("blend", "Goals + shot quality", "#d94f00", "o"), ("goals", "Goals only", "#1f7f53", "s")):
        v = 100 * np.array([x["skill"][key] for x in r])
        ax.fill_between(n, v.min(1), v.max(1), color=color, alpha=0.15, lw=0)
        ax.plot(n, v.mean(1), color=color, lw=2, marker=marker, ms=7, label=name)
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{k:,}" for k in n])
    ax.minorticks_off()
    ax.set(xlabel="Training matches (log scale)", ylabel="Log loss improvement\nover the average (%)")
    ax.set_title("A better label helps most when data is scarce", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#dfe6e1", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.text(0.01, 0.01, "Bands: range over 3 repeats. Data: StatsBomb.", fontsize=8, color="#4b6558")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("docs/label_value.png")


if __name__ == "__main__":
    main()
