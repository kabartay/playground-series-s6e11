"""Card image for the Kaggle write-up (1280 x 720 px, 16:9): nested CV against private score of our stacks.

Scores are copied from the Submissions page after the close (2026-12-01); no data file is read.

    .venv/bin/python scripts/writeup_card.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "card.png"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"

# name: (nested CV, private), every scored stack with a CV in its description
SCORES: dict[str, tuple[float, float]] = {
    "stack_r2": (0.94952, 0.94698),
    "stack_r5": (0.95079, 0.94810),
    "stack_r8": (0.95114, 0.94807),
    "stack_r10": (0.95132, 0.94822),
    "honest-CV notebook": (0.95135, 0.94819),
    "stack_r16": (0.95136, 0.94836),
    "stack_r12": (0.95138, 0.94835),
    "stack_r12z": (0.95143, 0.94835),
    "stack_pub1": (0.95175, 0.94925),
    "stack_pub2": (0.95183, 0.94920),
    "stack_pub3": (0.95204, 0.94908),
    "stack_pub4": (0.95225, 0.94931),
    "stack_pub5": (0.95249, 0.94860),
    "stack_pub5z": (0.95254, 0.94861),
    "stack_pubwz": (0.95263, 0.94847),
    "stack_pub4wz": (0.95273, 0.94927),
}
PICKS = {"stack_pub4wz", "stack_pubwz"}
LABELS = {
    "stack_pub4wz": (-8, -34, "right"),
    "stack_pubwz": (-7, -3, "right"),
    "stack_pub4": (-7, 6, "center"),
}


def main() -> int:
    """Draw the scatter and write ``docs/figures/card.png``."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for name, (cv, priv) in SCORES.items():
        pick = name in PICKS
        ax.scatter(
            cv,
            priv,
            s=46 if pick else 30,
            color=ORANGE if pick else BLUE,
            edgecolor=SURFACE,
            linewidth=1.5,
            zorder=3,
        )
        if name in LABELS:
            dx, dy, ha = LABELS[name]
            ax.annotate(
                f"{name} {priv:.5f}",
                (cv, priv),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=8,
                color=INK,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6} if abs(dy) > 10 else None,
            )
    ax.set_xlabel("nested 5-fold CV AUC", fontsize=8, color=MUTED)
    ax.set_ylabel("private AUC", fontsize=8, color=MUTED)
    ax.tick_params(labelsize=7, colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_ylim(0.9468, 0.9496)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(
        "S6E11: both final picks chosen by CV, not the public board",
        fontsize=9.5,
        color=INK,
        loc="left",
        pad=6,
    )
    ax.scatter([], [], s=30, color=ORANGE, label="final picks")
    ax.scatter([], [], s=30, color=BLUE, label="other scored stacks")
    ax.legend(loc="lower right", fontsize=7, frameon=False, labelcolor=MUTED)
    fig.tight_layout(pad=0.6)
    fig.savefig(OUT, dpi=200, facecolor=SURFACE)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
