"""D37: the geometry of what the members learn, drawn from out-of-fold vectors alone (no training).

Two figures for the write-up and the honest-CV notebook, after the analyses in aphoristicartist's public
notebook "Geometry of what models learn" (our own code and our own members):

* ``docs/figures/members.png``: every complete OOF vector in ``runs/`` (own and public members), as a rank
  correlation matrix ordered by average-linkage clustering, and as a two-dimensional classical MDS map of
  1 - correlation. It shows how few independent directions some 270 models span, which is why stacking more of
  them stopped paying near 0.9527.
* ``docs/figures/stack.png``: the final stack's OOF (``--stack``, unzoned; zones 1-4 applied in-fold here).
  Left, the score distribution of fraud and clean rows by percentile. Right, where the remaining AUC is lost:
  each fraud costs the clean rows scored above it, summed by the fraud's percentile band.

Correlations use a fixed random 100,000 rows; everything else uses all 700,000. Prints the numbers quoted in
``docs/DESIGN.md`` (D37).

    ../.venv/bin/python research_geometry.py --stack ../runs/_d35_avg4_oof.npy
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from common import ROOT, RUNS, TARGET, folds, load
from zones import hand_zones, send_to_bottom

FIGURES = ROOT / "docs" / "figures"
SAMPLE = 100_000
MIN_AUC = 0.945  # weaker members are left out of the member figure (they only stretch its scales)
CUT = 0.99  # members whose rank correlation is at least this are counted as one direction

# Categorical slots in fixed order (validated reference palette, light mode); text stays in ink colours.
FAMILIES: tuple[tuple[str, str, str], ...] = (
    ("GLM / linear", r"glm|_lr|logreg|linear|spline", "#2a78d6"),
    ("gradient-boosted trees", r"lgb|xgb|cat|gb|tree|boost|hgb|forest|dart|lightgbm|xgboost", "#eb6834"),
    ("neural nets", r"mlp|tabm|knn|realmlp|transformer|cnn|resnet", "#1baf7a"),
    ("language models", r"(^|_)(lm\d*|gpt\d*|tokens?|bpe|megalm|megayak)(_|$)|target_first", "#eda100"),
    ("stacks of other members", r"stack|blend|wall", "#e87ba4"),
    ("TabPFN, EBM, FinTFM, other", r".", "#6250d6"),
)
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def family(name: str) -> int:
    """Index into FAMILIES for a run name: stacks, then language models, nets, trees, GLMs; else other."""
    n = name.lower()
    order = (4, 3, 2, 1, 0, 5)
    if re.search(r"tabpfn|tabicl|ebm", n):
        return 5
    return next(i for i in order if re.search(FAMILIES[i][1], n))


def members() -> tuple[list[str], np.ndarray]:
    """Names and full OOF matrix (rows x members, float32) of every complete run."""
    names, cols = [], []
    for d in sorted(RUNS.iterdir()):
        f = d / "oof.npy"
        if not f.exists():
            continue
        v = np.load(f, allow_pickle=False)
        if v.ndim == 1 and np.isfinite(v).all():
            names.append(d.name)
            cols.append(v.astype(np.float32))
    return names, np.column_stack(cols)


def style(ax: plt.Axes) -> None:
    """Recessive axes: no top/right spines, muted ticks."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)


def members_figure(names: list[str], oof: np.ndarray, auc: np.ndarray) -> None:
    """Clustered correlation matrix and MDS map of the members; print the cluster count at CUT."""
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(len(oof), SAMPLE, replace=False))
    r = np.column_stack([rankdata(oof[rows, j]) for j in range(oof.shape[1])])
    corr = np.corrcoef(r, rowvar=False)
    dist = np.clip(1 - corr, 0, None)
    np.fill_diagonal(dist, 0)
    link = linkage(squareform(dist, checks=False), method="average")
    order = leaves_list(link)
    k = int(fcluster(link, 1 - CUT, criterion="distance").max())
    fam = np.array([family(n) for n in names])
    off = corr[np.triu_indices_from(corr, 1)]
    print(
        f"{len(names)} members; median pairwise rank correlation {np.median(off):.3f}, 5th percentile "
        f"{np.percentile(off, 5):.3f}; {k} clusters at correlation >= {CUT}"
    )
    for i, (label, _, _) in enumerate(FAMILIES):
        if (fam == i).any():
            print(f"  {label:26s} {int((fam == i).sum()):3d} members, best AUC {auc[fam == i].max():.5f}")

    # Classical MDS on the distance matrix.
    n = len(dist)
    j = np.eye(n) - 1 / n
    b = -0.5 * j @ (dist**2) @ j
    w, v = np.linalg.eigh(b)
    xy = v[:, -2:][:, ::-1] * np.sqrt(np.clip(w[-2:][::-1], 0, None))
    share = w[-2:][::-1].clip(0) / w.clip(0).sum()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1, 1.15]})
    fig.patch.set_facecolor(SURFACE)
    im = a1.imshow(
        corr[np.ix_(order, order)], cmap="Blues", vmin=np.percentile(off, 5), vmax=1, interpolation="nearest"
    )
    strip = np.array([mpl.colors.to_rgb(FAMILIES[f][2]) for f in fam[order]])
    a1.imshow(strip[None, :, :], extent=(-0.5, n - 0.5, n + n * 0.04, n + 0.5), aspect="auto")
    a1.set_ylim(n + n * 0.04, -0.5)
    a1.set_xticks([])
    a1.set_yticks([])
    a1.set_title(
        f"Rank correlation of {n} members (AUC >= {MIN_AUC}), clustered\n(strip: model family)",
        color=INK,
        fontsize=10,
    )
    cb = fig.colorbar(im, ax=a1, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=8, colors=INK_2)
    cb.outline.set_visible(False)

    style(a2)
    a2.set_facecolor(SURFACE)
    a2.grid(color=GRID, lw=0.6)
    a2.set_axisbelow(True)
    for i, (label, _, colour) in enumerate(FAMILIES):
        m = fam == i
        if m.any():
            a2.scatter(
                xy[m, 0],
                xy[m, 1],
                s=10 + 400 * (auc[m] - auc.min()) / (auc.max() - auc.min()),
                color=colour,
                edgecolor=SURFACE,
                linewidth=1,
                label=f"{label} ({int(m.sum())})",
                alpha=0.9,
            )
    best = int(np.argmax(auc))
    a2.annotate(
        f"best member: {names[best]} {auc[best]:.5f}",
        xy[best],
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=8,
        color=INK_2,
    )
    a2.set_xlabel(f"MDS axis 1 ({share[0]:.0%} of variance)", color=INK_2, fontsize=9)
    a2.set_ylabel(f"MDS axis 2 ({share[1]:.0%})", color=INK_2, fontsize=9)
    a2.set_title(
        f"Members as points (distance = 1 - rank correlation; size = AUC)\n"
        f"{k} groups at correlation >= {CUT}",
        color=INK,
        fontsize=10,
    )
    a2.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES / "members.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)


def stack_figure(tr: object, y: np.ndarray, stack: np.ndarray) -> None:
    """Score distribution by percentile and the AUC still lost per fraud percentile band; print the bands."""
    fl = folds(y)
    masks = [hand_zones(tr, y, i_tr, i_va) for i_tr, i_va in fl]  # type: ignore[arg-type]
    pred = send_to_bottom(stack, fl, masks)
    auc = roc_auc_score(y, pred)
    order = np.lexsort(
        (stack, pred)
    )  # zone rows tie at the bottom; order them by their score before the zones
    pct = np.empty(len(pred))
    pct[order] = (np.arange(len(pred)) + 0.5) / len(pred) * 100
    zone = np.zeros(len(y), bool)
    for (_, i_va), z in zip(fl, masks, strict=True):
        zone[i_va[z]] = True

    clean_scores = np.sort(pred[y == 0])
    fr = pred[y == 1]
    above = len(clean_scores) - np.searchsorted(clean_scores, fr, side="right")
    lost = above / (len(clean_scores) * len(fr))  # each fraud's share of 1 - AUC
    bands = [(0, 50), (50, 80), (80, 95), (95, 99), (99, 100)]
    fp = pct[y == 1]
    rows = []
    for lo, hi in bands:
        m = (fp >= lo) & (fp < hi)
        rows.append((f"{lo}-{hi}", int(m.sum()), lost[m].sum()))
    print(
        f"stack + zones AUC {auc:.5f}; 1 - AUC = {1 - auc:.5f}; zone rows {int(zone.sum())} "
        f"(frauds {int(y[zone].sum())})"
    )
    for b, nf, lo in rows:
        print(
            f"  frauds at score percentile {b:7s}: {nf:5d} ({nf / len(fr):5.1%}), "
            f"{lo / (1 - auc):5.1%} of the AUC still lost"
        )

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.patch.set_facecolor(SURFACE)
    for a in (a1, a2):
        style(a)
        a.set_facecolor(SURFACE)
        a.grid(axis="y", color=GRID, lw=0.6)
        a.set_axisbelow(True)
    rate = np.array([y[(pct >= lo) & (pct < lo + 1)].mean() for lo in range(100)]) * 100
    centre = np.arange(100) + 0.5
    pos = rate > 0
    a1.plot(centre[pos], rate[pos], color="#eb6834", lw=2, marker="o", ms=3)
    zmax = pct[zone].max()
    a1.axvspan(0, zmax, color=GRID, alpha=0.8, lw=0)
    a1.text(
        zmax + 1,
        20.0,
        f"zero-fraud zones: {zone.sum():,} rows,\nsent to the bottom",
        fontsize=8,
        color=INK_2,
    )
    a1.axhline(y.mean() * 100, color=INK_2, lw=0.8, ls="--")
    a1.text(1, y.mean() * 100 * 1.15, f"overall {y.mean():.2%}", fontsize=8, color=INK_2)
    a1.set_yscale("log")
    a1.set_xlabel("stack score percentile (all 700,000 rows; 1% bins)", color=INK_2, fontsize=9)
    a1.set_ylabel("fraud rate in the bin, % (log; empty bins left out)", color=INK_2, fontsize=9)
    a1.set_title(f"Fraud rate by score of the final stack (OOF AUC {auc:.5f})", color=INK, fontsize=10)

    x = np.arange(len(rows))
    share = [lo / (1 - auc) * 100 for _, _, lo in rows]
    nshare = [nf / len(fr) * 100 for _, nf, _ in rows]
    a2.bar(x - 0.2, nshare, 0.38, color="#eda100", label="share of frauds")
    a2.bar(x + 0.2, share, 0.38, color="#eb6834", label="share of AUC still lost")
    for xi, s in zip(x, share, strict=True):
        a2.text(xi + 0.2, s + 1, f"{s:.0f}%", ha="center", fontsize=8, color=INK_2)
    a2.set_xticks(x, [b for b, _, _ in rows])
    a2.set_xlabel("percentile band of the fraud's score", color=INK_2, fontsize=9)
    a2.set_ylabel("%", color=INK_2, fontsize=9)
    a2.set_title("Where the remaining AUC is lost: frauds scored among clean rows", color=INK, fontsize=10)
    a2.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(FIGURES / "stack.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Draw both figures into docs/figures/."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stack", type=Path, required=True, help="unzoned nested OOF scores of the final stack")
    a = ap.parse_args(argv)
    FIGURES.mkdir(parents=True, exist_ok=True)
    tr, _, _ = load()
    y = tr[TARGET].to_numpy()
    names, oof = members()
    auc = np.array([roc_auc_score(y, oof[:, j]) for j in range(oof.shape[1])])
    keep = auc >= MIN_AUC
    print(f"{len(names)} complete members, {int(keep.sum())} with AUC >= {MIN_AUC}")
    members_figure([n for n, k in zip(names, keep, strict=True) if k], oof[:, keep], auc[keep])
    stack_figure(tr, y, np.load(a.stack, allow_pickle=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
