"""D38: two leads from the public notebooks of 2026-11-29, scored on the OOF of ``stack_pub4wz``.

1. Wider zero-fraud zones. monya1 publishes seven rectangles (Z1-Z7) and rishabhbafnaiiitd fourteen
   (Z1-Z14, adding hours since last transaction, 24-hour count, distance from home and auth method), each with
   no fraud among all training rows. Read off all rows, so zero held-out frauds is built in. Each set is
   scored twice: as published, and with every rectangle's last edge searched on the four training folds only
   (just below the lowest training-fold fraud inside the rectangle's other conditions), the honest form.
2. monya1's 34-model OOF pack (``monya1_34m_lm_stack.npz``, stated as 5-fold on our folds) as a fifth equal
   component of the fit-free logit-rank mean of four stacks (D31), zones 1-4 as now.

    ../.venv/bin/python research_d38.py --oof ../runs/_d35_avg4_oof.npy

No file is written.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, TARGET, CVScore, Fold, folds, load, logit_rank
from zones import ZONES, clean, hand_zones, send_to_bottom

PACK = DATA / "public" / "monya1__s6e11-34m-lm-oof-pack" / "monya1_34m_lm_stack.npz"


@dataclass(frozen=True)
class Rect:
    """A zero-fraud rectangle: base conditions plus an upper edge on one column.

    Attributes:
        base: rows satisfying the conditions other than the free edge.
        column: the column the free edge bounds.
        published: the edge as published (``<=``).
    """

    base: Callable[[pd.DataFrame], np.ndarray]
    column: str
    published: float

    def fixed(self, d: pd.DataFrame) -> np.ndarray:
        """Rows inside the rectangle at the published edge."""
        return self.base(d) & (d[self.column].to_numpy() <= self.published)

    def searched(self, d_tr: pd.DataFrame, y_tr: np.ndarray, d_va: pd.DataFrame) -> np.ndarray:
        """Held-out rows below the lowest training fraud inside the base conditions (no cap)."""
        x = d_tr[self.column].to_numpy()
        fraud = self.base(d_tr) & (y_tr == 1)
        edge = x[fraud].min() if fraud.any() else np.inf
        return self.base(d_va) & (d_va[self.column].to_numpy() < edge)


def _col(name: str) -> Callable[[pd.DataFrame], np.ndarray]:
    """Accessor for one column as an array."""
    return lambda d: d[name].to_numpy()


v, hrs, txn, dst, auth = (
    _col("velocity_score"),
    _col("hours_since_last_txn"),
    _col("txn_count_last_24h"),
    _col("distance_from_home_km"),
    _col("auth_method"),
)
R = "merchant_risk_score"
# Z1 (merchant risk < 13.1) is our zone 1 already and stays as in zones.py.
Z7: tuple[Rect, ...] = (
    Rect(lambda d: v(d) <= 4.1, R, 21.5),
    Rect(lambda d: v(d) <= 5.8, R, 20.1),
    Rect(lambda d: v(d) <= 10.0, R, 13.6),
    Rect(lambda d: clean(d) & (v(d) <= 4.1), R, 34.6),
    Rect(lambda d: clean(d) & (v(d) <= 6.0), R, 25.3),
    Rect(lambda d: clean(d) & (v(d) <= 10.0), R, 16.8),
)
Z14: tuple[Rect, ...] = (
    *Z7,
    Rect(lambda d: clean(d) & (v(d) <= 10.0), "hours_since_last_txn", 1.70),
    Rect(lambda d: clean(d) & (txn(d) <= 1) & (v(d) <= 16.0), R, 25.0),
    Rect(lambda d: clean(d) & (dst(d) <= 5.3) & (v(d) <= 16.0), R, 23.5),
    Rect(lambda d: clean(d) & (auth(d) == "Biometric") & (v(d) <= 8.0), R, 60.0),
    Rect(lambda d: clean(d) & (auth(d) == "Biometric") & (v(d) <= 16.0), R, 28.0),
    Rect(lambda d: clean(d) & (auth(d) == "PIN") & (v(d) <= 10.0), R, 31.5),
    Rect(lambda d: clean(d) & (v(d) <= 18.0), R, 16.2),
)


def rect_masks(
    tr: pd.DataFrame, y: np.ndarray, fl: Sequence[Fold], rects: Sequence[Rect], search: bool
) -> list[np.ndarray]:
    """Held-out masks per fold: current zones 1-4 plus the rectangles, fixed or searched in-fold."""
    out = []
    for i_tr, i_va in fl:
        d_tr, d_va = tr.iloc[i_tr], tr.iloc[i_va]
        z = hand_zones(tr, y, i_tr, i_va, ZONES)
        for r in rects:
            z |= r.searched(d_tr, y[i_tr], d_va) if search else r.fixed(d_va)
        out.append(z)
    return out


def report(
    name: str,
    y: np.ndarray,
    pred: np.ndarray,
    fl: Sequence[Fold],
    masks: Sequence[np.ndarray],
    ref: CVScore | None,
) -> CVScore:
    """Print CV, folds, folds up on ``ref``, held-out zone rows and frauds among them."""
    s = CVScore.of(y, send_to_bottom(pred, fl, masks), fl)
    rows = sum(int(z.sum()) for z in masks)
    frauds = sum(int(y[i_va][z].sum()) for (_, i_va), z in zip(fl, masks, strict=True))
    up = f"up {s.up(ref)}/5" if ref else "      "
    print(f"{name:40s} {s.cv:.5f}  {s.fold_list()}  {up}  {rows} zone rows, {frauds} frauds")
    return s


def main(argv: list[str] | None = None) -> int:
    """Score the zone variants and the five-component mean."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--oof", type=Path, required=True, help="unzoned OOF of the mean of four stacks")
    a = ap.parse_args(argv)

    tr, _, _ = load()
    y = tr[TARGET].to_numpy()
    pred = np.load(a.oof, allow_pickle=False)
    fl = folds(y)

    print("1. zones, on the mean of four stacks")
    cur = [hand_zones(tr, y, i_tr, i_va, ZONES) for i_tr, i_va in fl]
    ref = report("current zones 1-4", y, pred, fl, cur, None)
    for label, rects in (("Z1-Z7", Z7), ("Z1-Z14", Z14)):
        for search in (False, True):
            how = "edges searched in-fold" if search else "as published"
            report(f"+ {label} {how}", y, pred, fl, rect_masks(tr, y, fl, rects, search), ref)

    print("2. monya1's 34-model pack as a fifth component, zones 1-4")
    with np.load(PACK, allow_pickle=False) as d:
        if not np.array_equal(d["train_id"], tr["id"].to_numpy()):
            raise SystemExit("monya1 pack: train ids differ")
        m34 = d["oof_logit"].astype(np.float64)
    s34 = CVScore.of(y, m34, fl)
    print(f"{'monya1 pack alone (no zones)':40s} {s34.cv:.5f}  {s34.fold_list()}")
    rho = pd.Series(m34).corr(pd.Series(pred), "spearman")
    print(f"{'rank correlation with the mean of four':40s} {rho:.4f}")
    for w in (0.2, 0.1):
        mix = (1 - w) * pred + w * logit_rank(m34)
        report(f"mean of four + pack at weight {w:g}", y, mix, fl, cur, ref)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
