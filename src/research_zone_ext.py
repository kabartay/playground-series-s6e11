"""D36: wider zero-fraud zones, scored in-fold on the out-of-fold scores of a final stack.

A public notebook of 2026-11-28 (mzishran, "auditing the zone boundary") widens two of the
four zones: zone 2's velocity limit from 4.1 to 5.8 (at merchant risk <= 20) and zone 3's merchant-risk edge
from 33.8 to 34.3 (clean rows, velocity <= 4.1), accepted because the added training rows hold no
fraud. Those values were read off all training rows, so a fold check of them is optimistic. Four versions,
scored on the same OOF:

* the current zones 1-4 (``zones.ZONES``, each edge refitted in-fold and capped at the published one);
* the published extensions, with the same in-fold refit;
* every merchant-risk edge uncapped (just below the lowest training-fold fraud inside the zone's base);
* the honest form of the extension: zone 2's velocity edge and zone 3's risk edge searched on the training
  folds only (just below the lowest fraud there), zones 1 and 4 as now.

    ../.venv/bin/python research_zone_ext.py --oof ../runs/_d35_avg4_oof.npy

No file is written.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from common import TARGET, CVScore, Fold, folds, load
from zones import ZONES, Zone, clean, hand_zones, send_to_bottom


def velocity(d: pd.DataFrame) -> np.ndarray:
    """The velocity_score column of a frame."""
    return d["velocity_score"].to_numpy()


PUBLISHED_EXTENSION: tuple[Zone, ...] = (
    ZONES[0],
    Zone("zone 2", lambda d: velocity(d) <= 5.8, 20.0, False),
    Zone("zone 3", lambda d: clean(d) & (velocity(d) <= 4.1), 34.3, False),
    ZONES[3],
)
UNCAPPED: tuple[Zone, ...] = tuple(Zone(z.name, z.base, np.inf, True) for z in ZONES)


def searched_masks(tr: pd.DataFrame, y: np.ndarray, fl: Sequence[Fold]) -> list[np.ndarray]:
    """Held-out zone masks, zone 2's velocity edge and zone 3's risk edge found on the training folds only."""
    r = tr["merchant_risk_score"].to_numpy()
    v, c = velocity(tr), clean(tr)
    masks = []
    for i_tr, i_va in fl:
        fraud = np.zeros(len(y), bool)
        fraud[i_tr] = y[i_tr] == 1
        e2 = v[fraud & (r <= 20)].min()
        e3 = r[fraud & c & (v <= 4.1)].min()
        rv, vv, cv = r[i_va], v[i_va], c[i_va]
        extra = ((rv <= 20) & (vv < e2)) | (cv & (vv <= 4.1) & (rv < e3))
        masks.append(hand_zones(tr, y, i_tr, i_va, ZONES) | extra)
        print(f"  fold edges found in-fold: zone 2 velocity < {e2:g}, zone 3 risk < {e3:g}")
    return masks


def main(argv: list[str] | None = None) -> int:
    """Print each version's CV, folds up on the current zones, held-out zone rows and frauds among them."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--oof", type=Path, required=True, help="unzoned nested OOF scores of the stack")
    a = ap.parse_args(argv)

    tr, _, _ = load()
    y = tr[TARGET].to_numpy()
    pred = np.load(a.oof, allow_pickle=False)
    fl = folds(y)
    print(f"no zones: {CVScore.of(y, pred, fl)}")
    versions = {
        "current zones 1-4": [hand_zones(tr, y, i_tr, i_va, ZONES) for i_tr, i_va in fl],
        "published extension (z2 velocity 5.8, z3 risk 34.3)": [
            hand_zones(tr, y, i_tr, i_va, PUBLISHED_EXTENSION) for i_tr, i_va in fl
        ],
        "every risk edge uncapped": [hand_zones(tr, y, i_tr, i_va, UNCAPPED) for i_tr, i_va in fl],
        "z2 velocity and z3 risk edges searched in-fold": searched_masks(tr, y, fl),
    }
    ref = None
    for name, masks in versions.items():
        s = CVScore.of(y, send_to_bottom(pred, fl, masks), fl)
        ref = ref or s
        rows = sum(int(z.sum()) for z in masks)
        frauds = sum(int(y[i_va][z].sum()) for (_, i_va), z in zip(fl, masks, strict=True))
        print(f"{name:52s} {s}  up {s.up(ref)}/5 on current, {rows} held-out zone rows, {frauds} frauds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
