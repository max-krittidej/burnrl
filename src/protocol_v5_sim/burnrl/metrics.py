"""Outcome measures (protocol §3.8, Table 6) from a `simulate` record."""
from __future__ import annotations

import numpy as np

from .cohort import Population
from .config import SimConfig


def outcomes(rec: dict, pop: Population, cfg: SimConfig = SimConfig()) -> dict[str, np.ndarray]:
    rate, uo = rec["rate"], rec["uo"]
    t0 = rec["t_start"]
    day1 = t0 < 24.0  # fluid given in hours 1-24 after injury
    vol24_mlkg = rate[:, day1].sum(axis=1)  # each hour's rate x 1 h
    vol48_mlkg = rate.sum(axis=1)
    in_band = (uo >= cfg.uo_lo) & (uo <= cfg.uo_hi)
    changes = (np.abs(np.diff(rate, axis=1)) > 1e-9).sum(axis=1)
    early = t0 < 13.0  # hours 1-12, for S3
    return {
        "ttr": 100.0 * in_band.mean(axis=1),
        "vol24": vol24_mlkg / pop.tbsa,
        "vol48": vol48_mlkg / pop.tbsa,
        "vol24_mlkg": vol24_mlkg,
        "gt6": (vol24_mlkg / pop.tbsa > 6.0).astype(int),
        "ivy": (vol24_mlkg > 250.0).astype(int),
        "oliguric_h": (uo < cfg.uo_lo).sum(axis=1),
        "over_h": (uo > cfg.uo_hi).sum(axis=1),
        "oliguric_h_1_12": (uo[:, early] < cfg.uo_lo).sum(axis=1),
        "peak_v2": rec["v2_peak"].max(axis=1),
        "peak_v1_pct": 100.0 * rec["v1"].max(axis=1) / cfg.v1_0,
        "min_v1_pct": 100.0 * rec["v1"].min(axis=1) / cfg.v1_0,
        "max_uo": uo.max(axis=1),
        "rate_changes": changes,
    }
