"""A sequence dataset's tabular Parquet -> demonstrations. pyarrow and json only: no Viam SDK (this runs in
the training job). Column names per the spec's Spike findings."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from .fit import GOAL_KEYS, Demo, FitError
from .kinematics import ov_to_matrix

SEQUENCE, TIME, COMPONENT, METHOD, PAYLOAD = "sequence_id", "timestamp", "component_name", "method_name", "payload"
POSE = ("x", "y", "z", "o_x", "o_y", "o_z", "theta")


def _seconds(v) -> float:
    return v.timestamp() if isinstance(v, datetime) else float(v)


def _readings(payload) -> dict:
    p = json.loads(payload) if isinstance(payload, (str, bytes)) else payload
    return dict(p.get("readings", {}))


def _num(k, v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        raise FitError(f"{k} is not a number: {v!r}") from None


def load_rows(tabular: str | Path, recorder: str = "recorder") -> dict[str, list[tuple[float, dict]]]:
    """Sequence id -> the recorder's readings as time-sorted (epoch s, readings)."""
    import pyarrow.parquet as pq

    by_seq: dict[str, list[tuple[float, dict]]] = defaultdict(list)
    for row in pq.read_table(tabular).to_pylist():
        if row.get(COMPONENT) != recorder or row.get(METHOD) != "Readings":
            continue
        by_seq[row[SEQUENCE]].append((_seconds(row[TIME]), _readings(row[PAYLOAD])))
    return {seq: sorted(rows, key=lambda x: x[0]) for seq, rows in by_seq.items()}


def load(tabular: str | Path, recorder: str = "recorder") -> tuple[list[Demo], list[dict]]:
    """Returns (demonstrations sorted by sequence id, skipped [{sequence, reason}])."""
    by_seq = load_rows(tabular, recorder)
    demos, skipped = [], []
    for seq in sorted(by_seq):
        try:
            demos.append(_demo(seq, by_seq[seq]))
        except FitError as e:
            skipped.append({"sequence": seq, "reason": str(e)})
    return demos, skipped


def _demo(seq: str, rows: list[tuple[float, dict]]) -> Demo:
    first = rows[0][1]
    if any(k not in first for k in GOAL_KEYS):
        raise FitError("no goal in the first reading (goal_x..goal_theta): set it with the recorder's goal DoCommand before recording")
    pkeys = sorted({k for _, r in rows for k in r if k.startswith("param_")})
    keys = GOAL_KEYS + tuple(pkeys)
    vals = np.array([[_num(k, r.get(k, np.nan)) for k in keys] for _, r in rows])
    if not np.all(np.isfinite(vals)):
        raise FitError("a goal or param value is missing or NaN")
    if not np.allclose(vals, vals[0], rtol=0, atol=1e-6):
        raise FitError("the goal or params change within the sequence")
    g = vals[0]
    if np.linalg.norm(g[3:6]) < 1e-9:
        raise FitError("the goal's orientation vector is zero")
    t0 = rows[0][0]
    samples = []
    for ts, r in rows:
        pose = [_num(k, r.get(k, np.nan)) for k in POSE + ("phase",)]
        if not np.all(np.isfinite(pose)):
            raise FitError("a reading has a missing or NaN pose")
        samples.append({**dict(zip(POSE, pose[:7])), "phase": int(pose[7]), "t": ts - t0})
    return Demo(samples, (ov_to_matrix(*g[3:7]), np.array(g[:3])),
                {k[len("param_"):]: float(v) for k, v in zip(pkeys, g[7:])}, seq, first)
