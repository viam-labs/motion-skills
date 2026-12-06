"""Test helpers: demonstrations from the M2 npz recordings, moved, rescaled, and written as a sequence
dataset's tabular Parquet (the schema the spike confirmed; see the spec's Spike findings)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from motion_skills.dmp import path_length
from motion_skills.fit import GOAL_KEYS
from motion_skills.kinematics import matrix_to_ov, ov_to_matrix

ROOT = Path(__file__).resolve().parents[1]
POSE = ("x", "y", "z", "o_x", "o_y", "o_z", "theta")


def npz(name):
    return np.load(ROOT / "tests" / "fixtures" / f"recorded_{name}.npz")


def samples(rec) -> list[dict]:
    return [{"t": float(t), **dict(zip(POSE, map(float, p))), "phase": int(ph)}
            for t, p, ph in zip(rec["t"], rec["pose"], rec["phase"])]


def move(ss: list[dict], goal_from, goal_to) -> list[dict]:
    """The same demonstration made toward goal_to: every pose keeps its place in the goal frame."""
    (r1, p1), (r2, p2) = goal_from, goal_to
    out = []
    for s in ss:
        p = r2 @ r1.T @ (np.array([s["x"], s["y"], s["z"]]) - p1) + p2
        r = r2 @ r1.T @ ov_to_matrix(s["o_x"], s["o_y"], s["o_z"], s["theta"])
        out.append({**s, **dict(zip(POSE, [*map(float, p), *matrix_to_ov(r)]))})
    return out


def rescale_phase(ss: list[dict], phase: int, goal, sx: float, sy: float) -> list[dict]:
    """The phase drawn sx by sy larger in the goal frame (about its origin), at the same tool speed: the
    phase's time stretches by the path-length ratio and later samples shift."""
    rg, pg = goal
    idx = [i for i, s in enumerate(ss) if s["phase"] == phase]
    gf = np.array([rg.T @ (np.array([ss[i]["x"], ss[i]["y"], ss[i]["z"]]) - pg) for i in idx])
    big = gf * [sx, sy, 1.0]
    k = path_length(big) / path_length(gf)
    t0, t1 = ss[idx[0]]["t"], ss[idx[-1]]["t"]
    out = [dict(s) for s in ss]
    for j, i in enumerate(idx):
        p = rg @ big[j] + pg
        out[i].update(x=float(p[0]), y=float(p[1]), z=float(p[2]), t=t0 + (ss[i]["t"] - t0) * k)
    for i in range(idx[-1] + 1, len(ss)):
        out[i]["t"] = ss[i]["t"] + (t1 - t0) * (k - 1)
    return out


def goal_row(goal) -> dict:
    r, p = goal
    return dict(zip(GOAL_KEYS, [*map(float, p), *matrix_to_ov(r)]))


def write_tabular(path: Path, seqs: list[tuple[str, list[dict], dict]], recorder: str = "recorder",
                  other_rows: int = 0) -> Path:
    """seqs: (sequence id, samples, extra reading keys such as goal_* and param_*). Adds other_rows rows from
    another component, which the reader must ignore."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    base = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    rows = []
    for k, (seq, ss, extra) in enumerate(seqs):
        for s in ss:
            readings = {**{p: s[p] for p in POSE}, "phase": float(s["phase"]), **extra}
            rows.append({"sequence_id": seq, "timestamp": base + timedelta(minutes=k, seconds=s["t"]),
                         "component_name": recorder, "method_name": "Readings",
                         "payload": json.dumps({"readings": readings})})
    for i in range(other_rows):
        rows.append({"sequence_id": seqs[0][0], "timestamp": base + timedelta(seconds=i),
                     "component_name": "capture", "method_name": "Readings",
                     "payload": json.dumps({"readings": {"x": 1.0}})})
    rows.reverse()  # the reader must sort by timestamp, not trust row order
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path
