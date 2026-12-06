import math

import numpy as np

from tests.demos import goal_row, npz, samples, write_tabular
from motion_skills.dataset import load


def goal():
    rec = npz("drawer")
    return rec["goal_R"], rec["goal_p"]


def test_reads_each_sequence_as_a_demonstration(tmp_path):
    ss = samples(npz("drawer"))
    path = write_tabular(tmp_path / "t.parquet", [("s1", ss, goal_row(goal())),
                                                   ("s2", ss, {**goal_row(goal()), "param_w_mm": 300.0})],
                         other_rows=5)
    demos, skipped = load(path)
    assert skipped == []
    assert [d.sequence for d in demos] == ["s1", "s2"]
    d = demos[0]
    assert len(d.samples) == len(ss)
    assert all(isinstance(s["phase"], int) for s in d.samples)
    assert [s["t"] for s in d.samples] == sorted(s["t"] for s in d.samples) and d.samples[0]["t"] == 0.0
    assert np.allclose(d.goal[1], goal()[1]) and np.allclose(d.goal[0], goal()[0], atol=1e-6)
    assert demos[1].params == {"w_mm": 300.0} and d.params == {}


def test_skips_bad_sequences_with_reasons(tmp_path):
    ss = samples(npz("drawer"))
    g = goal_row(goal())
    rows = [("ok", ss, g), ("nogoal", ss, {}), ("nan", ss, {**g, "goal_x": math.nan})]
    path = write_tabular(tmp_path / "t.parquet", rows)
    # a goal that changes within a sequence: write half the samples with another goal_x
    import pyarrow.parquet as pq, pyarrow as pa, json
    t = pq.read_table(path).to_pylist()
    for r in t:
        if r["sequence_id"] == "ok":
            p = json.loads(r["payload"])
            if p["readings"]["phase"] == 3.0:
                p["readings"]["goal_x"] += 1.0
                r["payload"] = json.dumps(p)
    pq.write_table(pa.Table.from_pylist(t), path)
    demos, skipped = load(path)
    assert demos == []
    reasons = {s["sequence"]: s["reason"] for s in skipped}
    assert "no goal" in reasons["nogoal"]
    assert "NaN" in reasons["nan"]
    assert "change" in reasons["ok"]


def test_other_recorder_names(tmp_path):
    path = write_tabular(tmp_path / "t.parquet", [("s1", samples(npz("drawer")), goal_row(goal()))], recorder="rec2")
    assert load(path)[0] == []
    assert len(load(path, recorder="rec2")[0]) == 1


def test_malformed_and_late_param_skip_only_that_sequence(tmp_path):
    ss = samples(npz("drawer"))
    g = goal_row(goal())
    path = write_tabular(tmp_path / "t.parquet", [("bad", ss, {**g, "goal_x": None}), ("good", ss, g)])
    demos, skipped = load(path)
    assert [d.sequence for d in demos] == ["good"]
    assert "goal_x is not a number" in skipped[0]["reason"]
    import json, pyarrow as pa, pyarrow.parquet as pq
    rows = pq.read_table(path).to_pylist()
    for r in rows:
        p = json.loads(r["payload"])
        if r["sequence_id"] == "good" and p["readings"]["phase"] == 3.0:
            p["readings"]["param_w_mm"] = 1.0
            r["payload"] = json.dumps(p)
    pq.write_table(pa.Table.from_pylist(rows), path)
    demos, skipped = load(path)
    assert demos == [] and {s["sequence"] for s in skipped} == {"bad", "good"}
