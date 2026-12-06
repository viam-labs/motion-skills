import json
import sys

import numpy as np
import pytest

from tests.demos import ROOT, goal_row, move, npz, rescale_phase, samples, write_tabular

sys.path.insert(0, str(ROOT / "training"))
from model.training import main  # noqa: E402

from motion_skills.skill import from_dict  # noqa: E402


def drawer_goal():
    rec = npz("drawer")
    return rec["goal_R"], rec["goal_p"]


def rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def drawer_set(tmp_path):
    ss, g = samples(npz("drawer")), drawer_goal()
    other = (rot_z(40) @ g[0], g[1] + [150.0, -400.0, 60.0])  # away from the base origin, turned
    seqs = [("a", ss, goal_row(g)), ("b", move(ss, g, other), goal_row(other)),
            ("bad", ss, {})]
    return write_tabular(tmp_path / "t.parquet", seqs, other_rows=3)


def run(tmp_path, tab, like="drawer_open", skill="drawer_open_trained"):
    out = tmp_path / "out"
    code = main([f"--tabular_data_file={tab}", f"--model_output_directory={out}", f"--like='{like}'",
                 f"--skill={skill}", "--sequences_file=x", "--binary_data_file=y"])
    return code, out


def test_trains_a_skill_and_writes_only_its_outputs(tmp_path):
    code, out = run(tmp_path, drawer_set(tmp_path))
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == ["model_metrics.json", "report.json", "skill.json"]
    skill = json.loads((out / "skill.json").read_text())
    from_dict(skill)
    assert skill["name"] == "drawer_open_trained" and skill["demo"]["sequences"] == ["a", "b"]
    report = json.loads((out / "report.json").read_text())
    assert [s["sequence"] for s in report["skipped"]] == ["bad"]
    assert report["skipped"][0]["reason"].startswith("no goal in the first reading")
    seg = {s["name"]: s for s in report["segments"]}
    assert seg["pull"]["spread_mm"] < 1e-3  # the same demonstration toward two goals: identical in the goal frame
    metrics = json.loads((out / "model_metrics.json").read_text())
    assert set(metrics) == {"fit_error_mm", "spread_mm"}


def test_fewer_than_two_good_demonstrations_fails(tmp_path, capsys):
    ss = samples(npz("drawer"))
    tab = write_tabular(tmp_path / "t.parquet", [("a", ss, {}), ("b", ss, {})])
    code, out = run(tmp_path, tab)
    assert code == 1
    err = capsys.readouterr().err
    assert "at least 2 good demonstrations, got 0; skipped: a: no goal in the first reading" in err
    assert "b: no goal" in err
    assert not (out / "skill.json").exists()


def test_bad_skill_name_and_unknown_like_fail(tmp_path):
    tab = drawer_set(tmp_path)
    assert run(tmp_path, tab, skill="no/slash")[0] == 1
    assert run(tmp_path, tab, like="nope")[0] == 1


def test_out_of_range_param_and_wrong_phase_count_are_skipped(tmp_path):
    ref = np.load(ROOT / "tests" / "fixtures" / "reference_paths.npz")
    g = (np.eye(3), ref["wipe/goal_p"])
    ss = samples(npz("wipe"))
    merged = [{**s, "phase": 1 if s["phase"] == 2 else s["phase"]} for s in ss]  # press and wipe merged
    ok = {**goal_row(g), "param_w_mm": 200.0, "param_h_mm": 200.0}
    seqs = [("a", ss, ok), ("b", ss, ok), ("wide", ss, {**ok, "param_w_mm": 500.0}), ("merged", merged, ok)]
    code, out = run(tmp_path, write_tabular(tmp_path / "t.parquet", seqs), like="wipe_patch", skill="w")
    assert code == 0
    reasons = {s["sequence"]: s["reason"] for s in json.loads((out / "report.json").read_text())["skipped"]}
    assert "outside" in reasons["wide"] and "phases" in reasons["merged"]


def test_wipe_set_of_sizes(tmp_path):
    ref = np.load(ROOT / "tests" / "fixtures" / "reference_paths.npz")
    g = (np.eye(3), ref["wipe/goal_p"])
    ss = samples(npz("wipe"))
    seqs = [("w200", ss, {**goal_row(g), "param_w_mm": 200.0, "param_h_mm": 200.0}),
            ("w300", rescale_phase(ss, 2, g, 1.5, 1.0), {**goal_row(g), "param_w_mm": 300.0, "param_h_mm": 200.0})]
    code, out = run(tmp_path, write_tabular(tmp_path / "t.parquet", seqs), like="wipe_patch", skill="wipe_trained")
    assert code == 0
    report = json.loads((out / "report.json").read_text())
    assert {s["name"]: s for s in report["segments"]}["wipe"]["spread_mm"] < 3.0
