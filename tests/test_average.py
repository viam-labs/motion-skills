import json

import numpy as np
import pytest
import pytransform3d.rotations as pr

from tests.demos import ROOT, npz, rescale_phase, samples
from motion_skills.dmp import DT, fit_position, rollout
from motion_skills.fit import (Demo, FitError, combine, fit_demos, fit_skill, ov_mean, path_err, prepare, quat_mean,
                               stretch_rows)
from motion_skills.plan import place
from motion_skills.skill import from_dict

DRAWER = json.loads((ROOT / "skills" / "drawer_open.json").read_text())


def drawer_demo(seq="a", ss=None):
    rec = npz("drawer")
    return Demo(ss if ss is not None else samples(rec), (rec["goal_R"], rec["goal_p"]), {}, seq)


def segs(skill):
    return {s["name"]: s for s in skill["segments"]}


def test_quat_mean_aligns_signs():
    q = pr.quaternion_from_axis_angle([0, 0, 1, 0.3])
    assert np.allclose(quat_mean([q, -q]), q)


def test_ov_mean_of_one_is_itself():
    ov = [0.0, 0.0, 1.0, 37.5]
    assert ov_mean([ov]) == ov


def test_stretch_rows_lines_up_different_lengths():
    def line(n):
        x = np.linspace(0, 100, n)
        return np.column_stack([x, np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.ones(n), np.zeros(n)])
    a, b = stretch_rows(line(50), 75), stretch_rows(line(100), 75)
    assert np.allclose(a[:, 0], np.linspace(0, 100, 75)) and np.allclose(b[:, 0], np.linspace(0, 100, 75))


def test_stretch_rows_same_length_is_a_copy():
    r = np.arange(14, dtype=float).reshape(2, 7)
    out = stretch_rows(r, 2)
    assert np.array_equal(out, r) and out is not r


def test_one_demo_is_fit_skill():
    a, _ = fit_skill(DRAWER, samples(npz("drawer")), drawer_demo().goal, {}, "d", "a")
    b, _ = fit_demos(DRAWER, [drawer_demo()], "d")
    assert a == b
    assert a["demo"] == {"sequences": ["a"], "like": "drawer_open"}


def test_identical_demos_give_the_one_demo_skill():
    one, _ = fit_demos(DRAWER, [drawer_demo()], "d")
    two, _ = fit_demos(DRAWER, [drawer_demo("a"), drawer_demo("b")], "d")
    for name, s in segs(one).items():
        t = segs(two)[name]
        if "poses" in s:
            assert np.allclose(s["poses"], t["poses"], atol=1e-6), name
        if "fit" in s:
            w1, w2 = s["fit"]["weights"], t["fit"]["weights"]
            w1, w2 = (w1, w2) if isinstance(w1, list) else (w1["pos"] + w1["rot"], w2["pos"] + w2["rot"])
            assert np.allclose(w1, w2), name


def test_offset_demos_average_to_the_midpoint():
    rec = npz("drawer")
    rg = rec["goal_R"]
    shifted = [{**s, **dict(zip("xyz", np.array([s["x"], s["y"], s["z"]]) + rg @ [10.0, 0, 0]))}
               for s in samples(rec)]
    a, _ = fit_demos(DRAWER, [drawer_demo()], "d")
    m, _ = fit_demos(DRAWER, [drawer_demo("a"), drawer_demo("b", shifted)], "d")
    for name in ("move_in", "pull", "retreat"):
        d = np.array(segs(m)[name]["poses"])[:, :3] - np.array(segs(a)[name]["poses"])[:, :3]
        assert np.allclose(d, [5.0, 0, 0], atol=1e-6), name
    reach_a, reach_m = segs(a)["reach"]["fit"], segs(m)["reach"]["fit"]
    assert np.allclose(reach_a["weights"]["pos"], reach_m["weights"]["pos"], atol=1e-6)  # shift-invariant
    assert np.allclose(np.array(reach_m["start"][:3]) - reach_a["start"][:3], rg @ [5.0, 0, 0], atol=1e-6)


def test_same_path_at_two_durations_gives_the_same_weights():
    t = np.arange(0, 2.0 + 1e-9, DT)
    p = np.column_stack([np.sin(t) * 100, t * 50, np.zeros_like(t)])
    slow_t = np.arange(0, 3.0 + 1e-9, DT)
    slow_p = np.column_stack([np.sin(slow_t / 1.5) * 100, slow_t / 1.5 * 50, np.zeros_like(slow_t)])
    y1, _ = rollout(fit_position(t, p, [0, 0, 1, 0], 20))
    y2, _ = rollout(fit_position(slow_t, slow_p, [0, 0, 1, 0], 20))
    pad = lambda y: np.column_stack([y, np.tile([0.0, 0.0, 1.0, 0.0], (len(y), 1))])  # stretch_rows wants pose rows
    a = stretch_rows(pad(y1), 200)[:, :3]
    b = stretch_rows(pad(y2), 200)[:, :3]
    assert np.linalg.norm(a - b, axis=1).max() < 0.5  # same path in normalised time


def test_report_lists_per_demo_errors_and_goal_frame_spread():
    _, report = fit_demos(DRAWER, [drawer_demo("a"), drawer_demo("b")], "d")
    r = {e["name"]: e for e in report}
    assert len(r["reach"]["fit_error_mm"]) == 2 and "spread_mm" not in r["reach"]  # world frame: no spread
    assert r["pull"]["spread_mm"] < 1e-6  # identical demos
    assert r["pull"]["samples"] == [r["pull"]["samples"][0]] * 2


def test_replay_spread_measures_the_path_not_the_timing():
    ss = samples(npz("drawer"))
    pull = [i for i, s in enumerate(ss) if s["phase"] == 2]  # reach 0, move_in 1, pull 2
    t0, t1 = ss[pull[0]]["t"], ss[pull[-1]]["t"]
    slow = [dict(s) for s in ss]
    for i in pull:  # same positions, retimed: the first half takes twice as long
        u = (ss[i]["t"] - t0) / (t1 - t0)
        slow[i]["t"] = t0 + (t1 - t0) * (2 * u if u < 0.5 else 1 + (u - 0.5)) / 1.5
    for i in range(pull[-1] + 1, len(ss)):
        slow[i]["t"] = ss[i]["t"] + (t1 - t0) / 3
    parts = [prepare(DRAWER, drawer_demo(q, x)) for q, x in (("a", ss), ("b", slow))]
    _, report = combine(DRAWER, parts, "d", ["a", "b"])
    spread = {e["name"]: e for e in report}["pull"]["spread_mm"]
    assert spread < 3.0  # same path: only the average's chord across a curve remains (1.41 mm); point by point it was 26.8


def test_prepare_then_combine_is_fit_demos():
    d = drawer_demo()
    assert combine(DRAWER, [prepare(DRAWER, d)], "d", ["a"]) == fit_demos(DRAWER, [d], "d")


WIPE = json.loads((ROOT / "skills" / "wipe_patch.json").read_text())
REF = np.load(ROOT / "tests" / "fixtures" / "reference_paths.npz")
WIPE_GOAL = (np.eye(3), REF["wipe/goal_p"])
WIPE_PHASE = 2  # approach 0, press 1, wipe 2


def wipe_demo(seq, w=200.0, h=200.0):
    ss = samples(npz("wipe"))
    if (w, h) != (200.0, 200.0):
        ss = rescale_phase(ss, WIPE_PHASE, WIPE_GOAL, w / 200.0, h / 200.0)
    return Demo(ss, WIPE_GOAL, {"w_mm": w, "h_mm": h}, seq)


def test_an_off_size_wipe_normalises_to_likes_demo_patch():
    base, _ = fit_demos(WIPE, [wipe_demo("a")], "w")
    big, _ = fit_demos(WIPE, [wipe_demo("b", 300.0, 200.0)], "w")
    b, g = segs(base)["wipe"]["fit"], segs(big)["wipe"]["fit"]
    assert path_err(rollout(g)[0], rollout(b)[0]) < 1.0  # the wipe weights are ill-conditioned: compare paths
    assert abs(g["duration_s"] - b["duration_s"]) < 0.05  # keep_speed: back to the demo size's duration
    assert big["params"] == WIPE["params"]


def test_an_off_size_wipe_plays_its_recorded_path():
    rec = rescale_phase(samples(npz("wipe")), WIPE_PHASE, WIPE_GOAL, 1.5, 1.0)
    skill, _ = fit_demos(WIPE, [Demo(rec, WIPE_GOAL, {"w_mm": 300.0, "h_mm": 200.0}, "b")], "w")
    start = (REF["wipe/200x200/approach_R"][0], REF["wipe/200x200/approach"][0])
    played = {x.name: x for x in place(from_dict(skill), {"w_mm": 300, "h_mm": 200}, WIPE_GOAL, start)
              if x.kind == "arm"}["wipe"].p
    ph = [s for s in rec if s["phase"] == WIPE_PHASE]
    recorded = np.array([[s["x"], s["y"], s["z"]] for s in ph])
    assert abs(len(played) * DT - (ph[-1]["t"] - ph[0]["t"])) < 0.1  # keep_speed: the recorded duration
    flat = lambda y: np.column_stack([y[:, :2], np.zeros(len(y))])  # pressed z comes from like
    assert path_err(flat(played), flat(recorded)) < 2.0


def test_wipes_of_different_sizes_average():
    skill, report = fit_demos(WIPE, [wipe_demo("a"), wipe_demo("b", 300.0, 200.0), wipe_demo("c", 120.0, 120.0)], "w")
    assert {e["name"]: e for e in report}["wipe"]["spread_mm"] < 3.0


def test_a_param_out_of_range_is_an_error():
    with pytest.raises(FitError, match="outside"):
        prepare(WIPE, wipe_demo("a", 500.0, 200.0))


def test_a_phase_shorter_than_dt_is_an_error():
    ss = samples(npz("drawer"))
    ph0 = [s for s in ss if s["phase"] == ss[0]["phase"]]
    t0 = ph0[0]["t"]
    for s in ph0:  # squeeze the first phase into less than DT, keeping its order
        s["t"] = t0 + (s["t"] - t0) * 0.001
    with pytest.raises(FitError, match="shorter than DT"):
        prepare(DRAWER, drawer_demo(ss=ss))
