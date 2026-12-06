# tests/test_fit_roundtrip.py
import json
from pathlib import Path

import numpy as np

from motion_skills.dmp import rollout
from motion_skills.fit import fit_skill
from motion_skills.plan import place
from motion_skills.skill import from_dict, load

ROOT = Path(__file__).resolve().parents[1]
REF = np.load(ROOT / "tests" / "fixtures" / "reference_paths.npz")


def samples(npz):
    keys = ("x", "y", "z", "o_x", "o_y", "o_z", "theta")
    return [{"t": float(t), **dict(zip(keys, map(float, p))), "phase": int(ph)}
            for t, p, ph in zip(npz["t"], npz["pose"], npz["phase"])]


def path_err(a, b):
    """Symmetric nearest-point distance: the end trims change sample counts, so compare paths, not indices."""
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    return float(max(d.min(1).max(), d.min(0).max()))


def test_drawer_fit_reproduces_drawer_open():
    rec = np.load(ROOT / "tests" / "fixtures" / "recorded_drawer.npz")
    like = json.loads((ROOT / "skills" / "drawer_open.json").read_text())
    skill, report = fit_skill(like, samples(rec), (rec["goal_R"], rec["goal_p"]), {}, "drawer_rec", "seq")
    assert [s["name"] for s in report] == ["reach", "move_in", "pull", "retreat"]
    start = (REF["drawer/reach_start_R"], REF["drawer/reach_start_p"])
    for key in ("cabinet-center/1", "cabinet-left/0", "cabinet-right/2"):
        goal = (REF[f"drawer/{key}/goal_R"], REF[f"drawer/{key}/goal_p"])
        a = {s.name: s for s in place(from_dict(skill), {}, goal, start) if s.kind == "arm"}
        b = {s.name: s for s in place(load(ROOT / "skills" / "drawer_open.json"), {}, goal, start) if s.kind == "arm"}
        for ph in ("reach", "move_in", "pull", "retreat"):
            assert path_err(a[ph].p, b[ph].p) < 1.0, (key, ph)


def test_drawer_fit_follows_the_recording():
    rec = np.load(ROOT / "tests" / "fixtures" / "recorded_drawer.npz")
    like = json.loads((ROOT / "skills" / "drawer_open.json").read_text())
    goal = (rec["goal_R"], rec["goal_p"])
    base, _ = fit_skill(like, samples(rec), goal, {}, "d", "seq")
    moved = [{**s, "x": s["x"] + 10} for s in samples(rec)]
    shifted, _ = fit_skill(like, moved, goal, {}, "d", "seq")
    d = np.array(shifted["segments"][1]["poses"])[:, :3] - np.array(base["segments"][1]["poses"])[:, :3]
    assert np.allclose(d, rec["goal_R"].T @ [10, 0, 0], atol=1e-6)


def test_wipe_fit_reproduces_wipe_patch_and_follows_the_recording():
    rec = np.load(ROOT / "tests" / "fixtures" / "recorded_wipe.npz")
    like = json.loads((ROOT / "skills" / "wipe_patch.json").read_text())
    goal = (np.eye(3), REF["wipe/goal_p"])
    skill, _ = fit_skill(like, samples(rec), goal, {"w_mm": 200, "h_mm": 200}, "wipe_rec", "seq")
    got = {s["name"]: s for s in skill["segments"]}
    ref = {s["name"]: s for s in like["segments"]}
    assert got["press"]["poses"] == ref["press"]["poses"]
    assert got["wipe"]["fit"]["start"][2] == ref["wipe"]["fit"]["start"][2]
    assert got["wipe"]["fit"]["weights"] != ref["wipe"]["fit"]["weights"]  # refitted, not copied
    moved = [{**s, "x": s["x"] + 10} if s["phase"] == 2 else s for s in samples(rec)]
    shifted, _ = fit_skill(like, moved, goal, {"w_mm": 200, "h_mm": 200}, "wipe_rec", "seq")
    sw = {s["name"]: s for s in shifted["segments"]}["wipe"]["fit"]
    assert abs(sw["start"][0] - got["wipe"]["fit"]["start"][0] - 10) < 1e-6
    yw, _ = rollout(got["wipe"]["fit"])
    rw, _ = rollout(ref["wipe"]["fit"])
    flat = lambda y: np.column_stack([y[:, :2], np.zeros(len(y))])
    assert path_err(flat(yw), flat(rw)) < 1.0
    start = (REF["wipe/200x200/approach_R"][0], REF["wipe/200x200/approach"][0])
    params = {"w_mm": 200, "h_mm": 200}
    ya = {x.name: x for x in place(from_dict(skill), params, goal, start) if x.kind == "arm"}["approach"].p
    ra = {x.name: x for x in place(load(ROOT / "skills" / "wipe_patch.json"), params, goal, start) if x.kind == "arm"}["approach"].p
    assert path_err(ya, ra) < 1.0  # through place: the world-frame rollout's start and end are pinned, as at play time


def test_pressed_wipe_keeps_likes_orientation():
    # contact tilts the recorded tool; a pressed segment takes its orientation from like, as it does z
    rec = np.load(ROOT / "tests" / "fixtures" / "recorded_wipe.npz")
    like = json.loads((ROOT / "skills" / "wipe_patch.json").read_text())
    tilted = [{**s, "theta": s["theta"] + 30} if s["phase"] == 2 else s for s in samples(rec)]
    skill, _ = fit_skill(like, tilted, (np.eye(3), REF["wipe/goal_p"]), {"w_mm": 200, "h_mm": 200}, "w", "seq")
    got = {s["name"]: s for s in skill["segments"]}["wipe"]["fit"]["orientation"]
    ref = {s["name"]: s for s in like["segments"]}["wipe"]["fit"]["orientation"]
    assert got == ref
