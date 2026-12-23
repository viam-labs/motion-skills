"""Build skills/*.json and tests/fixtures/reference_paths.npz from viam-mujoco-sim's dmp examples (not on its main branch yet).

    uv run scripts/convert_examples.py <viam-mujoco-sim checkout>
"""

import json
import sys
from pathlib import Path

import numpy as np

from motion_skills.dmp import DT, fit_cartesian, fit_position
from motion_skills.fit import rows
from motion_skills.kinematics import matrix_to_ov

ROOT = Path(__file__).resolve().parents[1]
WIPE_PARAMS = {"w_mm": {"min": 100, "max": 400, "demo": 200}, "h_mm": {"min": 100, "max": 300, "demo": 200}}


def handle_frame(d, cabinet_frame, drawer):
    pc, rc = d.frame_pose(cabinet_frame)
    return rc, pc + rc @ np.array([d.HANDLE_OUT_MM, 0.0, d.HANDLE_Z_MM[drawer]])


def drawer(d):
    rec = json.loads(d.DEMO_FILE.read_text())
    cabinets = d.cabinets_from_config()
    demo = d.load_demo(rec)
    goal = handle_frame(d, cabinets[rec["cabinet"]], rec["drawer"])
    reach = demo["reach"]
    seg = lambda name, ph, contact: {"name": name, "kind": "replay", "frame": "goal",
                                     **({"contact": {}} if contact else {}),
                                     "poses": rows(demo[ph].p_mm, demo[ph].r, goal)}
    skill = {
        "format": 1, "name": "drawer_open", "goal": {"frame_hint": "cabinet"}, "params": {},
        "segments": [
            {"name": "reach", "kind": "dmp", "frame": "world",
             "fit": fit_cartesian(reach.t, reach.p_mm, reach.r, d.N_WEIGHTS)},
            seg("move_in", "move_in", True),
            {"name": "grab", "kind": "gripper", "action": "grab"},
            seg("pull", "pull", True),
            {"name": "release", "kind": "gripper", "action": "open"},
            seg("retreat", "retreat", False),
        ],
        "demo": {"source": "viam-mujoco-sim examples/dmp/demo_drawer.json",
                 "cabinet": rec["cabinet"], "drawer": rec["drawer"]},
    }
    # references: the example's own paths for every handle
    ex = d.fit_skill(rec, cabinets)
    ref = {"drawer/reach_start_p": reach.p_mm[0], "drawer/reach_start_R": reach.r[0]}
    for cab, i in d.handles(cabinets):
        trajs = d.plan_handle(ex, d.grasp_pose(cabinets[cab], i))
        rc, pc = handle_frame(d, cabinets[cab], i)
        ref[f"drawer/{cab}/{i}/goal_R"], ref[f"drawer/{cab}/{i}/goal_p"] = rc, pc
        for ph, tr in trajs.items():
            ref[f"drawer/{cab}/{i}/{ph}"] = tr.p_mm
    return skill, ref


def wipe(w):
    rec = json.loads(w.DEMO_FILE.read_text())
    import kinematics as k  # the examples' own copy, which loads the UR5e from the checkout
    chain = k.Chain()
    approach, press = w.approach_and_press(chain)
    corner = w.patch_to_world(np.zeros((1, 3)))[0]  # pressed flange height
    goal = (np.eye(3), corner - [0.0, 0.0, w.FLANGE_ABOVE_MM])  # on the surface
    touch = w.FLANGE_ABOVE_MM + w.PRESS_MM  # 90: pad extended, just touching
    lift = np.array([0.0, 0.0, w.PRESS_MM])
    t, p = w.load_wipe(rec)  # patch frame, z = 0 at the pressed height
    p = p + [0.0, 0.0, touch]
    ov = list(matrix_to_ov(w.R_TOOL))
    skill = {
        "format": 1, "name": "wipe_patch", "goal": {"frame_hint": "table"}, "params": WIPE_PARAMS,
        "segments": [
            {"name": "grab", "kind": "gripper", "action": "grab"},
            {"name": "approach", "kind": "dmp", "frame": "world",
             "fit": fit_cartesian(approach.t, approach.p_mm + lift, approach.r, 25)},
            {"name": "press", "kind": "replay", "frame": "goal", "contact": {"press_mm": w.PRESS_MM},
             "poses": rows(press.p_mm + lift, press.r, goal)},
            {"name": "wipe", "kind": "dmp", "frame": "goal", "contact": {"press_mm": w.PRESS_MM},
             "scale": {"x": "w_mm", "y": "h_mm"}, "keep_speed": True,
             "fit": fit_position(t, p, ov, w.N_WEIGHTS)},
            {"name": "release", "kind": "gripper", "action": "open"},
        ],
        "demo": {"source": "viam-mujoco-sim examples/dmp/demo_wipe.json"},
    }
    ex = w.fit(*w.load_wipe(rec))
    ref = {"wipe/goal_p": goal[1]}
    for W, H in w.PATCHES:
        if not (100 <= W <= 400 and 100 <= H <= 300):
            continue
        y = w.rollout(ex, W, H)
        plans = {"approach": approach.p_mm, "approach_R": np.array(approach.r), "press": press.p_mm}
        ref[f"wipe/{W}x{H}/wipe"] = w.patch_to_world(y)
        ref[f"wipe/{W}x{H}/duration_s"] = np.array((len(y) - 1) * DT)
        for name, v in plans.items():
            ref[f"wipe/{W}x{H}/{name}"] = v
    return skill, ref


def recorded(d, w):
    """Recorder-shaped rows of the demonstrations (tests/test_fit_roundtrip.py)."""
    import kinematics as k
    rec = json.loads(d.DEMO_FILE.read_text())
    t = np.array(rec["t"])
    phase = np.searchsorted([rec["pregrasp_t"], rec["grasp_t"], rec["release_t"]], t, side="right")
    np.savez_compressed(ROOT / "tests" / "fixtures" / "recorded_drawer.npz", t=t, pose=np.array(rec["pose"]),
                        phase=phase, goal_R=handle_frame(d, d.cabinets_from_config()[rec["cabinet"]], rec["drawer"])[0],
                        goal_p=handle_frame(d, d.cabinets_from_config()[rec["cabinet"]], rec["drawer"])[1])
    s = w.scripted_recording(k.Chain())  # approach + press: analytic, boundaries known
    ts = np.array(s["t"])
    keep = ts <= s["wipe_start_t"] + 1e-9
    t_ap, pose_ap = ts[keep], np.array(s["pose"])[keep]
    ph_ap = np.where(t_ap <= s["wipe_start_t"] - (w.PRESS_S - 1e-9), 0, 1)  # approach ends where the press starts
    real = json.loads(w.DEMO_FILE.read_text())
    rt = np.array(real["t"])
    win = (rt >= real["wipe_start_t"]) & (rt <= real["wipe_end_t"])
    t_w = rt[win] - rt[win][0] + t_ap[-1] + 0.02
    np.savez_compressed(ROOT / "tests" / "fixtures" / "recorded_wipe.npz",
                        t=np.concatenate([t_ap, t_w]), pose=np.vstack([pose_ap, np.array(real["pose"])[win]]),
                        phase=np.concatenate([ph_ap, np.full(win.sum(), 2)]))


def main():
    if len(sys.argv) != 2:
        print("usage: uv run scripts/convert_examples.py <viam-mujoco-sim checkout>", file=sys.stderr)
        sys.exit(2)
    checkout = Path(sys.argv[1]).expanduser().resolve()
    sys.path.insert(0, str(checkout / "examples" / "dmp"))
    import dmp_skill as d
    import wipe_skill as w

    ref = {}
    (ROOT / "skills").mkdir(exist_ok=True)
    for name, (skill, r) in {"drawer_open": drawer(d), "wipe_patch": wipe(w)}.items():
        (ROOT / "skills" / f"{name}.json").write_text(json.dumps(skill, indent=1) + "\n")
        ref.update(r)
    np.savez_compressed(ROOT / "tests" / "fixtures" / "reference_paths.npz", **ref)
    recorded(d, w)
    print("wrote", ", ".join(sorted(p.name for p in (ROOT / "skills").glob("*.json"))))


if __name__ == "__main__":
    main()
