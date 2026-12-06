# motion-skills

A Viam module, `viam-labs:motion-skills`, with one model, `viam-labs:motion-skills:dmp`, a generic
service. It plays Dynamic Movement Primitive skills (`skills/*.json`) on an arm, adapted to a goal pose.
A client names a skill, a goal (a pose, or an object a vision service finds) and the skill's params. The
service rolls the skill out, checks the rollout against the live machine (joint limits, clearance to
obstacles and the floor) and plays it.

This is milestone 1 of 4:

1. **M1 (this repo):** play skills with pose or visual goals.
2. M2: an on-machine recorder and DMP fit.
3. M3: a training script and an ML model package.
4. M4: a real UR arm.

Two skills ship in `skills/`: `drawer_open` (goal frame: a cabinet) and `wipe_patch` (goal frame: a
table; params `w_mm` 100 to 400 and `h_mm` 100 to 300, demo 200 x 200).

## Config

Sim configs are in [`examples/`](examples): `sim-drawers.json` and `sim-wipe.json`. Replace the
`/ABSOLUTE/PATH/TO/motion-skills` placeholders.

| Attribute | Meaning |
|---|---|
| `arm` | Required. The arm component's name. |
| `gripper` | The gripper's name. Required if a configured skill has gripper segments. |
| `skills` | Skill name to path of a skill file. A bad file fails the config. |
| `obstacles` | Names of components or services whose `GetGeometries` are obstacles (boxes and capsules only). |
| `floor_z_mm` | World z of the floor, default 0. |
| `min_clearance_mm` | Smallest allowed clearance, default 10. |
| `playback` | `waypoint_ms` (default 20) and `max_joint_deg_s` (default 60). A segment faster than the cap is retimed. |
| `vision` | Vision services a visual goal may use. They are dependencies. |
| `tool` | Optional `{length_mm, radius_mm}`: one capsule for the tool, instead of the gripper's geometries. |

Without `tool`, the tool shape comes from the gripper's `GetGeometries`. Each box and mesh is fitted with
a capsule (a mesh from its vertices, so it must be an ASCII PLY). When the gripper serves both `:open`
and `:closed` shapes, only the open ones are used. If it serves none, the plan fails and asks for `tool`.

## DoCommand

Errors come back as results, not raised exceptions: `{"ok": false, "error": "..."}`, and for a goal that
can't be met or a plan that fails its checks, a `failed` list of `{check, segment, t_s, detail}`.

**`skills`** lists the configured skills.

```json
{"skills": {}}
```
```json
{"drawer_open": {"goal": {"frame_hint": "cabinet"}, "params": {}, "segments": ["reach", "move_in", "grab", "pull", "release", "retreat"]},
 "wipe_patch": {"goal": {"frame_hint": "table"},
                "params": {"w_mm": {"min": 100, "max": 400, "demo": 200}, "h_mm": {"min": 100, "max": 300, "demo": 200}},
                "segments": ["grab", "approach", "press", "wipe", "release"]}}
```

**`plan`** plans and checks the rollout without moving.

```json
{"plan": {"skill": "wipe_patch", "params": {"w_mm": 300, "h_mm": 300},
          "goal": {"pose": {"x": 0, "y": 0, "z": 0, "o_z": 1}, "frame": "table"}}}
```
```json
{"ok": true, "duration_s": 16.4,
 "checks": {"reach": {"ok": true}, "limits": {"ok": true}, "flip": {"ok": true}, "speed": {"ok": true},
            "continuity": {"ok": true}, "clearance": {"ok": true, "closest_mm": 12.3}},
 "failed": [], "retimed": {}, "closest_mm": 12.3,
 "goal": {"source": "pose"}, "tool": "gripper geometries (14 capsules)"}
```

**`run`** plans, and if every check passes, plays: arm segments as one `MoveThroughJointPositions` per
run of consecutive arm segments, gripper segments between them. It returns the plan result plus
`moves` (per move: `segments`, `duration_s`, `end_error_mm`) and `warnings`. A plan that fails is not
played. A failure mid-run stops the arm and returns `ok: false`, `error` and `segments`. One run at a
time: a second returns `a run is in progress`. Same arguments as `plan`.

**`stop`** cancels a run and stops the arm. Returns `{"ok": true}`. The run in progress returns
`{"ok": false, "error": "stopped"}`.

**`find`** shows where a visual goal finds its object, from the current view, without planning or moving.
`in_frame` is the found point in the goal's frame.

```json
{"find": {"goal": {"vision": "handle-finder", "camera": "scene-cam", "label": "handle",
                   "frame": "cabinet-center", "front": "+x", "near": {"x": 35, "y": 0, "z": 210},
                   "within_mm": 50, "offset": {"x": -5, "z": -3}}}}
```
```json
{"ok": true, "goal": {"source": "vision", "pose": {"x": 612.4, "y": -80.1, "z": 205.0}, "distance_mm": 4.2},
 "in_frame": {"x": 31.0, "y": 0.9, "z": 208.1}}
```

`pose` is in the arm's base frame, `in_frame` in the goal's `frame`.

## Goals

A **pose goal** is `{"pose": {x, y, z, o_x, o_y, o_z, theta}, "frame": "..."}`: mm and an orientation
vector, in a frame of the machine (default `world`). The skill is placed at that pose.

A **visual goal** has these fields:

| Field | Meaning |
|---|---|
| `vision` | A vision service from the config's `vision` list. |
| `camera` | The camera to take object point clouds from. |
| `label` | The detection label to look for. |
| `frame` | The goal's frame, which the found point is expressed in. |
| `near` | `{x, y, z}` in `frame`: the expected position. The nearest object to it is chosen. |
| `within_mm` | How far from `near` an object may be, default 100. |
| `front` | `+x`, `-x`, `+y`, `-y`, `+z` or `-z`, an axis of `frame`. The centre is the mean of the points in the object's front 10 mm layer along that axis, not of all its points. |
| `offset` | `{x, y, z}` mm in `frame`, added to the found centre: a calibration for the estimator's bias. |

`offset` example: a drawer handle is a 7.5 mm radius bar seen from above. Its visible front sits about
5 mm proud of its axis, and the camera sees its top, so the sweeps use `{"x": -5, "z": -3}`.

Recommended pattern: `find` from a clear view, then `run` a pose goal at `in_frame`. At the ready pose
the arm can hide low handles from the camera, so look from the reset pose first.

Vision setup: one `viam:vision:detections-to-segments` segmenter per camera (registry module 1.4.0) over
a detector, as in `examples/sim-drawers.json`.

## Acceptance

On the `viam-labs:mujoco-sim` UR5e cells in the viam-mujoco-sim repo's `examples/dmp`:

| Sweep | Result |
|---|---|
| drawer_open, pose goals, 3 cabinets x 3 drawers | 9/9 opened 200 mm and held, min clearance 10 mm with the gripper's geometries (14 capsules) |
| drawer_open, visual goals (find from the reset pose, offset {x:-5, z:-3}) | 9/9 opened and held; find error 0.9 to 7.8 mm, mostly along the bar |
| wipe_patch, 6 patches 120x120 to 400x200 / 300x300 | 6/6 at 100 % coverage, contact held, 0 stops |

Plans take about 2.5 s on the sim, using vectorised clearance checks.

## Development

```sh
uv run pytest -q    # 117 tests, no machine needed
./run.sh            # the module's entrypoint (uv run src/main.py)
```
