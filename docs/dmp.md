# `viam-labs:motion-skills:dmp`

A generic service that plans, checks and plays skills on an arm. A skill is a Dynamic Movement Primitive (DMP)
recording that adapts to a goal pose.

## Built-in skills

Three skills ship with the module. They are recordings from simulated arms, and they store the flange's path,
so they only fit a tool of the same length. For anything else, use them as the `like` of
[your own recording](recording.md).

| Skill | Goal frame | Params | Recorded on |
|---|---|---|---|
| `drawer_open` | a cabinet | none | UR5e, Robotiq 2F-85 |
| `wipe_patch` | a table | `w_mm` 100 to 400, `h_mm` 100 to 360 (demo 200 x 200) | UR5e, a spring-loaded wiper pad 70 mm from the flange |
| `pick_place` | a pad, plus a `via`: the centre of the block to pick | none | xArm6, G2 gripper (gripper frame 176.3 mm from the flange) |

`pick_place` was tested with `grab_settle_s` 1.0, `min_clearance_mm` 2, `floor_z_mm` 80 and `skip_links`
`["base", "base_top"]`, which are not the defaults.

## Config

Example service configs are in [`examples/`](../examples): `sim-drawers.json` (with a visual goal) and `sim-wipe.json`.

Every `plan` and `run` reads the arm's `GetKinematics`. It must return Viam's SVA format, with only revolute joints
in one chain. URDF, DH, prismatic joints and branches are refused with an error.

| Attribute | Meaning |
|---|---|
| `arm` | Required. The arm component's name. |
| `gripper` | The gripper's name. Required if a configured skill has gripper segments. |
| `skills` | Your name for each skill, mapped to a built-in skill (`drawer_open`, `wipe_patch`, `pick_place`) or the path of a skill file (with a `/` or ending in `.json`). A bad file or unknown name fails the config. |
| `obstacles` | Names of components or services whose `GetGeometries` are obstacles (boxes and capsules only). |
| `floor_z_mm` | World z of the floor, default 0. |
| `min_clearance_mm` | Smallest allowed clearance, default 10. The xArm6's wrist comes within about 3 mm of the table on some `wipe_patch` approaches, which the default refuses. If the skill has a [joint-space fallback](#docommand), as the built-in `wipe_patch` does, the planner then tries the joint move. |
| `playback` | `waypoint_ms` (default 20), `max_joint_deg_s` (default 60) and `grab_settle_s` (default 0). A segment faster than the cap is retimed. `grab_settle_s` waits that many seconds before each gripper `grab`, so the arm settles first. It must be finite and not negative. |
| `skip_links` | Arm links left out of the obstacle clearance check (the fallback's self-collision check still includes them). Default `["base_link", "shoulder_link"]` (UR5e names). On the xArm6 set `["base", "base_top"]`. List every link that sits on the floor or its mount, or each plan is refused for the floor. |
| `vision` | Vision services a visual goal may use. They are dependencies. |
| `recorder` | The recorder sensor's name. Required for `fit`. |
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
{"drawer_open": {"goal": {"frame_hint": "cabinet"}, "params": {}, "segments": ["reach", "move_in", "grab", "pull", "release", "retreat"],
                 "via": null, "source": "config"},
 "wipe_patch": {"goal": {"frame_hint": "table"},
                "params": {"w_mm": {"min": 100, "max": 400, "demo": 200}, "h_mm": {"min": 100, "max": 360, "demo": 200}},
                "segments": ["grab", "approach", "press", "wipe", "release"], "via": null, "source": "config"}}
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
 "failed": [], "fallback": null, "retimed": {}, "closest_mm": 12.3,
 "goal": {"source": "pose"}, "tool": "gripper geometries (14 capsules)", "unchecked_links": []}
```

**`run`** plans, and if every check passes, plays: arm segments as one `MoveThroughJointPositions` per
run of consecutive arm segments, gripper segments between them. It returns the plan result plus
`moves` (per move: `segments`, `duration_s`, `end_error_mm`) and `warnings`. A plan that fails is not
played. A failure mid-run stops the arm and returns `ok: false`, `error` and `segments`. One run at a
time: a second returns `a run is in progress`. `run` also refuses to move if a joint is more than 1 degree
from where it was when planning started (the arm moved while planning). Same arguments as `plan`. A `run` that played also returns
`plan_ms`, the time from the request to the start of playback.

**Via frame.** A skill with a top-level `"via": {"prop": "<name>"}`, like `pick_place`, has segments with
`"frame": "via"`. They sit on a second pose, such as where an object is. `plan` and `run` then require a
`via` field next to `goal`, a pose in a frame: `"via": {"pose": {...}, "frame": "..."}`, where `frame`
defaults to `world`. It takes a pose only, not a visual goal. Missing coordinates default to 0, like a
goal's. A missing `pose`, or a value in it that is not a finite number, is refused with an error. A skill without `via` refuses the field. Only the
via's position is used: the via frame is the goal's rotation at the via position, and a rotation in the
`via` request is ignored.

**Joint-space fallback.** A segment with `"fallback": "joint"`, like `wipe_patch`'s `approach`, has a
second way to get there. It is allowed only on a skill's first motion, and only if that is a `dmp` in the
`world` frame. `"joint"` is the only value. `plan` and `run` always try the taught approach first. Only if that
plan fails a check do they replace the approach with a move in joint space, a straight line between joint
positions. They try arm poses at the approach's end, smallest move first, and use the first it finds whose whole
plan passes. A pose is also skipped if the arm would collide with itself anywhere in the plan. If none passes,
you get the taught plan's failures. `plan` and `run` return `fallback`: the replaced segment's name, or `null`.
On a fallback plan only the tool may touch the object the goal belongs to; the arm's links must keep
`min_clearance_mm` from it too.

**The joint move goes where nobody demonstrated.** A joint can swing over 200 degrees, and the approach may
take longer. List everything within the arm's reach in `obstacles`, and know what is checked:

- Links shaped as capsules, spheres or boxes are checked, and a cylinder is checked as the box around it. A link
  shape that can't be used, such as a mesh, is left out of every check, and `plan` and `run` name its link in
  `unchecked_links`.
- Links in `skip_links` are not checked against obstacles. They are still checked for self-collision.
- A `tool` radius wide enough to overlap a link other than the one it is mounted on makes every arm pose fail the
  self-collision check, so the fallback never applies. How wide is too wide depends on the
  arm's wrist. With a tool starting at the flange, a 50 mm radius overlaps another link in every pose on the Lite6,
  xArm850 and CR10A, and 35 mm already does on the xArm850. On the Lite6 a 20 mm one mostly doesn't.
- Some arm models have links that overlap in ordinary poses, such as the ViperX 300's base and upper arm. The
  self-collision check then rejects every joint move, so the fallback can't be used on those arms.

A skill from `fit`, training or `export` keeps the line from the skill it came from. A skill fitted or trained
before `wipe_patch` had it needs `"fallback": "joint"` added to its `approach` by hand.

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

`fit` and `export` are in [Recording and fitting](recording.md).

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
5 mm proud of its axis, and the camera sees its top, so our simulated runs use `{"x": -5, "z": -3}`.

Recommended pattern: `find` from a clear view, then `run` a pose goal at `in_frame`. At the ready pose
the arm can hide low handles from the camera, so look from the reset pose first.

Use a camera policy such as ACT, through the VLA service, when the target can't be given as a pose.

Vision setup: one `viam:vision:detections-to-segments` segmenter per camera (registry module 1.4.0) over
a detector, as in [`examples/sim-drawers.json`](../examples/sim-drawers.json).
