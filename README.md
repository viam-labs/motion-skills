# motion-skills

A Viam module, `viam-labs:motion-skills`, with two models. `viam-labs:motion-skills:dmp` is a generic
service. `viam-labs:motion-skills:recorder` is a sensor that records demonstrations. The service plays Dynamic Movement Primitive skills (`skills/*.json`) on an arm, adapted to a goal pose.
A client names a skill, a goal (a pose, or an object a vision service finds) and the skill's params. The
service rolls the skill out, checks the rollout against the live machine (joint limits, clearance to
obstacles and the floor) and plays it.

This is milestone 2 of 4:

1. **M1:** play skills with pose or visual goals.
2. **M2 (this repo):** an on-machine recorder and DMP fit.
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

## Recorder

`viam-labs:motion-skills:recorder` is a sensor. Config:

| Attribute | Meaning |
|---|---|
| `arm` | Required. The arm component's name. |
| `gripper` | The gripper's name. Without it, readings have no `jaw`. |

`Readings` returns one flat map of numbers:

| Key | Value |
|---|---|
| `x`, `y`, `z`, `o_x`, `o_y`, `o_z`, `theta` | The flange pose: mm and an orientation vector, in the arm's base frame. |
| `j0`, `j1`, ... | The joint positions, one per joint, in degrees. |
| `jaw` | The gripper's `jaw` meta, when it has one. |
| `phase` | The mark counter. |

It takes two DoCommands. Each returns `{"phase": n}`.

- `{"mark": true}` adds one to `phase`. Send it at each phase boundary of a demonstration.
- `{"reset": true}` sets `phase` back to 0. Send it before a recording.

The counter survives a reconfigure. Any other command returns `{"error": "..."}`.

## Recording

A recording is a data capture sequence of the recorder's readings at 50 Hz. Two more resources run it:
the registry's capture-control sensor and the data manager. Add these to the machine, next to the
recorder and the service:

```json
{
 "modules": [
  {"type": "registry", "name": "viam_capture-control", "module_id": "viam:capture-control", "version": "latest"}
 ],
 "components": [
  {"name": "recorder", "api": "rdk:component:sensor", "model": "viam-labs:motion-skills:recorder",
   "attributes": {"arm": "arm", "gripper": "gripper"}},
  {"name": "capture", "api": "rdk:component:sensor", "model": "viam:capture-control:capture-control-sensor",
   "attributes": {"resources": [{"resource_name": "recorder", "method": "Readings"}]}}
 ],
 "services": [
  {"name": "data", "api": "rdk:service:data_manager", "model": "rdk:builtin:builtin",
   "attributes": {"capture_control_sensor": {"name": "capture", "key": "overrides"}, "sync_interval_mins": 0.1},
   "depends_on": ["capture"]},
  {"name": "skills", "api": "rdk:service:generic", "model": "viam-labs:motion-skills:dmp",
   "attributes": {"arm": "arm", "gripper": "gripper", "recorder": "recorder", "skills": {"...": "..."}}}
 ]
}
```

Give the recorder no `capture_methods`: the capture-control sensor switches its capture on and off. Pin
the registry module's version as you like. The `...` stands for the skills of `examples/`.

The capture sensor's DoCommands open and close a sequence:

```json
{"start_capture": {"frequency_hz": 50, "tags": ["drawer_rec"]}}
```
```json
{"stop_capture": {}}
```

To record a demonstration:

1. Send the recorder `reset`.
2. Send the capture sensor `start_capture`, then wait 0.5 s. The data manager turns the capture on about
   100 ms later.
3. Run the demonstration. Send the recorder `mark` at each phase boundary.
4. Send the capture sensor `stop_capture`.
5. Wait for the sync, about 2 minutes with `sync_interval_mins` 0.1. Then `fit`. `fit` never waits.

`fit` matches phases to the motion segments (`dmp` and `replay`) of the skill named in `like`, in order.
Gripper segments are not phases. The counts must match, so put one mark at each boundary between motion
segments:

- **drawer** (4 phases: reach, move_in, pull, retreat): a mark after reach, after move_in, and after
  pull, just before the jaw opens.
- **wipe** (3 phases: approach, press, wipe): a mark after approach and after press. Stop the capture
  before the wiper opens, or the settle after the release adds a phase.

The sim scripts do this: `record_demo.py` and `record_wipe.py` in the viam-mujoco-sim repo's
`examples/dmp`, with `--capture capture --recorder recorder`.

## Fitting

**`fit`** reads a recorded sequence, fits a skill from it and saves it. The skill is playable at once.

Drawer:

```json
{"fit": {"sequence": "<id>", "skill": "drawer_rec", "like": "drawer_open",
         "goal": {"pose": {"x": 35, "y": 0, "z": 390, "o_z": 1}, "frame": "cabinet-center"}}}
```

Wipe:

```json
{"fit": {"sequence": "<id>", "skill": "wipe_rec", "like": "wipe_patch",
         "goal": {"pose": {"x": 0, "y": 0, "z": 0, "o_z": 1}, "frame": "table"},
         "params": {"w_mm": 200, "h_mm": 200}}}
```

The result, for `drawer_rec`:

```json
{"ok": true, "skill": "drawer_rec", "path": "/.../skills/drawer_rec.json",
 "segments": [{"name": "reach", "kind": "dmp", "samples": 175, "fit_error_mm": 1.39},
              {"name": "move_in", "kind": "replay", "samples": 61},
              {"name": "pull", "kind": "replay", "samples": 118},
              {"name": "retreat", "kind": "replay", "samples": 65}]}
```

`samples` is the number of recorded samples in the phase, after trimming. `fit_error_mm` is for `dmp`
segments only: the largest distance between the DMP's rollout and the recording.

Rules:

- `like` names a loaded skill. Its segment layout is copied, with its gripper segments, `params` limits
  and goal frame. The recording gives the motions.
- `goal` is where the demonstration's goal was, as a pose in a frame. Pose goals only: a visual goal
  would find the handle where the open drawer left it.
- `params` gives the demonstrated values, such as `w_mm`. Each defaults to the `like` skill's `demo`.
- `skill` matches `[A-Za-z0-9_-]{1,64}`. It is also the file name.
- A configured skill is never shadowed: a `skill` that is in `skills` in the config is an error. A
  fitted skill is replaced only with `"overwrite": true`.
- A pressed segment (`contact.press_mm`) keeps `like`'s z and orientation, because contact tilts the
  recorded tool. A pressed `replay` is copied from `like`, so the fit goal must be the point where
  the press lands.
- If the data hasn't synced (no samples, or the last sample more than 1 s before the sequence's end),
  `fit` returns an error and says how far behind it is. Try again later.
- If the phase count differs from the motion-segment count, `fit` returns an error naming both counts
  and the segments.

`fit` reads the data with the module's own machine credentials. No extra key config is needed.

**`export`** returns a skill's JSON, as a result.

```json
{"export": "drawer_rec"}
```

`skills` lists each skill's `source`: `config` or `fitted`.

### Where fitted skills live

Fitted skills are files in `$VIAM_MODULE_DATA/skills/<name>.json`. On the sim that was
`~/.viam/module-data/<part id>/motion-skills/skills`. They load at startup and on reconfigure. A file
that is invalid, or that has a configured skill's name, is logged and skipped.

**Removing the module from the machine config deletes that directory, and the fitted skills with it.**
`export` them first and keep the JSON.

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
| drawer_rec (fitted from one recording), pose goals | 9/9 opened and held |
| drawer_rec, visual goals | 9/9 opened and held |
| wipe_rec (fitted from one recording), the same 6 patches | 6/6 safe, 100 % coverage, 0 stops, contact held 5/6; 400×200 is on the contact limit for M1's skill too |

Plans take about 2.5 s on the sim, using vectorised clearance checks.

## Development

```sh
uv run pytest -q    # 156 tests, no machine needed
./run.sh            # the module's entrypoint (uv run src/main.py)
```
