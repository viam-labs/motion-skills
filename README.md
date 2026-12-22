# motion-skills

A Viam module, `viam-labs:motion-skills`, with two models. `viam-labs:motion-skills:dmp` is a generic
service. `viam-labs:motion-skills:recorder` is a sensor that records demonstrations. The service plays Dynamic Movement Primitive skills (`skills/*.json`) on an arm, adapted to a goal pose.
A client names a skill, a goal (a pose, or an object a vision service finds) and the skill's params. The
service rolls the skill out, checks the rollout against the live machine (joint limits, clearance to
obstacles and the floor) and plays it.

This is milestone 3 of 4:

1. **M1:** play skills with pose or visual goals.
2. **M2:** an on-machine recorder and DMP fit.
3. **M3 (this repo):** a training job that averages several demonstrations, delivered as an ML model package.
4. M4: a real UR arm.

Three skills ship in `skills/`: `drawer_open` (goal frame: a cabinet), `wipe_patch` (goal frame: a
table; params `w_mm` 100 to 400 and `h_mm` 100 to 360, demo 200 x 200) and `pick_place` (goal frame: a
pad; it also needs a `via`, the position of the block to pick, see Via frame).

`pick_place` was demonstrated on a simulated xArm6 with the G2 gripper (gripper frame 176.3 mm from the
flange). Its flange heights are for that arm and gripper, so another gripper needs its own demonstrations.
It was proven with `grab_settle_s` 1.0, `min_clearance_mm` 2, `floor_z_mm` 80 and `skip_links`
`["base", "base_top"]`, which are not the defaults. `via` is the block's centre.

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
| `playback` | `waypoint_ms` (default 20), `max_joint_deg_s` (default 60) and `grab_settle_s` (default 0). A segment faster than the cap is retimed. `grab_settle_s` waits that many seconds before each gripper `grab`, so the arm settles first. It must be finite and not negative. |
| `skip_links` | Arm links left out of the obstacle clearance check (the fallback's self-collision check still includes them). Default `["base_link", "shoulder_link"]` (UR5e names). On the xArm6 set `["base", "base_top"]`. |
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
 "goal": {"source": "pose"}, "tool": "gripper geometries (14 capsules)"}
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

- Only links with capsule (or sphere) shapes are checked. Links with box or mesh shapes are not checked against
  obstacles or for self-collision. On the xArm6 the wrist and upper forearm are boxes, so keep extra room
  around the arm.
- Links in `skip_links` are not checked against obstacles. They are still checked for self-collision.
- A `tool` radius wide enough to overlap a wrist link makes every arm pose fail the self-collision check, so
  the fallback never applies.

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

## Recorder

`viam-labs:motion-skills:recorder` is a sensor. Config:

| Attribute | Meaning |
|---|---|
| `arm` | Required. The arm component's name. |
| `gripper` | The gripper's name. Without it, readings have no `jaw`. |
| `props` | Optional `{"world": "<mujoco-sim world component>", "poses": {"<alias>": "<prop name>"}}`. Aliases match `[a-z][a-z0-9_]{0,31}`. The world is a dependency. Positions are recorded in the arm's base frame. A failed prop read, or a failed read of the arm base's pose, fails the reading. |

`Readings` returns one flat map of numbers:

| Key | Value |
|---|---|
| `x`, `y`, `z`, `o_x`, `o_y`, `o_z`, `theta` | The flange pose: mm and an orientation vector, in the arm's base frame. |
| `j0`, `j1`, ... | The joint positions, one per joint, in degrees. |
| `jaw` | The gripper's `jaw` meta, when it has one. |
| `prop_<alias>_x`, `_y`, `_z` | With `props`: that prop's position from the world's `get_prop_pose`, in mm, in the arm's base frame. The recorder reads the base's pose once and keeps it until `reset`, a `goal` or a reconfigure. |
| `phase` | The mark counter. |

It takes two DoCommands. Each returns `{"phase": n}`.

- `{"mark": true}` adds one to `phase`. Send it at each phase boundary of a demonstration.
- `{"reset": true}` sets `phase` back to 0. Send it before a recording.

The counter survives a reconfigure. Any other command returns `{"error": "..."}`.

A third DoCommand, `goal` and/or `params`, stores what a demonstration was aimed at, for training:

```json
{"goal": {"pose": {"x": 35, "y": 0, "z": 390, "o_z": 1}, "frame": "cabinet-center"},
 "params": {"w_mm": 300, "h_mm": 200}}
```

Either key may come alone. `goal` is a pose goal in any frame of the machine; the recorder resolves it once to the arm's
base frame and returns `{"phase": n, ...}` with the stored columns. While set, every reading also has
`goal_x`, `goal_y`, `goal_z`, `goal_o_x`, `goal_o_y`, `goal_o_z`, `goal_theta` (mm and degrees, base frame)
and one `param_<name>` per param. `reset` clears them, so send `reset` first, then `goal`/`params`. Mixing them with
`mark` or `reset` in one command is an error, as is a bad frame or a non-finite number. Like the counter, they
survive a reconfigure. `fit` ignores these columns and takes its goal from the request.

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
segments (`pick_place` differs, see below):

- **drawer** (4 phases: reach, move_in, pull, retreat): a mark after reach, after move_in, and after
  pull, just before the jaw opens.
- **wipe** (3 phases: approach, press, wipe): a mark after approach and after press. Stop the capture
  before the wiper opens, or the settle after the release adds a phase.

The sim scripts do this: `record_demo.py` and `record_wipe.py` in the viam-mujoco-sim repo's
`examples/dmp`, with `--capture capture --recorder recorder`.

A segment may carry `"phases": [i, ...]`: the recorded phases it is fit from, counted from 0 and joined in
order. The indices must be strictly increasing, and a gap between two listed phases of one segment is bridged:
the positions are interpolated across it. Unlisted phases are dropped, and a recording may have more phases than
are listed. Either every motion segment has `phases` or none does. `pick_place` uses them:

| Phase | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Segment | dropped | `reach` | `descend` | dropped (grab) | `lift` | `transfer` | `lower` | dropped (release) | `leave` |

So a `pick_place` recording needs 8 marks. It also needs the block's position: give the recorder `props`
with the alias `block`, the skill's via prop. The position in the first reading is the demonstration's via.
## Fitting

**`fit`** reads a recorded sequence, fits a skill from it and saves it. The skill is playable at once.
It works with `pick_place` too: `like` is `pick_place`, `goal` is the pad, and the via comes from the recording.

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
 "segments": [{"name": "reach", "kind": "dmp", "samples": [175], "fit_error_mm": [1.39]},
              {"name": "move_in", "kind": "replay", "samples": [61]},
              {"name": "pull", "kind": "replay", "samples": [118]},
              {"name": "retreat", "kind": "replay", "samples": [65]}]}
```

`samples` is the number of recorded samples in the phase, after trimming. `fit_error_mm` is for `dmp`
segments only: the largest distance between the DMP's rollout and the recording. Both are lists with one entry
per demonstration, so a `fit` from one sequence has one entry. Segments in the goal or via frame also
report `spread_mm` (see below), except a pressed `replay`. The saved skill's `demo` field is `{"sequences": [...], "like": "..."}`.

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
  and the segments. With `phases`, it returns an error when a listed phase is not in the recording.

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

Use a camera policy such as ACT, through the VLA service, when the target can't be given as a pose.

Vision setup: one `viam:vision:detections-to-segments` segmenter per camera (registry module 1.4.0) over
a detector, as in `examples/sim-drawers.json`.

## Training from several demonstrations

M3 trains one skill from several recorded sequences in a Viam custom training job. The result is an ML
model package with the same `skill.json`, which the machine config pulls in. The service does not change.

### Record a set

Each demonstration needs its own goal, so send the recorder `goal` (and `params`) after `reset` and before
`start_capture`. `record_demo.py` and `record_wipe.py` in the viam-mujoco-sim repo's `examples/dmp` do this with
`--capture`, and `record_set.py` loops them:

```sh
uv run examples/dmp/record_set.py drawer <address> <key id> <key> --capture capture --recorder recorder [--n 6]
uv run examples/dmp/record_set.py wipe <address> <key id> <key> --capture capture --recorder recorder
```

`drawer` cycles cabinets and drawers with the start pose jittered up to 30 mm per axis. `wipe` records 5 patch
sizes, 120x120 to 400x200. Each sequence is tagged with the skill name. Training doesn't read tags: the
dataset is the selection. Find the sequence ids with `list_sequences`, then make a sequence dataset per skill
(`drawer-demos`, `wipe-demos`) from them, with the CLI or the app.

### Build and upload the script

```sh
scripts/build_training.sh    # dist/motion-skills-training.tar.gz
viam training-script upload --path dist/motion-skills-training.tar.gz --org-id <org-id> \
  --script-name motion-skills-dmp --version 0.1.0 --framework tensorflow --visibility private
```

The tarball holds `model/training.py`, the bundled `skills/*.json` and only the `motion_skills` modules the
training path needs (`fit`, `dmp`, `skill`, `kinematics`, `dataset`), none of which import the Viam SDK. The
script name carries the org id, `<org-id>:motion-skills-dmp`; a private script has no namespace.

The training container (`tf:2.21`) runs Python 3.11 and has no git. The package stays 3.11-compatible
and installs [viam-training-kit](https://github.com/viam-devrel/viam-training-kit) from a GitHub archive
tarball, not `git+`. Installing takes about 30 s and the whole job about 4 minutes, mostly provisioning.

### Submit

```sh
viam train submit custom from-registry --org-id <org-id> --dataset-id <dataset id> \
  --model-name drawer-open-skill --script-name <org-id>:motion-skills-dmp --version 0.1.0 \
  --container-id <tf:2.21 container id> --args like=drawer_open,skill=drawer_open_trained
```

`--container-id` is the id of the `tf:2.21` training container, not its version string. The arguments:

| Argument | Meaning |
|---|---|
| `like` | Required. The built-in skill whose layout to follow: `drawer_open`, `wipe_patch` or `pick_place`. |
| `skill` | Required. The trained skill's name, `[A-Za-z0-9_-]{1,64}`. |
| `recorder` | The recorder's component name, default `recorder`. |
| `method` | Optional. Only `dmp`, the default. Any other value fails the job. |

The job reads the readings of the `recorder` component. It skips a sequence, with the reason in
`report.json`, when the goal or a param is missing, changes mid-sequence or is NaN; when a param is outside
`like`'s range; when the phase count doesn't match `like` (for a `like` with `phases`, only when a listed phase
is not in the recording, so extra phases are fine); or, for a `like` with a `via`, when the first
reading's prop position is missing or not finite. It fails with fewer than 2 good
demonstrations. Each submit creates one new version of the model package.

### What it writes

- `skill.json`: the skill, `demo.sequences` listing the sequences used.
- `report.json`: the sequences used and skipped (with reasons) and, per segment, `samples` and
  `fit_error_mm` per demonstration (`dmp` segments), and `spread_mm` for goal-frame and via-frame segments.
  One top-level `fit_s` is the time in seconds to load the data, fit and write `skill.json`.
- `model_metrics.json`: the mean fit error and the spread per segment, shown on the model's page.

`spread_mm` is how far the demonstrations disagree: the largest path distance (max over points, nearest-point,
so timing differences don't count) of any demonstration's normalised path, in the segment's own frame, from
the average.

To run it locally on a `viam dataset export`, from the extracted tarball: `python -m model.training
--sequences_file ... --tabular_data_file ... --binary_data_file ... --model_output_directory out
--like=drawer_open --skill=drawer_open_trained`.

### Deploy the package

Add the package to the machine config as a `packages` entry, with the `add_machine_config_item` tool or by
editing the JSON, and point a `skills` entry at its file:

```json
"packages": [{"name": "drawer-open-skill", "package": "<org-id>/drawer-open-skill", "type": "ml_model", "version": "latest"}]
```
```json
"skills": {"drawer_open_trained": "${packages.ml_model.drawer-open-skill}/skill.json"}
```

The config key names the skill. `skills` lists it with source `config`, so a package skill is a configured
skill and `fit` can't shadow it.

### What averaging does

- **Each demonstration is prepared as `fit` does:** trimmed, split by phase, resampled to 10 ms and expressed in
  its own goal frame (a via-frame segment in its own via frame).
- **Scaled segments are normalised.** A wipe is scaled back to `like`'s demo patch (200 x 200) before
  averaging, so patches of different sizes line up. A `keep_speed` segment's duration is rescaled with it.
- **`dmp` segments:** each demonstration is fitted separately and the weights are averaged, per segment.
  `start`, `end` and the duration are averaged too, and orientations use a quaternion mean. Averaging the
  weights is the same as fitting the mean trajectory in time-normalised form.
- **`replay` segments:** each is stretched to the mean duration and averaged point by point.
- **Pressed segments** keep `like`'s z and orientation, as in M2.

Limits:

- Time is normalised linearly. There is no dynamic time warping, so demonstrations whose phases speed up
  and slow down in different places blur.
- World-frame segments (the drawer's `reach`, the wipe's `approach`) are averaged in world axes. They report
  fit error but no spread. Demonstrations toward cabinets facing different ways average shapes rotated against
  each other, so bends can partly cancel. The ends are pinned and the plan is still checked, so the result is
  safe, only smoother.
- There is no model of variation between demonstrations: the skill is a mean.

## How many demonstrations

These are results on a simulated xArm6.

- 10 demonstrations matched 50 on pick and place, and on the drawers the demonstrations used.
- With 10, one of three drawers on a cabinet the demonstrations never used failed on every run (0 of 6). With
  50, all three opened.
- Record about 10, and more when targets will sit beyond the demonstrated area.
- Wiping was weaker: with 50 demonstrations DMP wiped 44% of patches inside the demonstrated sizes and 15%
  outside, and nearly all failures were refused at planning, before the arm moved.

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

Trained skills (M3), from the `drawer-open-skill` model (6 demonstrations, all 3 cabinets, starts jittered up
to 29 mm) and the `wipe-patch-skill` model (5 demonstrations, 120x120 to 400x200), deployed as packages:

| Sweep | Result |
|---|---|
| drawer_open_trained, pose goals, 3 cabinets x 3 drawers | 9/9 opened and held |
| drawer_open_trained, visual goals | 9/9 opened and held |
| wipe_patch_trained, the same 6 patches | 6/6 safe, 100 % coverage, 0 stops, contact held 6/6 (M1's `wipe_patch`, same session: 6/6); about 3 s faster per case |

Spread, from the reports: drawer `move_in` 2.07 mm, `pull` 2.04 mm, `retreat` 1.19 mm, all under the 5 mm
target. The `reach` fit error was 1.4 to 5.7 mm per demonstration. The wipe's spread is **10.1 mm, over the
5 mm target.** It comes from the 120x120 demonstration: the scripted wipe rounds its corners over a fixed 0.1 s,
which doesn't scale with patch size, so scaling 120 to 200 enlarges the rounding about 1.67x and its
normalised path cuts the corners (x extent 196.7 mm against about 200). The other four demonstrations are
1.8 to 4.9 mm from each other. This is real disagreement between demonstrations, which a human demonstrator
would also produce. It is a known limit, and every behaviour check above passed.

The joint-space fallback, on the simulated xArm6 with `wipe_patch` trained from 50 demonstrations. Same 70 starts
and patch sizes with and without it, first try only:

| Patches | Taught approach only | With the fallback |
|---|---|---|
| 120x120, 200x200, 300x200 (inside the demonstrated sizes) | 22/50 | 48/50 |
| 200x300, 200x360, 300x300, 400x200, 400x360 (outside) | 3/20 | 12/20 |

Success is at least 95 % coverage with contact held throughout. The 25 that worked before still work and don't
use the fallback. All 8 misses outside are 400 mm wide: at least 99 % covered, but the pad lost contact for part
of the wipe. Inside, one did the same, and one never started because the arm couldn't reach its start pose.
A plan that uses the fallback takes longer, up to 43 s here.

## Development

```sh
uv run pytest -q    # 284 tests, no machine needed
./run.sh            # the module's entrypoint (uv run src/main.py)
```
