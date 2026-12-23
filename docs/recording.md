# Recording and fitting: `viam-labs:motion-skills:recorder`

Record one demonstration, then fit a skill from it on the machine. To average several demonstrations, see
[Training](training.md).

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
the registry module's version as you like. The `...` stands for your skills.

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
report `spread_mm` (see [Training](training.md#what-it-writes)), except a pressed `replay`. The saved skill's `demo` field is `{"sequences": [...], "like": "..."}`.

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

Fitted skills are files in `$VIAM_MODULE_DATA/skills/<name>.json`. That is usually
`~/.viam/module-data/<part id>/motion-skills/skills`. They load at startup and on reconfigure. A file
that is invalid, or that has a configured skill's name, is logged and skipped.

**Removing the module from the machine config deletes that directory, and the fitted skills with it.**
`export` them first and keep the JSON.
