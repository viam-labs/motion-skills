# Training from several demonstrations

A Viam custom training job makes one skill from several recorded sequences. The result is an ML
model package with the same `skill.json`, which the machine config pulls in. The service does not change.

## Record a set

Each demonstration needs its own goal, so send the recorder `goal` (and `params`) after `reset` and before
`start_capture`. Vary the start pose and the goal between demonstrations.

Tag each sequence with the skill name so you can find it. Training doesn't read tags: the
dataset is the selection. Make one sequence dataset per skill from them, with the CLI or the app.

## Build and upload the script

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

## Submit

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

## What it writes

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

## Deploy the package

Add the package to the machine config as a `packages` entry, in the app's JSON editor, and point a `skills` entry at its file:

```json
"packages": [{"name": "drawer-open-skill", "package": "<org-id>/drawer-open-skill", "type": "ml_model", "version": "latest"}]
```
```json
"skills": {"drawer_open_trained": "${packages.ml_model.drawer-open-skill}/skill.json"}
```

The config key names the skill. `skills` lists it with source `config`, so a package skill is a configured
skill and `fit` can't shadow it.

## What averaging does

- **Each demonstration is prepared as `fit` does:** trimmed, split by phase, resampled to 10 ms and expressed in
  its own goal frame (a via-frame segment in its own via frame).
- **Scaled segments are normalised.** A wipe is scaled back to `like`'s demo patch (200 x 200) before
  averaging, so patches of different sizes line up. A `keep_speed` segment's duration is rescaled with it.
- **`dmp` segments:** each demonstration is fitted separately and the weights are averaged, per segment.
  `start`, `end` and the duration are averaged too, and orientations use a quaternion mean. Averaging the
  weights is the same as fitting the mean trajectory in time-normalised form.
- **`replay` segments:** each is stretched to the mean duration and averaged point by point.
- **Pressed segments** keep `like`'s z and orientation, as in `fit`.

Limits:

- Time is normalised linearly. There is no dynamic time warping, so demonstrations whose phases speed up
  and slow down in different places blur.
- World-frame segments (the drawer's `reach`, the wipe's `approach`) are averaged in world axes. They report
  fit error but no spread. Demonstrations toward cabinets facing different ways average shapes rotated against
  each other, so bends can partly cancel. The ends are pinned and the plan is still checked, but the
  path between them can differ from every demonstration.
- There is no model of variation between demonstrations: the skill is a mean.

## How many demonstrations

These are results on a simulated xArm6.

- 10 demonstrations matched 50 on pick and place, and on the drawers the demonstrations used.
- With 10, one of three drawers on a cabinet the demonstrations never used failed on every run (0 of 6). With
  50, all three opened.
- Record about 10, and more when targets will sit beyond the demonstrated area.
- Wiping was weaker: with 50 demonstrations, the taught approach alone wiped 22 of 50 patches inside the demonstrated
  sizes and 3 of 20 outside. Nearly all failures were refused at planning, before the arm moved. The joint-space
  fallback raised that to 48 of 50 and 12 of 20. See [Results](results.md#wiping-on-the-xarm6).
