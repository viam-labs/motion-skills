# motion-skills

Teach a robot arm a motion by showing it once, then replay it at a new goal. `viam-labs:motion-skills` is a
[Viam](https://www.viam.com) module that records a demonstration, turns it into a skill, checks each run
against the machine's joint limits and obstacles, and plays it.

> **Experimental, and tested only in simulation.** Read [Safety](#safety) before you use it on a real arm.

| Model | API | What it does |
|---|---|---|
| [`viam-labs:motion-skills:dmp`](docs/dmp.md) | generic service | Plans, checks and plays skills at a pose, or at an object a vision service finds. Fits new skills. |
| [`viam-labs:motion-skills:recorder`](docs/recording.md) | sensor | Records the arm and gripper during a demonstration. |

It suits motions with a clear goal pose: opening a drawer, wiping a patch, picking and placing. If the target
can't be given as a pose, use a camera policy such as ACT instead.

## Quick start

You need an arm and a gripper on a Viam machine, both in the frame system. The arm must report its kinematics in
Viam's SVA format, with only revolute joints, and support `MoveThroughJointPositions`.

1. Add the module and service to the machine's config. This one uses the built-in `drawer_open`:

   ```json
   {
    "modules": [
     {"type": "registry", "name": "viam-labs_motion-skills", "module_id": "viam-labs:motion-skills", "version": "latest"}
    ],
    "services": [
     {"name": "skills", "api": "rdk:service:generic", "model": "viam-labs:motion-skills:dmp",
      "attributes": {
       "arm": "arm",
       "gripper": "gripper",
       "skills": {"drawer_open": "drawer_open"},
       "obstacles": ["cabinet"],
       "floor_z_mm": 0
      }}
    ]
   }
   ```

   List everything within the arm's reach in `obstacles`. `skip_links` defaults to the UR5e's base links; other
   arms need their own names.

2. Plan first. This never moves the arm:

   ```json
   {"plan": {"skill": "drawer_open", "goal": {"pose": {"x": 35, "y": 0, "z": 390, "o_z": 1}, "frame": "cabinet"}}}
   ```

   The goal is the drawer's handle, in the cabinet's frame. If a check fails, `failed` says which one, where and why.

3. When the plan is `ok`, send the same request as `run`. `{"stop": {}}` stops the arm.

The [built-in skills](docs/dmp.md#built-in-skills) were recorded with particular grippers, so for your own arm,
[record your own demonstration](docs/recording.md).

## Safety

`run` moves the arm. The checks reduce risk, but they don't replace an emergency stop, a slow first run or
keeping people clear.

- **Nothing here has run on a real arm.** See the [simulated results](docs/results.md), including the failures.
- **Only obstacles you list are checked**, plus the floor. Obstacles must be boxes or capsules.
- **Some arm links may not be checked.** `skip_links` are left out of the obstacle check. A link shape that can't be
  used, such as a mesh, is left out of every check, and its link is named in the result's `unchecked_links`.
- **`wipe_patch` can take a path nobody demonstrated.** If the taught approach fails its checks, it may swing a
  joint over 200 degrees instead. See [Joint-space fallback](docs/dmp.md#docommand).
- **The arm may touch what the goal belongs to**, such as the table it wipes, because the skill needs contact there.
- The path is checked once, before the arm moves. Nothing watches for new obstacles during a run.

## More

- [Service reference](docs/dmp.md): config, commands, goals and built-in skills
- [Recording and fitting](docs/recording.md): make a skill from one demonstration
- [Training](docs/training.md): average several demonstrations in a Viam training job
- [Results](docs/results.md): what worked in simulation and what didn't

## Development

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.12 itself.

```sh
uv run --with pytest-xdist pytest -q -n auto    # no machine needed
./run.sh                                        # the entrypoint viam-server runs
```

To run your checkout on a machine, add it as a local module whose `executable_path` is `run.sh`. To release, push a
plain semver tag such as `0.4.0`: GitHub Actions tests it and publishes it to the registry.

## License

[Apache-2.0](LICENSE). The test fixtures include third-party files, listed in [NOTICE](NOTICE).
