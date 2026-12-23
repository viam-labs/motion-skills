# Results

Everything here ran in simulation, on [`viam-labs:mujoco-sim`](https://github.com/viam-labs/viam-mujoco-sim).
Nothing has been tested on a real arm.

## UR5e

One demonstration per skill:

| Sweep | Result |
|---|---|
| drawer_open, pose goals, 3 cabinets x 3 drawers | 9/9 opened 200 mm and held, min clearance 10 mm with the gripper's geometries (14 capsules) |
| drawer_open, visual goals (find from the reset pose, offset {x:-5, z:-3}) | 9/9 opened and held; find error 0.9 to 7.8 mm, mostly along the bar |
| wipe_patch, 6 patches 120x120 to 400x200 / 300x300 | 6/6 at 100 % coverage, contact held, 0 stops |
| drawer_rec (fitted from one new recording), pose goals | 9/9 opened and held |
| drawer_rec, visual goals | 9/9 opened and held |
| wipe_rec (fitted from one new recording), the same 6 patches | 6/6 safe, 100 % coverage, 0 stops, contact held 5/6; 400×200 is on the contact limit for the built-in skill too |

Plans took about 2.5 s.

Skills trained from several demonstrations: drawers (6 demonstrations, all 3 cabinets, starts jittered up
to 29 mm) and wiping (5 demonstrations, 120x120 to 400x200), deployed as packages:

| Sweep | Result |
|---|---|
| drawer_open_trained, pose goals, 3 cabinets x 3 drawers | 9/9 opened and held |
| drawer_open_trained, visual goals | 9/9 opened and held |
| wipe_patch_trained, the same 6 patches | 6/6 safe, 100 % coverage, 0 stops, contact held 6/6 (built-in `wipe_patch`, same session: 6/6); about 3 s faster per case |

Spread, from the reports: drawer `move_in` 2.07 mm, `pull` 2.04 mm, `retreat` 1.19 mm, all under the 5 mm
target. The `reach` fit error was 1.4 to 5.7 mm per demonstration. The wipe's spread is **10.1 mm, over the
5 mm target.** It comes from the 120x120 demonstration: the scripted wipe rounds its corners over a fixed 0.1 s,
which doesn't scale with patch size, so scaling 120 to 200 enlarges the rounding about 1.67x and its
normalised path cuts the corners (x extent 196.7 mm against about 200). The other four demonstrations are
1.8 to 4.9 mm from each other. This is real disagreement between demonstrations, which a human demonstrator
would also produce. It is a known limit, and every behaviour check above passed.

## Wiping on the xArm6

With and without the [joint-space fallback](dmp.md#docommand), using `wipe_patch` trained from 50 demonstrations. Same 70 starts
and patch sizes both times, first try only:

| Patches | Taught approach only | With the fallback |
|---|---|---|
| 120x120, 200x200, 300x200 (inside the demonstrated sizes) | 22/50 | 48/50 |
| 200x300, 200x360, 300x300, 400x200, 400x360 (outside) | 3/20 | 12/20 |

Success is at least 95 % coverage with contact held throughout. The 25 that worked before still work and don't
use the fallback. All 8 misses outside are 400 mm wide: at least 99 % covered, but the pad lost contact for part
of the wipe. Inside, one did the same, and one never started because the arm couldn't reach its start pose.
A plan that uses the fallback takes longer, up to 43 s here.
