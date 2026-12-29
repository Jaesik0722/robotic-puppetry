# Text → Motion → Robot (upper body)

Goal: type a sentence ("a person waves with the right hand"), generate a human motion with a
pretrained text-to-motion model, retarget it onto the robot's upper body, check it in a
viewer using the URDF, then send the same joint trajectories to the real robot.

## 1. The robot (from `asset_fixed_miror/urdf/assembly_1.urdf`)

The robot is built from spherical groups (axes intersecting in one point), so it maps almost
1:1 to the SMPL / HumanML3D 22-joint skeleton. Measured from the URDF (zero pose, world
frame: z up, robot faces **-y**, its right arm is on **-x**: `_R` = anatomical right):

| Robot group | Joints | Geometry | SMPL joint(s) driving it |
|---|---|---|---|
| Lower spine | `base_yaw`, `base_pitch`, `base_roll` | 3 axes meet at z=0.132 (spherical) | pelvis → spine1/2 |
| Upper spine | `waist_roll`, `waist_pitch` | 2 axes meet at z=0.262 (universal), 130 mm above | spine2 → spine3 |
| Neck | `head_yaw`, `head_roll`, `head_pitch` | spherical | neck → head |
| Clavicle (×2) | `shoulder_yaw`, `shoulder_roll_1` | 2 axes meet at the bust | spine3 → collar → shoulder |
| Shoulder (×2) | `shoulder_roll`, `shoulder_pitch`, `elbow_yaw` | spherical, 130 mm outboard; `elbow_yaw` = upper-arm twist | shoulder → elbow |
| Elbow (×2) | `elbow_pitch` | hinge | elbow → wrist |

20 actuated joints. Upper arm length 0.248 m. All joints are `continuous` in the URDF: **real
joint limits are still unknown** (see open questions).

## 2. Text-to-motion model

| Model | License | Data | Output | Status |
|---|---|---|---|---|
| **MoMask** (CVPR'24) | MIT | HumanML3D | 22 joints xyz, 20 fps | **phase 1 backend**: small, fast, well tested |
| HY-Motion 1.0 Lite (Tencent, Dec 2025) | Tencent community license (non-commercial use OK for us, Taiwan) | 3000+ h, many more motion categories | own SMPL-H-like body, 52 joints (first 22 = HumanML3D order), 30 fps, max 12 s | **working** (`gen_hymotion.py`, conda env `hymotion`): text encoder runs first and is freed, peak 15.9 GB, ~5 s per batch + ~20 s model load |
| MDM (2022) | MIT | HumanML3D | 22 joints xyz | fallback |

All backends are reduced to the same interface: `joints.npy`, shape `(T, 22, 3)`, HumanML3D
joint order, y-up, metres, plus the fps. Everything downstream only reads that file, so
swapping the model does not touch the retargeting.

## 3. Retargeting approach

Per-frame optimisation ("vector IK"), warm-started from the previous frame. It matches
*directions and orientations*, not positions, so no scaling between the human and the robot
is needed:

1. Build the human chest frame (spine3, from the shoulders and spine) and the pelvis
   heading frame. Map them into the robot convention (HumanML3D: y up, faces +z → robot: z up, faces -y).
2. Targets, all expressed in the parent body frame:
   - bust orientation relative to the base ← chest orientation relative to the start heading (5 spine DOF)
   - clavicle: bust→shoulder-centre direction ← spine3→shoulder direction
   - upper arm: shoulder→elbow direction; forearm: elbow→wrist direction
   - head: neck→head direction (head yaw is not observable from 22 points → follows the chest yaw with a gain, else 0)
3. Solve the 20 DOF with `scipy.optimize.least_squares`. Costs: target errors,
   smoothness to the previous frame, a weak pull to neutral, and joint bounds.
4. Post-process: low-pass filter, resample to the controller rate, clamp velocity and acceleration.

Why not analytic per-group inverse kinematics: the optimiser handles the off-axis offsets
(the 130 mm between the clavicle and shoulder groups, the 20° tilt of the shoulder-pitch
axis) without special cases. It can be swapped for closed-form inverse kinematics later if
speed matters on the robot.

## 4. Validation

- Viewer (viser, in the browser): robot meshes from the URDF and the human skeleton side by
  side, synced with a timeline. Text box to generate new motions.
- Offline render to MP4/GIF for quick review.
- Numerical checks: direction errors per bone (degrees), joint velocities, self-collision
  between the arm meshes and the bust/base.

## 5. Layout

```
asset_fixed_miror/       robot URDF + meshes (two arms)
scripts/build_mirror.py  single-arm export -> two-arm URDF
third_party/momask/      MoMask code + checkpoints        (conda env: momask)
third_party/hymotion/    HY-Motion code + ckpts (Lite, Qwen3-8B, CLIP-L; ~20 GB) (conda env: hymotion)
.venv/                   numpy/scipy/trimesh/viser/fcl     (robot side, no torch)
t2r/
  gen_momask.py          text -> outputs/<slug>/joints.npy + meta.json   (momask env)
  gen_hymotion.py        same interface, HY-Motion -> outputs/<slug>_hy/   (hymotion env)
  robot.py               URDF parsing, FK, key points from joint-axis intersections
  retarget.py            vector IK -> robot_traj.npz ; --calibrate -> human_rest.json
  collision.py           self-collision check (FCL, mesh vs mesh)
  render.py              frames.png / preview.mp4 (human | robot)
  viewer.py              browser viewer + "generate" box (http://localhost:8080)
  export.py              robot_cmd.csv/.npz for the real robot (uses robot_limits.json)
  robot_limits.json      per-joint limits / speed / sign / offset  (TO FILL IN)
outputs/<slug>/          joints.npy, meta.json, robot_traj.npz, robot_cmd.csv, preview.mp4
```

## How to run

```bash
# 1. text -> human motion
~/anaconda3/envs/momask/bin/python t2r/gen_momask.py "a person waves with both hands" [--length 6]      # MoMask, ~2 s
~/anaconda3/envs/hymotion/bin/python t2r/gen_hymotion.py "a person waves with both hands" --length 6  # HY-Motion Lite -> ..._hy/
# 2. human -> robot
.venv/bin/python t2r/retarget.py outputs/a_person_waves_with_both_hands/
# 3. check
.venv/bin/python t2r/collision.py outputs/a_person_waves_with_both_hands/
.venv/bin/python t2r/render.py outputs/a_person_waves_with_both_hands/ --mp4
.venv/bin/python t2r/viewer.py          # or everything from the browser: http://localhost:8080
# 4. real robot stream
.venv/bin/python t2r/export.py outputs/a_person_waves_with_both_hands/
```

## 6. Steps

- [x] Two-arm URDF (mirrored arm, re-rooted at the base)
- [x] Robot joint geometry analysis (table above)
- [x] MoMask env + checkpoints; `gen_momask.py` (9 test prompts generated)
- [x] Robot FK + key points (`robot.py`)
- [x] Retargeting (`retarget.py`): direction/orientation targets, multi-start at frame 0,
      restarts when stuck, anatomical elbow range, hand-to-hand term for claps/contact
- [x] Checks on 9 prompts (wave, clap, arms up, boxing, dance, shrug, bow, look around, stand)
- [x] Self-collision check (`collision.py`)
- [x] Offline render + interactive viewer
- [x] Export with placeholder limits (`export.py`, `robot_limits.json`)
- [x] Motor map from motors.txt (ids, ranges, signs); hardware layer + player + viewer ghost/torque
- [x] Zero offsets: 2048 = reference pose (confirmed)
- [ ] Fix the inverted right-arm joints (Invert checkboxes / --flip), check the ghost while moving joints by hand
- [ ] First torque-on test, then slow playback (--speed 0.3-0.5)
- [ ] Collision avoidance inside the IK (today it is only *checked*)
- [x] Phase 2: HY-Motion Lite backend (+ model selector in the viewer); 5 prompts checked
- [ ] Try the full 1B HY-Motion model (should fit: peak was 15.9 GB with Lite)

## Results so far (10 MoMask prompts, 5 HY-Motion prompts)

- HY-Motion: same conventions as MoMask (y up, faces +z, metres), retargets with no changes;
  motions are livelier (peak joint speeds up to ~990 °/s on dance/boxing), arm errors mean
  0-13°, the clap makes the two end effectors touch (intended contact).


- Tracking error: spine/head ≈ 0-1°, arm directions mean 0-8°, max ≤ 16° (boxing, clap; the
  clap trades a few degrees of arm direction for hand contact: robot hands meet at 2.7 cm
  vs 3.0 cm for the human).
- Self-collision: 0 colliding frames except "raise both arms" (end effector touches its own
  upper arm holder in 3 frames while folding the elbow).
- Peak joint speeds: 70-400 °/s typical, ~800 °/s on boxing (elbow) -> needs the real
  velocity limits in `robot_limits.json` (export clamps them).
- Known limits: head yaw is not observable from 22 joint positions (stays near 0 relative to
  the chest); the robot's wide shoulders vs short arms make some poses look wider than the
  human's; MoMask's "stand still" prompts still fidget.

## Real robot (Dynamixel)

Bus: U2D2 on `/dev/ttyUSB0`, 1 Mbps, 20 motors (ids 1-8, 11-16, 21-26). XH540-W150 (body/arms)
and XM430-W350 (head), all in operating mode 5 (current-based position: left unchanged),
EEPROM position limits already equal to `config/motors.txt`. A full sync read takes 16 ms (FTDI
latency timer 16 ms; `echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer`
makes it ~10x faster).

```
config/motors.txt        ids, ranges, meaning of the range ends (from the user)
config/robot_map.json    URDF joint <-> motor: sign, zero_tick, range  (t2r/make_motor_map.py)
t2r/hardware.py          bus (dynamixel_sdk), FakeBus, mapping, safe Player
t2r/robot_play.py        CLI: --scan / --read / --calibrate / play (--speed, --dry-run, --fake)
t2r/viewer.py --robot /dev/ttyUSB0   ghost URDF from feedback, Torque ON/OFF (OFF at start),
                                     play selected motion on the robot, STOP
```

- Signs come from the labels in motors.txt, checked against the URDF (each label pair must
  point in opposite directions).
- zero_tick: every motor at tick 2048 = reference pose (upright, shoulders level, arms hanging
  straight down, elbows straight): CONFIRMED by the user. The URDF zero pose (elbows bent 90°)
  is therefore e.g. tick 3071 / 1024 on the elbows. `robot_play.py --calibrate` only fine-tunes.
- Wrong directions: tick "Invert" in the viewer (Motor directions) or `robot_play.py --flip ID`;
  the reference pose stays at 2048. Re-run retarget.py afterwards (motor ranges = IK limits).
- Safety: torque ON keeps the measured pose (goal clamped into the range, slow profile 20 deg/s);
  playback ramps in 3 s from the current pose at 30 deg/s, then streams at 50 Hz with per-motor
  speed caps (profile velocity); abort + hold if a joint lags > 25 deg for 0.3 s; STOP holds.
- Seen at first connection (robot unpowered): ids 4, 11, 16, 22, 24, 26 outside their range
  (22 left_collar_pitch at 3172 vs max 2600).

## 7. Open questions (needed before the real robot)

- Joint limits and the zero offset of every motor (range and sign convention of the real servos).
- Max velocity and acceleration per motor, and the control rate / interface (position stream? CSV?).
- Self-collision: which poses are physically blocked (arms through the bust/base)?
- Should the base yaw follow the human turning around (current default, `--yaw-follow 1`), or only lean and twist the torso (`--yaw-follow 0`)?
