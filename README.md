# Robotic Puppetry

Two ways to move a 20-DOF upper-body robot (Dynamixel):

- **Diffusion**: text → human motion (HY-Motion / MoMask) → robot joint angles → playback (one robot)
- **Teleop**: move the leader robot by hand and an identical follower robot copies it (two robots)

See [PLAN.md](PLAN.md) for the design and details.

## Installation

Requires Ubuntu, Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone git@github.com:Jaesik0722/robotic-puppetry.git
cd robotic-puppetry
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
sudo usermod -aG dialout $USER      # USB port access; log out and back in to apply
```

This is all you need for the viewer, motor control and teleoperation.

### Motion generation (optional, needs an NVIDIA GPU)

`t2r/gen_hymotion.py` uses `third_party/hymotion` and the conda environment `hymotion` (`~/anaconda3/envs/hymotion`). The weights take about 20 GB.

```bash
git clone https://github.com/Tencent-Hunyuan/HY-Motion-1.0 third_party/hymotion
cd third_party/hymotion && git lfs pull
conda create -n hymotion python=3.10 && conda activate hymotion
pip install -r requirements.txt
huggingface-cli download tencent/HY-Motion-1.0 --include "HY-Motion-1.0-Lite/*" --local-dir ckpts/tencent
huggingface-cli download openai/clip-vit-large-patch14 --local-dir ckpts/clip-vit-large-patch14
huggingface-cli download Qwen/Qwen3-8B --local-dir ckpts/Qwen3-8B
```

- Peak GPU memory was measured at 15.9 GB, so a 16 GB GPU may run out of memory.
- The HY-Motion license does not cover use in South Korea, the EU or the UK.
- To use MoMask instead, clone [momask-codes](https://github.com/EricGuo5513/momask-codes) into `third_party/momask` and follow its instructions to create the conda environment `momask`.

## Usage

```bash
.venv/bin/python t2r/viewer.py --robot /dev/ttyUSB0    # Diffusion with one real robot
.venv/bin/python t2r/viewer.py --teleop                # Teleop with two robots
.venv/bin/python t2r/viewer.py --robot fake            # try it without a robot
```

Open http://localhost:8080 and use **Mode** at the top to switch between the two modes.

**First connection**: with torque OFF, move each joint by hand and check that the robot on screen moves the same way. If it does not, change that motor under *Motor directions (invert)* in Diffusion mode.

**Diffusion**: select a motion, press *Torque ON*, then *Play selected motion on robot*. Start with a low playback speed.

**Teleop**: connect each robot through its own U2D2. All motors must be in current-based position mode (5).

1. Select the leader and follower ports and press *Connect both*.
2. Press *START teleop*. Both robots move to the base pose, then teleoperation starts.
3. Press *STOP* to make both robots hold their current pose.

## Safety

- Turning torque on **moves the robot to the base pose (all motors at 2048) in 3 seconds**, or longer if a joint has far to go. This move is not checked for collisions, so keep the area clear.
- Turning torque off makes the arms and torso **drop**. Support the robot first.
- Each leader motor has its own current threshold (`leader_ma` in `config/teleop.json`). A joint sinks if its threshold is below its gravity load. The initial values are estimates.

## Files

| Path | Purpose |
|---|---|
| `t2r/viewer.py`, `t2r/teleop_panel.py` | GUI |
| `t2r/teleop.py` | Teleoperation control (also runs from the terminal) |
| `t2r/hardware.py` | Motor communication and safe playback |
| `t2r/gen_*.py`, `t2r/retarget.py` | Motion generation and conversion to robot joints |
| `t2r/gravity.py` | Estimated gravity load per joint |
| `config/robot_map.json` | Motor directions, ranges and zero positions |
| `config/teleop.json` | Teleop ports and per-motor current thresholds |

Run the tests with `.venv/bin/python t2r/test_teleop.py`.
