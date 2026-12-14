# K1 walk

A walking policy for the Booster K1 humanoid that follows velocity commands
(forward, sideways, turn). Plain PPO with reward shaping only: no motion data,
no AMP, no imitation. It trains with [mjlab](https://github.com/mujocolab/mjlab)
on MuJoCo 4 / MuJoCo Warp (GPU) and runs in plain CPU MuJoCo 4 afterwards.

The task design follows B-Human's K1 walk; the robot model comes from Team
Whirlwind's booster_mjlab. See [Where it comes from](#where-it-comes-from).

```
k1-walk/
├── train.py          train a policy (writes logs/<run>/policy.onnx)
├── play.py           run a policy in the MuJoCo viewer and steer it
├── k1_walk/          the mjlab task: env, commands, gait clock, rewards, PPO settings
├── pyproject.toml    dependencies (uv)
└── uv.lock           exact, tested versions
```

## Setup

You need:

* **Linux x86_64** for training (an NVIDIA GPU, see below). `play.py` also runs
  on macOS and in WSL.
* **[uv](https://docs.astral.sh/uv/)**, which installs Python 3.13 and every
  package for you:
  ```sh
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
* **git** (uv fetches mjlab and booster_mjlab from GitHub).

Then, in this folder:

```sh
uv sync
```

This creates `.venv/` with the exact versions in `uv.lock`: Python 3.13,
MuJoCo 4.0.1, mjlab (pinned commit on its main branch), booster_mjlab (pinned
commit), PyTorch 2.15 with CUDA, warp-lang, RSL-RL, ONNX Runtime and
TensorBoard. It downloads a few GB (mostly PyTorch and the CUDA libraries).

Check it:

```sh
uv run python -c "import torch, mujoco; print(torch.__version__, torch.cuda.is_available(), mujoco.__version__)"
```

### GPU

* Training simulates thousands of robots on the GPU with MuJoCo Warp. It needs
  an NVIDIA GPU and a recent driver: the PyTorch wheel from PyPI is built for
  CUDA 13, which needs driver 580 or newer (`nvidia-smi` shows yours). The CUDA
  libraries come with the Python packages, no CUDA toolkit install is needed.
* If the GPU runs out of memory, lower `--num-envs` (2048, 1024).
* Without a GPU, training falls back to the CPU. That is fine to check that
  everything works (a few envs, a few iterations) but far too slow for a real
  policy.

### Graphics (`MUJOCO_GL`)

MuJoCo picks its OpenGL backend from `MUJOCO_GL`. On a machine without EGL
(servers, containers, most cloud VMs) importing mjlab fails with
`AttributeError: 'NoneType' object has no attribute 'eglQueryString'`. Then:

* for training, nothing is rendered: `export MUJOCO_GL=disable`
* for the viewer in `play.py` on a desktop: `export MUJOCO_GL=glfw`

## Train

```sh
uv run python train.py                         # 4096 envs, 10 000 iterations
uv run python train.py --run-name first-try    # pick the folder name under logs/
```

Options:

| Option | Default | |
| --- | --- | --- |
| `--task` | `Solo-K1-Walk-Flat` | or `Solo-K1-Walk-Rough` (up to 10 cm of bumps and slopes) |
| `--iterations` | 10000 | total PPO iterations (24 steps × num-envs samples each) |
| `--num-envs` | 4096 | robots simulated in parallel |
| `--save-interval` | 250 | checkpoint (and ONNX export) every N iterations |
| `--seed` | 42 | |
| `--run-name` | date and time | folder under `logs/` |
| `--resume` | off | continue the newest checkpoint in `logs/<run-name>/` |
| `--logger` | `tensorboard` | or `wandb` (needs `uv add wandb` and `wandb login`) |
| `--device` | `cuda:0` if available | e.g. `cuda:1`, `cpu` |

A full run of 10 000 iterations takes several hours on one GPU (we budget 12 h
on a data-center GPU). Check intermediate checkpoints with `play.py` along the way.

Everything ends up in `logs/<run-name>/`:

* `model_<iteration>.pt`: PyTorch checkpoints (for `--resume`)
* `<run-name>.onnx`: the policy at the latest checkpoint, with metadata
* `policy.onnx`: the final policy, written at the end
* TensorBoard event files

Watch training with:

```sh
uv run tensorboard --logdir logs
```

`Train/mean_reward`, `Train/mean_episode_length` (an episode lasts at most
20 s, 1000 steps) and `Episode_Termination/fallen` are the ones to watch first.
`Metrics/falls_per_s_standing` and `Metrics/falls_per_s_walking` show how often
robots fall while told to stand or to walk.

If a run stops (Ctrl+C, crash, time limit), continue it with
`uv run python train.py --run-name <same name> --resume`. `--iterations` is the
total, so it only trains what is left.

Quick check that everything works (CPU is enough, about a minute):

```sh
MUJOCO_GL=disable uv run python train.py --num-envs 16 --iterations 2 --save-interval 1 --run-name smoke
```

## Play the policy

```sh
uv run python play.py logs/<run-name>/policy.onnx                 # MuJoCo viewer
uv run python play.py logs/<run-name>/policy.onnx --cmd 0.5 0 0   # start at 0.5 m/s forward
uv run python play.py policy.onnx --headless --cmd 0.5 0 0 --seconds 10   # no window, reports falls
```

The `.onnx` of an intermediate checkpoint (`logs/<run-name>/<run-name>.onnx`)
works the same way. For a policy trained with `--task Solo-K1-Walk-Rough`, add
`--mjlab-task Solo-K1-Walk-Rough` to get the rough ground in the viewer.

Keys in the viewer:

| Key | |
| --- | --- |
| Up / Down | forward / backward speed ±0.1 m/s |
| `,` / `.` | sideways speed (left / right) ±0.1 m/s |
| Left / Right | turn left / right ±0.1 rad/s |
| Home | stand (all zero; any non-zero command walks) |
| Backspace | put the robot back at the start |

You can also type `vx vy wz` and Enter in the terminal.

`play.py` does not use mjlab's GPU simulator: it builds the same K1 scene, steps
it with plain CPU MuJoCo and runs the policy with ONNX Runtime, the way the real
robot would. Joint order, default pose, PD gains, action scale and the
observation layout come from the metadata in the `.onnx` file. It is a
sim-to-sim check and a reference for running the policy on the robot.

Platform notes:

* **macOS**: start the viewer with `uv run mjpython play.py ...`.
* **Linux desktop**: if the viewer does not open, `export MUJOCO_GL=glfw`.
* **WSL (Windows 11, WSLg)**: the viewer works, but by default renders in
  software (llvmpipe) and is slow. Use the GPU through Direct3D:
  ```sh
  echo 'export GALLIUM_DRIVER=d3d12' >> ~/.bashrc && source ~/.bashrc
  ```
  `glxinfo -B | grep renderer` (package `mesa-utils`) should then name your GPU
  instead of llvmpipe.

## What the policy sees and does (50 Hz)

| Input | Size | |
| --- | --- | --- |
| `projected_gravity` | 3 × 10 | gravity direction in the trunk frame, last 10 steps |
| `base_ang_vel` | 3 × 10 | IMU gyro, rad/s, last 10 steps |
| `joint_pos` | 12 × 10 | leg joint angles minus the default pose, last 10 steps |
| `actions` | 13 × 10 | the previous outputs (clipped), last 10 steps |
| `command` | 3 | vx, vy (m/s), wz (rad/s) |
| `gait` | 2 | gait clock: cos and sin of the phase, (0, 0) while standing |
| `joint_vel` | 12 | leg joint speeds × 0.1 |

Output, 13 numbers:

* 12 leg joint targets in radians, `default + clip(action, ±2)`, within the joint
  limits, tracked by the motors' PD controllers.
* Step frequency: 1.5 Hz + `clip(action, ±0.5)`. An all-zero command means
  "stand": the frequency is 0 and the clock stops. Any other command walks.

Arms and head hold their default pose.

## Code map

| File | |
| --- | --- |
| `k1_walk/__init__.py` | registers the `Solo-K1-Walk-Flat` / `-Rough` tasks with mjlab |
| `k1_walk/env_cfg.py` | scene, observations, actions, events, terminations |
| `k1_walk/commands.py` | velocity command sampling |
| `k1_walk/gait.py` | default leg pose, leg actions + step frequency, gait clock |
| `k1_walk/rewards.py` | the 30 reward terms and weights |
| `k1_walk/state.py` | shared per-step state (contacts, heights, fall detection) |
| `k1_walk/symmetry.py` | left/right mirroring for PPO data augmentation |
| `k1_walk/rl_cfg.py` | PPO and network settings |
| `k1_walk/runner.py` | adds the metadata `play.py` needs to the ONNX export |

Note: import `mjlab` before `booster_mjlab.robots` (as `k1_walk/__init__.py`
does), otherwise booster_mjlab hits a circular import.

## Where it comes from

* **Robot model, scene and domain randomization**: Team Whirlwind's
  [booster_mjlab](https://github.com/IntelligentRoboticsLab/booster_mjlab)
  (Apache-2.0), installed as a pinned dependency, not copied. Its K1 model has
  real-robot joint limits, motor armature and torque limits, actuator delay and
  domain randomization (friction, PD gains, masses, encoder bias, pushes).
* **Everything the policy sees, does and is rewarded for**: B-Human's K1 walk in
  [IsaacGymRL](https://github.com/bhuman/MachineLearning/tree/master/IsaacGymRL)
  (`envs/t1.py`, `envs/K1.yaml`, Apache-2.0):
  * default leg pose, legs-only actions with a learned step frequency, gait
    clock (`k1_walk/gait.py`);
  * observation history and sensor noise (`k1_walk/env_cfg.py`);
  * command sampling: x −1…2 m/s, y ±1 m/s, turn ±1.5 rad/s, new command every
    8–12 s, 10 % standing, 10 % slow (`k1_walk/commands.py`);
  * all 30 reward terms with their weights (`k1_walk/rewards.py`);
  * episodes end 0.1 s after the trunk drops below 0.2 m; other contacts with the
    ground are penalized, not fatal (`k1_walk/state.py`);
  * PPO: discount 0.98, 20 passes over each batch, starting action noise
    0.135 rad, their network sizes (`k1_walk/rl_cfg.py`).
* **Differences from B-Human**, where their IsaacGym setup has no direct
  counterpart:
  * Foot contact comes from MuJoCo's contact sensor, not their sole-corner
    height check. The ground height for `base_height` is the lower sole, not the
    terrain height under the trunk.
  * Pushes and the other randomization are booster_mjlab's, not B-Human's kicks.
    The extra sensor noise B-Human adds to the history of standing robots is not
    ported.
  * PPO is RSL-RL's: left/right mirroring by data augmentation instead of their
    symmetry loss, and the action noise clamped to 0.1–0.2 rad instead of their
    entropy target.
* `booster_mjlab` pins an older mjlab on MuJoCo 3.11; `pyproject.toml` overrides
  it with a commit of mjlab's main branch (MuJoCo 4.0), which runs its K1 tasks
  unchanged. `no-sources-package` makes uv take torch and warp-lang from PyPI
  instead of the PyTorch / NVIDIA indexes mjlab points to.
