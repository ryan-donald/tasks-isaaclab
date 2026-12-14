[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-v3.0.0-76B900?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0)
[![Robot](https://img.shields.io/badge/Robot-SO--ARM101-1f6feb?logo=github&logoColor=white)](https://github.com/TheRobotStudio/SO-ARM100)

## SO-ARM101 tasks for Isaac Lab

Isaac Lab tasks for the SO-ARM101, an open-source robot arm. I train policies on these tasks and deploy them onto the real robot. The tasks observe and command the arm in the same normalized [-100, +100] joint space the real servos use, and model the servos' latency, speed limit and encoder resolution.

# Tasks

Every task runs on Isaac Sim PhysX by default. Add `physics=newton_mjwarp` to the command line to run an SO-ARM101 task on Newton (MJWarp) instead. A `-Play` task is the evaluation variant of its task: fewer envs, no observation noise, less domain randomization, and the action delay pinned to its measured value.

| Family | Task IDs |
|---|---|
| Reach | `Ryan-Reach-SO-ARM101-Normalized` (and `-Play`), `-Matched` (library-neutral agent configs for benchmarking), `-Direct` (direct-workflow port, same MDP) |
| Lift | `Ryan-Lift-Cube-SO-ARM101-Normalized-Settle` (and `-Settle-Play`): lift to a goal with a bonus for holding still there; `Ryan-Lift-Cube-SO-ARM101-Normalized` (and `-Play`): the base lift |
| Push | `Ryan-Push-Cube-SO-ARM101-Normalized`, `Ryan-Push-T-SO-ARM101-Normalized` (each with `-Play`) |
| B601-DM reach | `Ryan-Reach-B601-DM` (and `-Play`), `-Direct` (direct-workflow port, same MDP): the SO-ARM101 reach on this arm. PhysX only |
| B601-DM pick and place | `Ryan-Place-Cube-B601-DM` (and `-Play`), `-Direct` (direct-workflow port, same MDP). PhysX only |

# Layout

The package follows the Isaac Lab 3.0 external-project template:

```
src/ryan_tasks/
  robots/            the SO-ARM101 and B601-DM configs and their asset files in data/
  mdp/               the servo and encoder model shared by reach, lift and push, and
                     the B601-DM command path
  tasks/<family>/    one folder per task family: mdp/, a base cfg where there is one,
                     and config/<robot>/ with the task cfgs, registrations and
                     agent configs
tests/               registration test, and compare_direct.py, which checks a direct
                     task against its manager-based twin
```

# Installation

- Install Isaac Lab, found [here](https://github.com/isaac-sim/IsaacLab).
- Install this package into Isaac Lab's environment from the repository root: `uv pip install --python <IsaacLab>/.venv/bin/python -e .`

# Usage

`import ryan_tasks.tasks` registers the tasks. The package also declares an `isaaclab.tasks` entry point. Launch Isaac Sim (`AppLauncher`) before importing it, since the task configs import USD modules.

Train with [ryan_ppo](https://github.com/ryan-donald/ppo):

```
python -m ryan_ppo.isaaclab.train --task Ryan-Reach-SO-ARM101-Normalized --num_envs 4096
python -m ryan_ppo.isaaclab.train --task Ryan-Reach-SO-ARM101-Normalized physics=newton_mjwarp
```

The tasks also register agent configs for rsl_rl (all tasks) and for rl_games, sb3 and skrl (reach). Isaac Lab's own trainer loads this package through its `isaaclab.tasks` entry point:

```
isaaclab train --rl_library rsl_rl --task Ryan-Reach-SO-ARM101-Normalized
```

# Acknowledgements

- [isaac_so_arm101](https://github.com/MuammerBay/isaac_so_arm101) (Muammer Bay / LycheeAI, Louis Le Lay) — original SO-ARM101 Isaac Lab task and robot config scaffold that this repository started from.
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (The Isaac Lab Project Developers) — task framework, project template, and base lift MDP / reach agent config templates.
- [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (TheRobotStudio) — SO-ARM101 URDF and STL meshes.
- [reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm) (Seeed Studio) — reBot B601-DM URDF and STL meshes.

# License

BSD 3-Clause, see [LICENSE](LICENSE). Third-party code and robot models keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
