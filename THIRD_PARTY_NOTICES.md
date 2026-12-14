# Third-Party Notices

This repository is licensed under the BSD 3-Clause License (see [LICENSE](LICENSE)),
except for the third-party material listed below, which stays under its own license.
The full license texts are in [LICENSES/](LICENSES).

## Code

| Material | Source | License |
|---|---|---|
| `.vscode/` (project template), `src/ryan_tasks/tasks/lift/mdp/rewards.py` (`object_is_lifted`, `object_ee_distance`, `object_goal_distance`), `src/ryan_tasks/tasks/lift/mdp/observations.py` (`object_position_in_robot_root_frame`), and the six agent configs under `src/ryan_tasks/tasks/reach/config/so_arm101/agents/*.yaml` | [Isaac Lab](https://github.com/isaac-sim/IsaacLab), Copyright (c) 2022-2026, The Isaac Lab Project Developers | BSD-3-Clause, [LICENSES/BSD-3-Clause-IsaacLab.txt](LICENSES/BSD-3-Clause-IsaacLab.txt) |
| Earlier versions of the SO-ARM101 reach, lift, and robot configs, in this repository's git history | [isaac_so_arm101](https://github.com/MuammerBay/isaac_so_arm101), Copyright (c) 2024-2025, Muammer Bay (LycheeAI), Louis Le Lay | BSD-3-Clause, [LICENSES/BSD-3-Clause-isaac_so_arm101.txt](LICENSES/BSD-3-Clause-isaac_so_arm101.txt) |

## Robot models

Paths are relative to `src/ryan_tasks/`.

| Material | Source | License |
|---|---|---|
| `robots/data/so101/so101_new_calib.urdf` (modified, see the comment at its top), `robots/data/so101/assets/`, and `robots/data/so101/so101_gripper_hulls.npz` (collision hulls computed from those meshes) | [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), TheRobotStudio | Apache-2.0, [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) |
| `robots/data/rebot_b601/urdf/rebot_b601.urdf` (modified, see the comment at its top) and `robots/data/rebot_b601/meshes/` | [reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm) `Rebot_Arm_description/DM`, Seeed Studio | CERN-OHL-W-2.0, [LICENSES/CERN-OHL-W-2.0.txt](LICENSES/CERN-OHL-W-2.0.txt) |
