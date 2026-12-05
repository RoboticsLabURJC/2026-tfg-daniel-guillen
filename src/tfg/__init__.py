from mjlab.tasks.manipulation.rl import ManipulationOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import (
  yam_lift_cube_env_cfg,
  yam_lift_cube_vision_env_cfg,
  yam_multi_cube_seg_env_cfg,
  yam_pick_place_env_cfg,
  ur5e_pick_place_env_cfg,
  ur5e_search_env_cfg,
)
from .rl_cfg import (
  yam_lift_cube_ppo_runner_cfg,
  yam_lift_cube_vision_ppo_runner_cfg,
  yam_multi_cube_seg_ppo_runner_cfg,
  yam_pick_place_ppo_runner_cfg,
  ur5e_pick_place_ppo_runner_cfg,
  ur5e_search_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Tfg-Lift-Cube-Yam",
  env_cfg=yam_lift_cube_env_cfg(),
  play_env_cfg=yam_lift_cube_env_cfg(play=True),
  rl_cfg=yam_lift_cube_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

register_mjlab_task(
  task_id="Tfg-Lift-Cube-Yam-Rgb",
  env_cfg=yam_lift_cube_vision_env_cfg(cam_type="rgb"),
  play_env_cfg=yam_lift_cube_vision_env_cfg(cam_type="rgb", play=True),
  rl_cfg=yam_lift_cube_vision_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

register_mjlab_task(
  task_id="Tfg-Lift-Cube-Yam-Depth",
  env_cfg=yam_lift_cube_vision_env_cfg(cam_type="depth"),
  play_env_cfg=yam_lift_cube_vision_env_cfg(cam_type="depth", play=True),
  rl_cfg=yam_lift_cube_vision_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

register_mjlab_task(
  task_id="Tfg-Multi-Cube-Seg-Yam",
  env_cfg=yam_multi_cube_seg_env_cfg(num_cubes=3),
  play_env_cfg=yam_multi_cube_seg_env_cfg(num_cubes=3, play=True),
  rl_cfg=yam_multi_cube_seg_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

register_mjlab_task(
  task_id="Tfg-Pick-Place-Cube-Yam-Depth",
  env_cfg=yam_pick_place_env_cfg(),
  play_env_cfg=yam_pick_place_env_cfg(play=True),
  rl_cfg=yam_pick_place_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

register_mjlab_task(
  task_id="Tfg-Pick-Place-Cube-Ur5e-Depth",
  env_cfg=ur5e_pick_place_env_cfg(),
  play_env_cfg=ur5e_pick_place_env_cfg(play=True),
  rl_cfg=ur5e_pick_place_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

register_mjlab_task(
  task_id="Tfg-Pick-Place-Cube-Ur5e-Search",
  env_cfg=ur5e_search_env_cfg(),
  play_env_cfg=ur5e_search_env_cfg(play=True),
  rl_cfg=ur5e_search_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)
