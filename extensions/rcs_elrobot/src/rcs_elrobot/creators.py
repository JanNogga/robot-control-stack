import logging
from dataclasses import dataclass, field

import gymnasium as gym
from rcs._core.common import GripperConfig
from rcs.camera.hw import HardwareCameraCreatorConfig, create_hardware_camera_set
from rcs.envs.base import (
    CameraSetWrapper,
    ControlMode,
    CoverWrapper,
    GripperWrapper,
    HardwareEnv,
    RelativeActionSpace,
    RelativeTo,
    RobotWrapper,
)
from rcs.envs.scenes import RCSEnvCreator, WrapperConfig
from rcs_elrobot.hw import ElRobot, ElRobotConfig, ElRobotGripper

import rcs

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _attach_camera_set(
    env: gym.Env, camera_cfgs: dict[str, HardwareCameraCreatorConfig] | None, include_depth: bool
) -> gym.Env:
    camera_set = create_hardware_camera_set(camera_cfgs)
    if camera_set is None:
        return env
    camera_set.start()
    camera_set.wait_for_frames()
    logger.info("CameraSet started")
    return CameraSetWrapper(env, camera_set, include_depth)


@dataclass(kw_only=True)
class ElRobotHardwareEnvCreatorConfig:
    robot_cfg: ElRobotConfig
    control_mode: ControlMode
    gripper_cfg: GripperConfig | None = None
    camera_cfgs: dict[str, HardwareCameraCreatorConfig] | None = None
    max_relative_movement: float | tuple[float, float] | None = None
    relative_to: RelativeTo = RelativeTo.LAST_STEP
    frequency: float | None = 30.0
    """Control frequency in Hz, rate limits env.step(). None disables rate limiting."""
    wrapper_cfg: WrapperConfig = field(default_factory=WrapperConfig)


class RCSElRobotConfigEnvCreator(RCSEnvCreator[ElRobotHardwareEnvCreatorConfig]):
    def create_env(self, cfg: ElRobotHardwareEnvCreatorConfig) -> gym.Env:
        ik = rcs.common.Pin(
            cfg.robot_cfg.kinematic_model_path,
            cfg.robot_cfg.attachment_site,
            urdf=cfg.robot_cfg.kinematic_model_path.endswith(".urdf"),
            joint_limits=cfg.robot_cfg.joint_limits,
        )
        robot = ElRobot(cfg.robot_cfg, ik)
        env: gym.Env = HardwareEnv(frequency=cfg.frequency)
        env = RobotWrapper(env, robot, cfg.control_mode, home_on_reset=cfg.wrapper_cfg.home_on_reset)

        if cfg.gripper_cfg is not None:
            # The gripper motor is on the arm's servo bus, so it shares the robot handle.
            gripper = ElRobotGripper(cfg.gripper_cfg, robot)
            env = GripperWrapper(env, gripper, binary=cfg.wrapper_cfg.binary_gripper)

        env = _attach_camera_set(env, cfg.camera_cfgs, cfg.wrapper_cfg.include_depth)

        if cfg.relative_to != RelativeTo.NONE:
            env = RelativeActionSpace(env, max_mov=cfg.max_relative_movement, relative_to=cfg.relative_to)
        return CoverWrapper(env)

    def config(self) -> ElRobotHardwareEnvCreatorConfig:
        msg = "Implement config() in a subclass or pass `cfg=` explicitly."
        raise NotImplementedError(msg)
