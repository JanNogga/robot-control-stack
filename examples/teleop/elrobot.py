"""
Teleoperation of an ElRobot with an ElRobot leader arm. The leader is an ElRobot with a handle and a trigger
in place of the gripper: its joints give the joint targets of the robot and its trigger the gripper width.
In simulation the ElRobot in the MuJoCo viewer follows the leader, on hardware the real follower arm does. The
leader is a real arm in both cases.

Install the rcs_elrobot extension (`pip install -ve extensions/rcs_elrobot`) and pynput (`pip install pynput`),
which reads the keys from the desktop session. Export the calibrations of the arms into CALIBRATION_DIR as
<LEADER_ID>.json and, for hardware, <FOLLOWER_ID>.json, see "Servo calibration" in extensions/rcs_elrobot/README.md.

To teleoperate the real follower arm, set ROBOT_INSTANCE to RobotPlatform.HARDWARE and FOLLOWER_PORT to its
serial port.

Keys:
- s: moves the robot to the leader within 3 seconds, then it follows the leader. Until s is pressed the robot
  holds its position.
- r: marks the episode as failed and resets the env, press s to follow the leader again.
- Ctrl+C: ends the session.

With --record, each episode is recorded to DATASET_PATH, starting with its reset.
"""

import argparse
import logging
import multiprocessing

import gymnasium as gym
from rcs._core.common import RobotPlatform
from rcs._core.sim import SimConfig
from rcs.envs.configs import EmptyWorldElRobot
from rcs.envs.storage_wrapper import StorageWrapper
from rcs.operator.interface import TeleopLoop
from rcs_elrobot.configs import DefaultElRobotMultiHardwareEnv
from rcs_elrobot.operator import (
    ElRobotLeaderArmConfig,
    ElRobotLeaderConfig,
    ElRobotLeaderOperator,
)

logger = logging.getLogger(__name__)

ROBOT_INSTANCE = RobotPlatform.SIMULATION
# The teleop loop matches the robot to its leader by name. The simulated ElRobot is named "right".
ROBOT_NAME = "right"

# Serial ports of the arms, use `ls /dev/serial/by-id/` to list them.
FOLLOWER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_<FOLLOWER_SERIAL>-if00"
LEADER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_<LEADER_SERIAL>-if00"
# The calibration of each arm is read from <CALIBRATION_DIR>/<id>.json.
CALIBRATION_DIR = "calibration"
FOLLOWER_ID = "elrobot"
LEADER_ID = "elrobot_leader"

RECORD_FPS = 30

DATASET_PATH = "elrobot_teleop"
INSTRUCTION = "pick up cube"

config = ElRobotLeaderConfig(
    arms={ROBOT_NAME: ElRobotLeaderArmConfig(port=LEADER_PORT, id=LEADER_ID, calibration_dir=CALIBRATION_DIR)},
    simulation=ROBOT_INSTANCE == RobotPlatform.SIMULATION,
)


def get_env(record: bool):
    env_rel: gym.Env
    if ROBOT_INSTANCE == RobotPlatform.HARDWARE:
        env_creator = DefaultElRobotMultiHardwareEnv()
        env_creator.robot_name = ROBOT_NAME
        env_creator.port = FOLLOWER_PORT
        env_creator.calibration_dir = CALIBRATION_DIR
        env_creator.id = FOLLOWER_ID
        hw_cfg = env_creator.config()
        hw_cfg.control_mode = config.operator_class.control_mode[0]
        hw_cfg.relative_to = config.operator_class.control_mode[1]
        hw_cfg.frequency = RECORD_FPS
        hw_cfg.wrapper_cfg.binary_gripper = False
        env_rel = env_creator.create_env(hw_cfg)
        operator = ElRobotLeaderOperator(config)
    else:
        scene = EmptyWorldElRobot()
        sim_cfg_data = scene.config()
        sim_cfg_data.sim_cfg = SimConfig(
            async_control=True, realtime=True, frequency=RECORD_FPS, max_convergence_steps=500
        )
        sim_cfg_data.control_mode = config.operator_class.control_mode[0]
        sim_cfg_data.relative_to = config.operator_class.control_mode[1]
        sim_cfg_data.wrapper_cfg.binary_gripper = False
        # opens the MuJoCo viewer, as the scene is not headless
        env_rel = scene.create_env(sim_cfg_data)
        operator = ElRobotLeaderOperator(config, env_rel.get_wrapper_attr("sim"))

    # The leader has no record button. With --record every episode is recorded from its reset on, without it the
    # StorageWrapper only records on a record command, like in yam.py.
    env_rel = StorageWrapper(
        env_rel,
        DATASET_PATH,
        INSTRUCTION,
        batch_size=32,
        always_record=record,
        max_rows_per_group=100,
        max_rows_per_file=1000,
    )
    return env_rel, operator


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--record",
        action="store_true",
        help="record every episode from its reset to DATASET_PATH; without it StorageWrapper is still in place, "
        "like examples/teleop/yam.py, but only records on a record command",
    )
    args = parser.parse_args()
    env_rel, operator = get_env(args.record)
    env_rel.reset()
    tele = TeleopLoop(env_rel, operator, env_frequency=RECORD_FPS, robot_platform=ROBOT_INSTANCE)
    # StorageWrapper.close does not close the env it wraps: closing it stops the camera and releases the arm
    with env_rel.env, env_rel, tele:  # type: ignore
        try:
            tele.environment_step_loop()
        except KeyboardInterrupt:
            print("\nStopping.")
        finally:
            # the MuJoCo viewer subprocess can hang while it exits, end it instead of waiting for it
            for child in multiprocessing.active_children():
                child.terminate()


if __name__ == "__main__":
    main()
