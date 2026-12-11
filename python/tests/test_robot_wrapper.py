import typing

import numpy as np
import pytest
from rcs.envs.base import ControlMode, HardwareEnv, RobotWrapper

from rcs import common


class FailingHomeRobot(common.Robot):
    """Robot whose move_home raises for the first `failures` calls."""

    def __init__(self, failures: int):
        super().__init__()
        self.failures = failures
        self.move_home_calls = 0
        self.recovery_calls = 0
        self._config: common.RobotConfig = common.RobotConfig()

    def get_config(self) -> common.RobotConfig:
        return self._config

    def reset(self) -> None:
        pass

    def move_home(self) -> None:
        self.move_home_calls += 1
        if self.move_home_calls > 100:
            # BaseException that the retry loop does not catch, fails instead of hanging
            pytest.fail("RobotWrapper.reset retries move_home endlessly")
        if self.move_home_calls <= self.failures:
            msg = f"move_home failure {self.move_home_calls}"
            raise RuntimeError(msg)

    def automatic_error_recovery(self) -> None:
        self.recovery_calls += 1

    def get_joint_position(self) -> np.ndarray[tuple[typing.Any], np.dtype[np.float64]]:
        return np.zeros(self._config.dof)

    def get_cartesian_position(self) -> common.Pose:
        return common.Pose()

    def get_cartesian_flange_position(self) -> common.Pose:
        return common.Pose()


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr("rcs.envs.base.sleep", lambda _: None)


def test_reset_retries_move_home_after_transient_errors():
    failures = RobotWrapper.MOVE_HOME_ATTEMPTS - 1
    robot = FailingHomeRobot(failures)
    env = RobotWrapper(HardwareEnv(frequency=10), robot, ControlMode.JOINTS)
    obs, _ = env.reset()
    assert robot.move_home_calls == failures + 1
    assert robot.recovery_calls == failures
    assert "joints" in obs


def test_reset_raises_on_persistent_error():
    robot = FailingHomeRobot(failures=1000)
    env = RobotWrapper(HardwareEnv(frequency=10), robot, ControlMode.JOINTS)
    with pytest.raises(RuntimeError, match=f"move_home failure {RobotWrapper.MOVE_HOME_ATTEMPTS}$"):
        env.reset()
    assert robot.move_home_calls == RobotWrapper.MOVE_HOME_ATTEMPTS
    assert robot.recovery_calls == RobotWrapper.MOVE_HOME_ATTEMPTS - 1
