import numpy as np
import cv2
from pyniryo import NiryoRobot, ConveyorID, ConveyorDirection


class RobotController:
    def __init__(self, robot: NiryoRobot):
        self._robot       = robot
        self._conveyor_id = ConveyorID.ID_1

    def set_learning_mode(self, enabled: bool):
        self._robot.set_learning_mode(enabled)

    def get_joints(self):
        return list(self._robot.get_joints())

    def move_joints(self, joints):
        self._robot.move_joints(*joints)

    # ── Vacuum pump ──────────────────────────────────────────────────────────
    def attach_vacuum(self):
        """Activate suction — picks up the object."""
        self._robot.pull_air_vacuum_pump()

    def release_vacuum(self):
        """Release suction — drops the object."""
        self._robot.push_air_vacuum_pump()

    # ── Conveyor ─────────────────────────────────────────────────────────────
    def start_conveyor(self, speed=50):
        self._robot.control_conveyor(
            self._conveyor_id,
            True,
            speed,
            ConveyorDirection.FORWARD
        )

    def stop_conveyor(self):
        self._robot.control_conveyor(
            self._conveyor_id,
            False,
            0,
            ConveyorDirection.FORWARD
        )

    # ── Camera ───────────────────────────────────────────────────────────────
    def get_camera_frame(self):
        try:
            compressed = self._robot.get_img_compressed()
            img_array  = np.frombuffer(compressed, dtype=np.uint8)
            frame      = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            return frame
        except Exception:
            return None

    def end(self):
        self._robot.end()