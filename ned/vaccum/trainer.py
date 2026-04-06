import time
import cv2
from ned.vaccum.camera_controller import CameraController


class Trainer:
    def __init__(self, robot_ctrl, anchor_manager):
        self._robot   = robot_ctrl
        self._anchors = anchor_manager
        self._camera  = CameraController(robot_ctrl)

    # ────────────────────────────────────────────────────────────────────────
    # Main training menu  (Option 1 in main menu)
    # ────────────────────────────────────────────────────────────────────────
    def run_training_menu(self):
        self._train_watch_position()
        self._train_middle_position()
        self._train_drop_position("red")
        self._train_drop_position("green")
        self._train_drop_position("blue")

        # Return to watch position after all training
        watch_pos = self._anchors.get_watch_position()
        if watch_pos:
            print("\nTraining session complete.")
            print("Disabling learning mode...")
            self._robot.set_learning_mode(False)
            time.sleep(1.0)
            print("Moving robot back to watch position...")
            self._robot.move_joints(watch_pos)
            print("Robot is now at watch position.")
        else:
            print("\nTraining session complete. No watch position saved, staying in place.")

        print("Returning to main menu.")

    # ────────────────────────────────────────────────────────────────────────
    # Watch position
    # ────────────────────────────────────────────────────────────────────────
    def _train_watch_position(self):
        print("\n--- WATCH POSITION TRAINING ---")

        current = self._anchors.get_watch_position()
        if current:
            print(f"Current saved watch position: {[round(j, 4) for j in current]}")
            print("Moving robot to current watch position...")
            self._robot.set_learning_mode(False)
            self._robot.move_joints(current)
        else:
            print("No watch position saved yet.")

        choice = input("\nDo you want to train the watch position? (yes/no): ").strip().lower()
        if choice != "yes":
            print("Skipping watch position training.")
            return

        self._robot.set_learning_mode(True)
        print("Learning mode ON.")
        print("Camera view is open. Move the robot to the desired watch position.")
        print("Press 's' in the camera window to save and continue.")

        window_name = "Watch Position Training"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        saved = False
        while not saved:
            frame = self._camera.get_frame()
            color, cx, cy = self._camera.detect_color(frame)
            display = self._camera.draw_overlay(
                frame, color, cx, cy,
                label="WATCH TRAINING  |  Press 's' to save",
                anchor_points=self._anchors.get_all_pickup_anchors()
            )
            if display is not None:
                cv2.imshow(window_name, display)

            key = cv2.waitKey(30) & 0xFF
            if key == ord('s'):
                joints = self._robot.get_joints()
                self._anchors.set_watch_position(joints)
                print(f"Watch position saved: {[round(j, 4) for j in joints]}")
                saved = True

        cv2.destroyWindow(window_name)
        self._robot.set_learning_mode(False)
        print("Learning mode OFF.")
        time.sleep(1.0)

        watch_pos = self._anchors.get_watch_position()
        print("Moving to saved watch position...")
        self._robot.move_joints(watch_pos)
        print("Robot is now at watch position.")

    # ────────────────────────────────────────────────────────────────────────
    # Middle (transit) position
    # ────────────────────────────────────────────────────────────────────────
    def _train_middle_position(self):
        print("\n--- MIDDLE (TRANSIT) POSITION TRAINING ---")
        print("Safe pose the arm passes through after picking up an object,")
        print("before moving to the drop point. Camera view is not needed here.")

        current = self._anchors.get_middle_position()
        if current:
            print(f"Current saved middle position: {[round(j, 4) for j in current]}")
            print("Moving robot to current middle position...")
            self._robot.set_learning_mode(False)
            self._robot.move_joints(current)
        else:
            print("No middle position saved yet.")

        choice = input("\nDo you want to train the middle position? (yes/no): ").strip().lower()
        if choice != "yes":
            print("Skipping middle position training.")
            return

        self._robot.set_learning_mode(True)
        print("Learning mode ON.")
        print("Move the arm to a safe raised/central transit pose.")
        input("Press Enter when the arm is in position...")

        joints = self._robot.get_joints()
        print(f"Captured joints: {[round(j, 4) for j in joints]}")

        save_choice = input("Type 's' + Enter to save, anything else to cancel: ").strip().lower()
        if save_choice == "s":
            self._anchors.set_middle_position(joints)
            print("Middle position saved.")
        else:
            print("Middle position not saved.")

        self._robot.set_learning_mode(False)
        print("Learning mode OFF.")
        time.sleep(1.0)

    # ────────────────────────────────────────────────────────────────────────
    # Drop positions (red / green / blue)
    # ────────────────────────────────────────────────────────────────────────
    def _train_drop_position(self, color):
        print(f"\n--- {color.upper()} DROP POSITION TRAINING ---")

        current = self._anchors.get_drop_position(color)
        if current:
            print(f"Current saved {color} drop position: {[round(j, 4) for j in current]}")
            print(f"Moving robot to current {color} drop position...")
            self._robot.set_learning_mode(False)
            self._robot.move_joints(current)
        else:
            print(f"No {color} drop position saved yet.")

        choice = input(f"\nDo you want to train the {color} drop position? (yes/no): ").strip().lower()
        if choice != "yes":
            print(f"Skipping {color} drop position.")
            return

        self._robot.set_learning_mode(True)
        print("Learning mode ON.")
        print(f"Move the robot arm to the {color} drop position.")
        input("Press Enter when the robot is in position...")

        joints = self._robot.get_joints()
        print(f"Captured joints: {[round(j, 4) for j in joints]}")

        save_choice = input("Type 's' + Enter to save, anything else to cancel: ").strip().lower()
        if save_choice == "s":
            self._anchors.set_drop_position(color, joints)
            print(f"{color} drop position saved.")
        else:
            print(f"{color} drop position not saved.")

        self._robot.set_learning_mode(False)
        print("Learning mode OFF.")

    # ────────────────────────────────────────────────────────────────────────
    # Pickup position training  (called from runner when no anchor exists)
    # Vacuum pump — ONE position only: where the cup touches the object.
    # ────────────────────────────────────────────────────────────────────────
    def train_pickup_position(self, cx, cy):
        """
        Train a single vacuum pickup position for the object at (cx, cy).

        Returns
        -------
        joints : list[float] | None
            The saved joint angles, or None if the user cancelled.
        """
        print(f"\n--- VACUUM PICKUP POSITION TRAINING  cx={cx}  cy={cy} ---")
        print("You will teach ONE position: where the vacuum cup rests on the object.")
        print("The vacuum will NOT activate during training — it fires automatically during Run.")

        self._robot.set_learning_mode(True)
        print("Learning mode ON.")
        print("Move the arm so the vacuum cup is directly on top of the object.")
        input("Press Enter when the arm is in the pickup position...")

        joints = self._robot.get_joints()
        print(f"Captured joints: {[round(j, 4) for j in joints]}")

        save_choice = input("Type 's' + Enter to save this pickup position, anything else to cancel: ").strip().lower()
        if save_choice != "s":
            print("Pickup position not saved. Aborting.")
            self._robot.set_learning_mode(False)
            return None

        self._anchors.set_pickup_anchor(cx, cy, joints)
        print(f"Vacuum pickup anchor saved for cx={cx}, cy={cy}.")

        self._robot.set_learning_mode(False)
        print("Learning mode OFF.")
        time.sleep(1.0)

        return joints