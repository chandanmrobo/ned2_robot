import time
import cv2
from ned.test_2.camera_controller import CameraController


class Trainer:
    def __init__(self, robot_ctrl, anchor_manager):
        self._robot   = robot_ctrl
        self._anchors = anchor_manager
        self._camera  = CameraController(robot_ctrl)

    def run_training_menu(self):
        self._train_watch_position()
        self._train_middle_position()
        self._train_drop_position("red")
        self._train_drop_position("green")
        self._train_drop_position("blue")

        # ── Return to watch position after all training ──
        watch_pos = self._anchors.get_watch_position()
        if watch_pos:
            print("\nTraining session complete.")
            print("Disabling learning mode...")
            self._robot.set_learning_mode(False)
            time.sleep(1.0)                 # wait for hardware to accept mode change
            print("Moving robot back to watch position...")
            self._robot.move_joints(watch_pos)
            print("Robot is now at watch position.")
        else:
            print("\nTraining session complete. No watch position saved, staying in place.")

        print("Returning to main menu.")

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
        time.sleep(1.0)                     # wait for hardware to accept mode change

        watch_pos = self._anchors.get_watch_position()
        print("Moving to saved watch position...")
        self._robot.move_joints(watch_pos)
        print("Robot is now at watch position.")

    def _train_middle_position(self):
        print("\n--- MIDDLE (TRANSIT) POSITION TRAINING ---")
        print("This is the safe pose the arm passes through after picking up,")
        print("before heading to the drop point. Camera view is not needed here.")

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

    def train_pickup_position(self, cx, cy):
        print(f"\n--- PICKUP POSITION TRAINING  cx={cx}  cy={cy} ---")
        print("Gripper will stay open throughout training.")

        self._robot.open_gripper()
        print("Gripper opened.")

        self._robot.set_learning_mode(True)
        print("Learning mode ON.")
        print("STEP 1 - Move the arm directly ABOVE the object (approach position).")
        input("Press Enter when the arm is in the approach position...")

        approach_joints = self._robot.get_joints()
        print(f"Approach joints: {[round(j, 4) for j in approach_joints]}")

        save_approach = input("Type 's' + Enter to save approach position, else cancel: ").strip().lower()
        if save_approach != "s":
            print("Approach position not saved. Aborting.")
            self._robot.set_learning_mode(False)
            return None, None

        print("STEP 2 - Move the arm DOWN to grip position around the object.")
        print("Gripper stays open - it will close automatically during run.")
        input("Press Enter when the arm is at the grip position...")

        grip_joints = self._robot.get_joints()
        print(f"Grip joints: {[round(j, 4) for j in grip_joints]}")

        save_grip = input("Type 's' + Enter to save grip position, else cancel: ").strip().lower()
        if save_grip != "s":
            print("Grip position not saved. Aborting.")
            self._robot.set_learning_mode(False)
            return None, None

        self._anchors.set_pickup_anchor(cx, cy, approach_joints, grip_joints)
        print(f"Pickup anchor saved for cx={cx}, cy={cy}.")

        self._robot.set_learning_mode(False)
        print("Learning mode OFF.")

        return approach_joints, grip_joints