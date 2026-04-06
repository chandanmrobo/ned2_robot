import cv2
import time
from ned.test_2.camera_controller import CameraController
from ned.test_2.trainer import Trainer


class Runner:
    def __init__(self, robot_ctrl, anchor_manager):
        self._robot   = robot_ctrl
        self._anchors = anchor_manager
        self._camera  = CameraController(robot_ctrl)
        self._trainer = Trainer(robot_ctrl, anchor_manager)

    def run(self):
        print("\n--- RUN MODE ---")
        print("Press 'q' in the camera window to stop.")

        self._robot.set_learning_mode(False)
        watch_pos = self._anchors.get_watch_position()
        print("Moving to watch position...")
        self._robot.move_joints(watch_pos)
        self._robot.open_gripper()

        print("Starting conveyor at speed 50...")
        self._robot.start_conveyor(speed=50)

        window_name = "Run Mode"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        running = True
        while running:
            frame         = self._camera.get_frame()
            color, cx, cy = self._camera.detect_color(frame)

            # Pass the live pickup_anchors dict so all trained points are drawn
            display = self._camera.draw_overlay(
                frame, color, cx, cy,
                label="RUN MODE  |  Press 'q' to quit",
                anchor_points=self._anchors.get_all_pickup_anchors()
            )
            if display is not None:
                cv2.imshow(window_name, display)

            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                running = False
                break

            if color is None or cx is None or cy is None:
                continue

            print(f"\nDetected: {color}  cx={cx}  cy={cy}")
            self._robot.stop_conveyor()
            print("Conveyor stopped. Waiting 1 s for object to settle...")
            time.sleep(1.0)

            stable_frame                       = self._camera.get_frame()
            stable_color, stable_cx, stable_cy = self._camera.detect_color(stable_frame)

            if stable_color is None or stable_cx is None or stable_cy is None:
                print("Object not detected after settling. Restarting conveyor.")
                self._robot.start_conveyor(speed=50)
                continue

            print(f"Stable detection: {stable_color}  cx={stable_cx}  cy={stable_cy}")

            anchor = self._anchors.get_pickup_anchor(stable_cx, stable_cy)

            if anchor is None:
                print(f"No pickup anchor for cx={stable_cx}, cy={stable_cy}. Starting training.")
                cv2.destroyWindow(window_name)

                approach_joints, grip_joints = self._trainer.train_pickup_position(
                    stable_cx, stable_cy
                )

                if approach_joints is not None and grip_joints is not None:
                    print("Training complete. Executing pickup and drop...")
                    self._execute_pickup_and_drop(approach_joints, grip_joints, stable_color)
                else:
                    print("Training cancelled. Returning to watch position.")

                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

            else:
                approach_joints = anchor["approach"]
                grip_joints     = anchor["grip"]
                print("Anchor found. Executing pickup and drop...")
                cv2.destroyWindow(window_name)
                self._execute_pickup_and_drop(approach_joints, grip_joints, stable_color)
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

            watch_pos = self._anchors.get_watch_position()
            print("Moving back to watch position...")
            self._robot.move_joints(watch_pos)
            self._robot.open_gripper()
            print("Restarting conveyor...")
            self._robot.start_conveyor(speed=50)

        cv2.destroyAllWindows()
        print("Stopping conveyor...")
        self._robot.stop_conveyor()
        print("Run mode ended.")

    def _execute_pickup_and_drop(self, approach_joints, grip_joints, color):
        drop_pos = self._anchors.get_drop_position(color)
        if drop_pos is None:
            print(f"No drop position saved for {color}. Skipping drop.")
            return

        middle_pos = self._anchors.get_middle_position()

        self._robot.open_gripper()

        print("Moving to approach position...")
        self._robot.move_joints(approach_joints)

        print("Moving to grip position...")
        self._robot.move_joints(grip_joints)

        print("Closing gripper...")
        self._robot.close_gripper()
        time.sleep(0.5)

        print("Lifting object...")
        self._robot.move_joints(approach_joints)

        if middle_pos:
            print("Moving to middle transit position...")
            self._robot.move_joints(middle_pos)

        print(f"Moving to {color} drop position...")
        self._robot.move_joints(drop_pos)

        print("Opening gripper...")
        self._robot.open_gripper()
        time.sleep(0.3)

        print(f"Object dropped at {color} position.")