import cv2
import time
from ned.vaccum.camera_controller import CameraController
from ned.vaccum.trainer import Trainer


class Runner:
    def __init__(self, robot_ctrl, anchor_manager):
        self._robot   = robot_ctrl
        self._anchors = anchor_manager
        self._camera  = CameraController(robot_ctrl)
        self._trainer = Trainer(robot_ctrl, anchor_manager)

    # ────────────────────────────────────────────────────────────────────────
    # Main run loop
    # ────────────────────────────────────────────────────────────────────────
    def run(self):
        print("\n--- RUN MODE ---")
        print("Press 'q' in the camera window to stop.")

        self._robot.set_learning_mode(False)
        watch_pos = self._anchors.get_watch_position()
        print("Moving to watch position...")
        self._robot.move_joints(watch_pos)

        # Make sure vacuum is off at the start
        self._robot.release_vacuum()

        print("Starting conveyor at speed 50...")
        self._robot.start_conveyor(speed=50)

        window_name = "Run Mode"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        running = True
        while running:
            frame         = self._camera.get_frame()
            color, cx, cy = self._camera.detect_color(frame)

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

            # ── Object detected ──────────────────────────────────────────────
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
                # ── No anchor → train it ────────────────────────────────────
                print(f"No pickup anchor for cx={stable_cx}, cy={stable_cy}. Starting training.")
                cv2.destroyWindow(window_name)

                joints = self._trainer.train_pickup_position(stable_cx, stable_cy)

                if joints is not None:
                    print("Training complete. Executing pickup and drop...")
                    self._execute_pickup_and_drop(joints, stable_color)
                else:
                    print("Training cancelled. Returning to watch position.")

                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

            else:
                # ── Anchor exists → use it directly ─────────────────────────
                joints = anchor["joints"]
                print("Anchor found. Executing pickup and drop...")
                cv2.destroyWindow(window_name)
                self._execute_pickup_and_drop(joints, stable_color)
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

            # Return to watch position and restart conveyor
            watch_pos = self._anchors.get_watch_position()
            print("Moving back to watch position...")
            self._robot.move_joints(watch_pos)
            self._robot.release_vacuum()        # ensure vacuum is off at watch pos
            print("Restarting conveyor...")
            self._robot.start_conveyor(speed=50)

        cv2.destroyAllWindows()
        print("Stopping conveyor...")
        self._robot.stop_conveyor()
        self._robot.release_vacuum()
        print("Run mode ended.")

    # ────────────────────────────────────────────────────────────────────────
    # Pickup + drop sequence  (vacuum pump)
    # ────────────────────────────────────────────────────────────────────────
    def _execute_pickup_and_drop(self, pickup_joints, color):
        drop_pos = self._anchors.get_drop_position(color)
        if drop_pos is None:
            print(f"No drop position saved for {color}. Skipping drop.")
            return

        middle_pos = self._anchors.get_middle_position()

        # 1. Make sure vacuum is off before approaching
        self._robot.release_vacuum()

        # 2. Move to the trained pickup position
        print("Moving to vacuum pickup position...")
        self._robot.move_joints(pickup_joints)

        # 3. Activate vacuum — attach object
        print("Activating vacuum pump — attaching object...")
        self._robot.attach_vacuum()
        time.sleep(0.6)     # brief pause to ensure suction is established

        # 4. Lift via middle (transit) position
        if middle_pos:
            print("Lifting object — moving to middle transit position...")
            self._robot.move_joints(middle_pos)
        else:
            print("No middle position saved — skipping transit lift.")

        # 5. Move to colour-specific drop point
        print(f"Moving to {color} drop position...")
        self._robot.move_joints(drop_pos)

        # 6. Release vacuum — drop object
        print("Releasing vacuum pump — dropping object...")
        self._robot.release_vacuum()
        time.sleep(0.4)     # brief pause to confirm release

        print(f"Object dropped at {color} position.")