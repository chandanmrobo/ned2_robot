import time
import cv2
import numpy as np
from pyniryo import NiryoRobot, ConveyorDirection, JointsPosition

ROBOT_IP = "10.10.10.10"

# ── Trained positions ─────────────────────────────────────────────────────
WATCH_JOINTS    = [-1.6338, -0.2308, -0.5174,  0.0952, -1.2963,  0.1397]
APPROACH_JOINTS = [-1.6779, -0.402,  -0.5159, -0.0505, -0.8929,  0.1121]
PICK_JOINTS     = [-1.6718, -0.4732, -0.5174, -0.0337, -0.8208,  0.221 ]
LIFT_JOINTS     = [-1.6748, -0.1005, -0.5159, -0.0106, -0.8392,  0.2225]
DROP_JOINTS     = [-1.7312, -0.8262,  0.3264,  0.02,   -0.8422, -0.0919]

# ── J1 reference ──────────────────────────────────────────────────────────
# J1 of your trained PICK = -1.6718
# That corresponds to the pixel X where the object was during training.
# We need to know that pixel. Since no object was detected during training,
# set PICK_REF_CX by running the picker once and watching the HUD:
#   place an object on belt at same spot you trained → note cx shown → update this value.
PICK_REF_CX = 320      # ← UPDATE after first test run
J1_SCALE    = 0.004    # radians per pixel — increase if arm undershoots, decrease if overshoots

# ── Belt detection zone ───────────────────────────────────────────────────
FRAME_W    = 640
FRAME_H    = 480
ZONE_Y_MIN = 120
ZONE_Y_MAX = 420

# ── Color ranges (HSV) ───────────────────────────────────────────────────
COLOR_RANGES = {
    "red":   ([0,   120,  70], [10,  255, 255]),
    "blue":  ([100, 150,  50], [140, 255, 255]),
    "green": ([40,  70,   50], [80,  255, 255]),
}
DRAW_COLORS = {
    "red":   (0,   0,   255),
    "blue":  (255, 0,   0  ),
    "green": (0,   255, 0  ),
}


class ColorDetector:
    def detect(self, frame):
        hsv      = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        detected = []

        cv2.line(frame, (0, ZONE_Y_MIN), (FRAME_W, ZONE_Y_MIN), (255, 255, 0), 1)
        cv2.line(frame, (0, ZONE_Y_MAX), (FRAME_W, ZONE_Y_MAX), (255, 255, 0), 1)
        cv2.line(frame, (PICK_REF_CX, ZONE_Y_MIN), (PICK_REF_CX, ZONE_Y_MAX),
                 (200, 200, 0), 1)
        cv2.putText(frame, "train-ref", (PICK_REF_CX + 4, ZONE_Y_MIN + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 0), 1)

        for color_name, (lower, upper) in COLOR_RANGES.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            mask = cv2.erode(mask,  None, iterations=2)
            mask = cv2.dilate(mask, None, iterations=2)

            for cnt in cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)[0]:
                if cv2.contourArea(cnt) < 800:
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                cx, cy  = x + bw // 2, y + bh // 2
                in_zone = ZONE_Y_MIN < cy < ZONE_Y_MAX
                dc      = DRAW_COLORS[color_name]
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), dc,
                              3 if in_zone else 1)
                cv2.putText(frame, color_name, (x, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, dc, 2)
                if in_zone:
                    cv2.circle(frame, (cx, cy), 5, dc, -1)
                    cv2.line(frame, (cx, cy), (PICK_REF_CX, cy), dc, 1)
                    detected.append((color_name, cx, cy))

        return frame, detected


class RobotController:
    def __init__(self, ip):
        print(f"Connecting to NED2 at {ip} ...")
        self.robot       = NiryoRobot(ip)
        self.robot.calibrate_auto()
        self.robot.set_learning_mode(False)
        self.robot.update_tool()
        self.robot.clear_collision_detected()
        self.conveyor_id = None
        print("Connected\n")

    def safe_move(self, joints, speed=20):
        for attempt in range(5):
            try:
                self.robot.clear_collision_detected()
                time.sleep(0.3)
                self.robot.set_arm_max_velocity(speed)
                self.robot.move(JointsPosition(*joints))
                self.robot.set_arm_max_velocity(60)
                return True
            except Exception as e:
                print(f"  Move attempt {attempt + 1} failed: {e}")
                try:
                    self.robot.clear_collision_detected()
                except Exception:
                    pass
                time.sleep(0.8)
        print("  All move attempts failed")
        return False

    def get_frame(self):
        try:
            img = self.robot.get_img_compressed()
            return cv2.imdecode(np.frombuffer(img, dtype=np.uint8),
                                cv2.IMREAD_COLOR)
        except Exception:
            return None

    def start_conveyor(self):
        try:
            self.conveyor_id = self.robot.set_conveyor()
            self.robot.run_conveyor(self.conveyor_id, speed=30,
                                    direction=ConveyorDirection.FORWARD)
            print("Conveyor started")
        except Exception as e:
            print(f"Conveyor start failed: {e}")

    def stop_conveyor(self):
        try:
            self.robot.stop_conveyor(self.conveyor_id)
        except Exception as e:
            print(f"Conveyor stop failed: {e}")

    def resume_conveyor(self):
        try:
            self.robot.run_conveyor(self.conveyor_id, speed=30,
                                    direction=ConveyorDirection.FORWARD)
            print("Conveyor resumed")
        except Exception as e:
            print(f"Conveyor resume failed: {e}")

    def _shift_j1(self, base_joints, cx):
        delta  = cx - PICK_REF_CX
        j1_new = base_joints[0] + (delta * J1_SCALE)
        print(f"  cx={cx}  ref={PICK_REF_CX}  delta={delta:+d}px"
              f"  J1: {base_joints[0]:.4f} → {j1_new:.4f}")
        return [j1_new] + list(base_joints[1:])

    def pick_sequence(self, cx, color):
        approach = self._shift_j1(APPROACH_JOINTS, cx)
        pick     = self._shift_j1(PICK_JOINTS,     cx)
        lift     = self._shift_j1(LIFT_JOINTS,     cx)

        print("  → APPROACH (gripper closed)")
        if not self.safe_move(approach):
            return False
        time.sleep(0.4)

        print("  → Opening gripper near object")
        self.robot.release_with_tool()
        time.sleep(0.5)

        print("  → PICK descend")
        if not self.safe_move(pick):
            self.robot.release_with_tool()
            return False
        time.sleep(0.6)

        print("  → Closing gripper")
        self.robot.grasp_with_tool()
        time.sleep(0.8)

        print("  → LIFT")
        if not self.safe_move(lift):
            return False
        time.sleep(0.5)

        print(f"  → DROP ({color})")
        if not self.safe_move(DROP_JOINTS):
            return False
        time.sleep(0.5)

        print("  → Releasing at drop")
        self.robot.release_with_tool()
        time.sleep(0.5)

        print("  → Back to WATCH")
        if not self.safe_move(WATCH_JOINTS):
            return False
        time.sleep(0.4)

        print("  Pick complete ✓\n")
        return True

    def disconnect(self):
        try:
            if self.conveyor_id:
                self.robot.stop_conveyor(self.conveyor_id)
                self.robot.unset_conveyor(self.conveyor_id)
        except Exception:
            pass
        self.robot.close_connection()


class PickerApp:
    def __init__(self):
        self.robot        = RobotController(ROBOT_IP)
        self.detector     = ColorDetector()
        self.picking      = False
        self.detect_since = None
        self.last_cx      = None
        self.last_color   = None

    def run(self):
        print("Moving to WATCH position ...")
        self.robot.safe_move(WATCH_JOINTS)
        self.robot.robot.release_with_tool()
        time.sleep(0.5)

        self.robot.start_conveyor()
        print("Watching belt — press Q to quit")
        print(f"PICK_REF_CX = {PICK_REF_CX}  (yellow vertical line in camera)\n")

        try:
            while True:
                frame = self.robot.get_frame()
                if frame is None:
                    time.sleep(0.05)
                    continue

                frame, detected = self.detector.detect(frame)

                if not self.picking:
                    self._handle_detection(detected)

                self._draw_hud(frame, detected)
                cv2.imshow("NED2 Picker", frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except KeyboardInterrupt:
            pass
        finally:
            cv2.destroyAllWindows()
            self.robot.disconnect()
            print("Shutdown complete")

    def _handle_detection(self, detected):
        if not detected:
            if self.detect_since is not None:
                print("Object lost — resetting")
            self.detect_since = None
            self.last_cx      = None
            self.last_color   = None
            return

        color_name, cx, cy = detected[0]
        self.last_cx    = cx
        self.last_color = color_name

        if self.detect_since is None:
            self.detect_since = time.time()
            print(f"Detected {color_name} at cx={cx} — waiting 1s to settle ...")
            return

        if time.time() - self.detect_since >= 1.0:
            print(f"\n--- {color_name.upper()} locked at cx={cx} ---")
            self.picking = True
            self.robot.stop_conveyor()
            time.sleep(0.4)

            self.robot.pick_sequence(cx, color_name)

            self.detect_since = None
            self.last_cx      = None
            self.last_color   = None
            self.picking      = False
            self.robot.resume_conveyor()

    def _draw_hud(self, frame, detected):
        if self.picking:
            cv2.putText(frame, "PICKING...", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
            return

        cv2.putText(frame, "Watching belt", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        if detected and self.detect_since is not None:
            elapsed = time.time() - self.detect_since
            bar_w   = int(min(elapsed, 1.0) * 200)
            cv2.rectangle(frame, (10, 45), (210, 60), (50, 50, 50), -1)
            cv2.rectangle(frame, (10, 45), (10 + bar_w, 60), (0, 200, 0), -1)
            cv2.putText(frame, f"Settling {elapsed:.1f}s / 1.0s",
                        (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1)

        if detected:
            cx     = detected[0][1]
            delta  = cx - PICK_REF_CX
            j1_adj = round(delta * J1_SCALE, 4)
            info   = f"cx={cx}  delta={delta:+d}px  J1_adj={j1_adj} rad"
            cv2.putText(frame, info, (10, FRAME_H - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)


app = PickerApp()
app.run()