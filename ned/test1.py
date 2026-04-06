import time
import cv2
import numpy as np
from pyniryo import NiryoRobot, ConveyorDirection, JointsPosition

ROBOT_IP = "10.10.10.10"

WATCH_JOINTS    = [-1.6459,  0.048,  -0.7976,  0.0875, -1.0064, -0.0919]
APPROACH_JOINTS = [-1.8712, -0.4565, -0.4386, -0.0122, -0.991,  -0.0919]
PICK_JOINTS     = [-1.8818, -0.505,  -0.478,   0.0277, -0.8607, -0.2331]
LIFT_JOINTS     = [-1.7159, -0.1157, -0.478,   0.0553, -0.8775, -0.23  ]
DROP_JOINTS     = [-1.7372, -0.9807,  0.5688,  0.086,  -0.8867, -0.1441]

PICK_REF_CX  = 320    
J1_SCALE     = 0.001 
J1_MAX_SHIFT = 0.15   

FRAME_W    = 640
FRAME_H    = 480
ZONE_Y_MIN = 120
ZONE_Y_MAX = 420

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
                 (255, 255, 0), 1)
        cv2.putText(frame, "ref", (PICK_REF_CX + 4, ZONE_Y_MIN + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        for color_name, (lower, upper) in COLOR_RANGES.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            mask = cv2.erode(mask,  None, iterations=2)
            mask = cv2.dilate(mask, None, iterations=2)

            for cnt in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                if cv2.contourArea(cnt) < 800:
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                cx, cy  = x + bw // 2, y + bh // 2
                in_zone = ZONE_Y_MIN < cy < ZONE_Y_MAX
                dc      = DRAW_COLORS[color_name]
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), dc, 3 if in_zone else 1)
                cv2.putText(frame, color_name, (x, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, dc, 2)
                if in_zone:
                    cv2.circle(frame, (cx, cy), 5, dc, -1)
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
            return cv2.imdecode(np.frombuffer(img, dtype=np.uint8), cv2.IMREAD_COLOR)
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
        delta    = cx - PICK_REF_CX
        raw_shift = -(delta * J1_SCALE)
        # Clamp: J1 can only nudge ±J1_MAX_SHIFT from the trained position
        clamped  = max(-J1_MAX_SHIFT, min(J1_MAX_SHIFT, raw_shift))
        j1_new   = base_joints[0] + clamped
        print(f"  cx={cx}  delta={delta}px  shift={round(raw_shift,4)}"
              f"  clamped={round(clamped,4)}"
              f"  J1: {round(base_joints[0], 4)} → {round(j1_new, 4)}")
        return [j1_new] + list(base_joints[1:])

    def pick_sequence(self, cx, color):
        approach = self._shift_j1(APPROACH_JOINTS, cx)
        pick     = self._shift_j1(PICK_JOINTS,     cx)
        lift     = self._shift_j1(LIFT_JOINTS,     cx)

        print(f"  → APPROACH")
        if not self.safe_move(approach):
            return False
        time.sleep(0.4)

        print(f"  → Opening gripper near object")
        self.robot.release_with_tool()
        time.sleep(0.5)

        print(f"  → PICK (descend)")
        if not self.safe_move(pick):
            self.robot.release_with_tool()
            return False
        time.sleep(0.6)

        print(f"  → Closing gripper")
        self.robot.grasp_with_tool()
        time.sleep(0.8)

        print(f"  → LIFT")
        if not self.safe_move(lift):
            return False
        time.sleep(0.5)

        print(f"  → DROP ({color})")
        if not self.safe_move(DROP_JOINTS):
            return False
        time.sleep(0.5)

        print(f"  → Release")
        self.robot.release_with_tool()
        time.sleep(0.5)

        print(f"  → Back to WATCH")
        if not self.safe_move(WATCH_JOINTS):
            return False
        time.sleep(0.4)

        print(f"  Pick complete ✓\n")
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
        print("Watching belt — press Q to quit\n")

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
            print(f"\n--- {color_name.upper()} at cx={cx} ---")
            self.picking = True
            self.robot.stop_conveyor()
            time.sleep(0.5)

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
            bar_w   = int(min(elapsed / 1.0, 1.0) * 200)
            cv2.rectangle(frame, (10, 45), (210, 60), (60, 60, 60), -1)
            cv2.rectangle(frame, (10, 45), (10 + bar_w, 60), (0, 200, 0), -1)
            cv2.putText(frame, f"Settling {elapsed:.1f}s", (10, 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

        if detected:
            cx        = detected[0][1]
            delta     = cx - PICK_REF_CX
            raw       = round(-delta * J1_SCALE, 4)
            clamped   = round(max(-J1_MAX_SHIFT, min(J1_MAX_SHIFT, raw)), 4)
            clamp_str = f" (clamped!)" if raw != clamped else ""
            cv2.putText(frame,
                        f"cx={cx}  J1 shift={clamped}rad{clamp_str}",
                        (10, FRAME_H - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)


app = PickerApp()
app.run()