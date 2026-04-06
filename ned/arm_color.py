import json
import time
import cv2
import numpy as np
from pyniryo import NiryoRobot, JointsPosition

ROBOT_IP  = "10.10.10.10"
SAVE_FILE = "trained_positions.json"

POSITION_KEYS = {
    ord('w'): "WATCH",
    ord('a'): "APPROACH",
    ord('p'): "PICK",
    ord('l'): "LIFT",
    ord('d'): "DROP",
}

REPLAY_KEYS = {
    ord('W'): "WATCH",
    ord('A'): "APPROACH",
    ord('P'): "PICK",
    ord('L'): "LIFT",
    ord('D'): "DROP",
}

COLOR_RANGES = {
    "red":   ([0,   120,  70], [10,  255, 255]),
    "blue":  ([100, 150,  50], [140, 255, 255]),
    "green": ([40,  70,   50], [80,  255, 255]),
}

LABEL_COLOR    = (0,   255, 255)
RECORDED_COLOR = (0,   255, 0  )
WARNING_COLOR  = (0,   165, 255)
WHITE          = (255, 255, 255)
BLACK          = (0,   0,   0  )


class Trainer:
    def __init__(self, ip):
        print(f"Connecting to NED2 at {ip} ...")
        self.robot    = NiryoRobot(ip)
        self.robot.calibrate_auto()
        self.robot.clear_collision_detected()
        self.recorded     = {}
        self.pick_ref_cx  = None
        print("Connected")

    def get_joints(self):
        try:
            return [round(float(v), 4) for v in self.robot.get_joints()]
        except Exception:
            return [0.0] * 6

    def get_frame(self):
        try:
            img = self.robot.get_img_compressed()
            return cv2.imdecode(np.frombuffer(img, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return None

    def detect_object_cx(self, frame):
        if frame is None:
            return None
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        best = None
        best_area = 0
        for _, (lower, upper) in COLOR_RANGES.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            mask = cv2.erode(mask,  None, iterations=2)
            mask = cv2.dilate(mask, None, iterations=2)
            for cnt in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                area = cv2.contourArea(cnt)
                if area > 800 and area > best_area:
                    x, y, bw, bh = cv2.boundingRect(cnt)
                    best      = x + bw // 2
                    best_area = area
        return best

    def enter_learning_mode(self):
        self.robot.set_learning_mode(True)

    def exit_learning_mode(self):
        self.robot.set_learning_mode(False)
        self.robot.clear_collision_detected()

    def record(self, name, frame=None):
        joints = self.get_joints()
        self.recorded[name] = joints
        if name == "PICK" and frame is not None:
            cx = self.detect_object_cx(frame)
            if cx is not None:
                self.pick_ref_cx = cx
                print(f"  ✓ PICK recorded: {joints}  |  reference cx={cx}px")
            else:
                h, w = frame.shape[:2]
                self.pick_ref_cx = w // 2
                print(f"  ✓ PICK recorded: {joints}  |  no object detected, cx defaulted to {self.pick_ref_cx}")
        else:
            print(f"  ✓ {name} recorded: {joints}")
        return joints

    def replay(self, name):
        if name not in self.recorded:
            print(f"  '{name}' not recorded yet")
            return
        print(f"  Replaying {name} ...")
        self.exit_learning_mode()
        try:
            self.robot.clear_collision_detected()
            time.sleep(0.3)
            self.robot.set_arm_max_velocity(15)
            self.robot.move(JointsPosition(*self.recorded[name]))
            self.robot.set_arm_max_velocity(60)
            time.sleep(0.8)
        except Exception as e:
            print(f"  Replay failed: {e}")
        self.enter_learning_mode()
        print("  Back to learning mode")

    def save(self):
        data = dict(self.recorded)
        if self.pick_ref_cx is not None:
            data["PICK_REF_CX"] = self.pick_ref_cx
        with open(SAVE_FILE, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\nSaved {SAVE_FILE}")
        for name, val in data.items():
            print(f"  {name:12s} = {val}")

    def disconnect(self):
        self.robot.set_learning_mode(False)
        self.robot.close_connection()


def draw_overlay(frame, joints, recorded, pick_ref_cx, flash_msg, flash_end):
    h, w = frame.shape[:2]
    panel = frame.copy()
    cv2.rectangle(panel, (0, 0), (310, h), (20, 20, 20), -1)
    cv2.addWeighted(panel, 0.6, frame, 0.4, 0, frame)

    y = 25
    cv2.putText(frame, "NED2 TRAINER", (8, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, LABEL_COLOR, 2)
    y += 28
    cv2.line(frame, (5, y), (305, y), LABEL_COLOR, 1)
    y += 18

    entries = [
        ("w / W", "WATCH"),
        ("a / A", "APPROACH"),
        ("p / P", "PICK"),
        ("l / L", "LIFT"),
        ("d / D", "DROP"),
    ]
    for keys_str, name in entries:
        done  = name in recorded
        color = RECORDED_COLOR if done else WHITE
        tick  = "[OK]" if done else "    "
        cv2.putText(frame, f"{tick} {keys_str:<6}  {name}", (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1)
        y += 20

    y += 8
    cv2.putText(frame, "S=save  Q=quit", (8, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    y += 20
    cv2.line(frame, (5, y), (305, y), (80, 80, 80), 1)
    y += 14

    cv2.putText(frame, "Live joints:", (8, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, LABEL_COLOR, 1)
    y += 16
    for i, v in enumerate(joints):
        cv2.putText(frame, f"  J{i+1}: {v:+.4f}", (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1)
        y += 15

    y += 6
    if pick_ref_cx is not None:
        cv2.putText(frame, f"PICK ref cx: {pick_ref_cx}px", (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, RECORDED_COLOR, 1)
        y += 16

    # progress bar
    total = 5
    done  = sum(1 for n in ["WATCH","APPROACH","PICK","LIFT","DROP"] if n in recorded)
    bar_w = int(290 * done / total)
    cv2.rectangle(frame, (8, y), (298, y + 13), (60, 60, 60), -1)
    cv2.rectangle(frame, (8, y), (8 + bar_w, y + 13), RECORDED_COLOR, -1)
    cv2.putText(frame, f"{done}/{total}", (12, y + 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, BLACK, 1)
    y += 20

    if flash_msg and time.time() < flash_end:
        cv2.putText(frame, flash_msg, (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, WARNING_COLOR, 2)

    return frame


class TrainerApp:
    def __init__(self, ip):
        self.trainer     = Trainer(ip)
        self.flash_msg   = ""
        self.flash_end   = 0
        self.replay_next = None
        self.last_frame  = None

        self.trainer.enter_learning_mode()
        print("Learning mode ON — arm is soft, guide it freely")
        print("Keys work in the camera window\n")

    def run(self):
        cv2.namedWindow("NED2 Trainer", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("NED2 Trainer", 860, 520)

        try:
            while True:
                frame = self.trainer.get_frame()
                if frame is None:
                    if self.last_frame is not None:
                        frame = self.last_frame.copy()
                    else:
                        frame = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(frame, "No camera frame", (160, 240),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 200), 2)
                else:
                    self.last_frame = frame.copy()

                joints = self.trainer.get_joints()
                frame  = draw_overlay(frame, joints,
                                      self.trainer.recorded,
                                      self.trainer.pick_ref_cx,
                                      self.flash_msg, self.flash_end)

                cv2.imshow("NED2 Trainer", frame)

                if self.replay_next:
                    self.trainer.replay(self.replay_next)
                    self.replay_next = None

                key = cv2.waitKey(30) & 0xFF

                if key == ord('q'):
                    print("Quit without saving.")
                    break

                if key == ord('s'):
                    if self._can_save():
                        self.trainer.save()
                        break
                    continue

                if key in POSITION_KEYS:
                    name = POSITION_KEYS[key]
                    self.trainer.record(name, frame=self.last_frame)
                    self._flash(f"Saved {name}")
                    continue

                if key in REPLAY_KEYS:
                    name = REPLAY_KEYS[key]
                    self._flash(f"Replaying {name}...")
                    self.replay_next = name
                    continue

        except KeyboardInterrupt:
            pass
        finally:
            cv2.destroyAllWindows()
            self.trainer.disconnect()
            print("Done")

    def _flash(self, msg):
        self.flash_msg = msg
        self.flash_end = time.time() + 2.0

    def _can_save(self):
        missing = [n for n in ["WATCH","APPROACH","PICK","LIFT","DROP"]
                   if n not in self.trainer.recorded]
        if missing:
            print(f"Warning: missing {missing}")
            ans = input("Save anyway? (y/n): ").strip().lower()
            return ans == 'y'
        return True


print("=" * 52)
print(" NED2 Trainer  —  all keys work in camera window")
print("=" * 52)
print(" lowercase  →  record position")
print(" UPPERCASE  →  replay that position to verify")
print(" S          →  save & exit")
print(" Q          →  quit without saving")
print("=" * 52 + "\n")

app = TrainerApp(ROBOT_IP)
app.run()