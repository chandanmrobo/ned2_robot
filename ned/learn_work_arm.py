import json
import time
from pathlib import Path

import cv2
import numpy as np
from pyniryo import ConveyorDirection, JointsPosition, NiryoRobot

ROBOT_IP         = "10.10.10.10"
CONVEYOR_SPEED   = 50
WATCH_DROP_FILE  = Path.home() / ".ned2_watch_drop.json"
PICK_MAP_FILE    = Path.home() / ".ned2_pick_map.json"

FRAME_W, FRAME_H = 640, 480
ZONE_Y_MIN       = 160
ZONE_Y_MAX       = 360

HOUGH_DP         = 1.0
HOUGH_MIN_DIST   = 35
HOUGH_PARAM1     = 50
HOUGH_PARAM2     = 22
COIN_MIN_R       = 12
COIN_MAX_R       = 50
COLOUR_THRESHOLD = 0.50

IDW_NEIGHBOURS   = 4
IDW_POWER        = 2.0

COLOR_RANGES = {
    "red":   [([  0, 120,  70], [ 10, 255, 255]),
              ([170, 120,  70], [180, 255, 255])],
    "blue":  [([100, 130,  50], [140, 255, 255])],
    "green": [([38,   55,  50], [ 82, 255, 255])],
}
DRAW_COLORS = {
    "red":   (  0,   0, 255),
    "blue":  (255, 100,   0),
    "green": (  0, 210,   0),
}
COLOURS = ["red", "blue", "green"]


class PickMap:

    def __init__(self):
        self.anchors = []
        self._load()

    def _load(self):
        if PICK_MAP_FILE.exists():
            try:
                self.anchors = json.loads(PICK_MAP_FILE.read_text())
                print(f"[pick_map] Loaded {len(self.anchors)} anchor(s)")
            except Exception as e:
                print(f"[pick_map] Load error: {e}")
                self.anchors = []
        else:
            print("[pick_map] No pick map yet")

    def save(self):
        PICK_MAP_FILE.write_text(json.dumps(self.anchors, indent=2))
        print(f"[pick_map] Saved {len(self.anchors)} anchor(s)")

    def add(self, cx, cy, approach_joints, pick_joints):
        cx              = int(cx)
        cy              = int(cy)
        approach_joints = [float(v) for v in approach_joints]
        pick_joints     = [float(v) for v in pick_joints]

        for a in self.anchors:
            if np.hypot(a["cx"] - cx, a["cy"] - cy) < 20:
                a.update({
                    "cx":       cx,
                    "cy":       cy,
                    "approach": approach_joints,
                    "pick":     pick_joints,
                })
                print(f"[pick_map] Updated anchor near ({cx},{cy})")
                self.save()
                return

        self.anchors.append({
            "cx":       cx,
            "cy":       cy,
            "approach": approach_joints,
            "pick":     pick_joints,
        })
        print(f"[pick_map] Added anchor at ({cx},{cy})  total={len(self.anchors)}")
        self.save()

    def predict(self, cx, cy):
        n = len(self.anchors)
        if n == 0:
            return None
        if n == 1:
            a = self.anchors[0]
            return list(a["approach"]), list(a["pick"])

        dists = [np.hypot(a["cx"] - cx, a["cy"] - cy) for a in self.anchors]

        for i, d in enumerate(dists):
            if d < 1e-6:
                a = self.anchors[i]
                return list(a["approach"]), list(a["pick"])

        k       = min(IDW_NEIGHBOURS, n)
        idxs    = np.argsort(dists)[:k]
        weights = np.array([1.0 / (dists[i] ** IDW_POWER) for i in idxs])
        weights /= weights.sum()

        approach = np.zeros(6)
        pick     = np.zeros(6)
        for w, i in zip(weights, idxs):
            a         = self.anchors[i]
            approach += w * np.array(a["approach"])
            pick     += w * np.array(a["pick"])

        return approach.tolist(), pick.tolist()

    def is_ready(self):
        return len(self.anchors) > 0

    def has_anchor_near(self, cx, cy, threshold_px=15):
        return any(
            np.hypot(a["cx"] - cx, a["cy"] - cy) < threshold_px
            for a in self.anchors
        )

    def summary(self):
        if not self.anchors:
            return "No anchors yet"
        pts = ", ".join(f"({a['cx']},{a['cy']})" for a in self.anchors)
        return f"{len(self.anchors)} anchor(s): {pts}"


class WatchDropStore:

    def __init__(self):
        self.watch      = None
        self.drop_red   = None
        self.drop_blue  = None
        self.drop_green = None
        self._load()

    def _load(self):
        if WATCH_DROP_FILE.exists():
            try:
                d = json.loads(WATCH_DROP_FILE.read_text())
                self.watch      = d.get("watch")
                self.drop_red   = d.get("drop_red")
                self.drop_blue  = d.get("drop_blue")
                self.drop_green = d.get("drop_green")
                print(f"[watch_drop] Loaded from {WATCH_DROP_FILE}")
            except Exception as e:
                print(f"[watch_drop] Load error: {e}")

    def save(self):
        WATCH_DROP_FILE.write_text(json.dumps({
            "watch":      self.watch,
            "drop_red":   self.drop_red,
            "drop_blue":  self.drop_blue,
            "drop_green": self.drop_green,
        }, indent=2))
        print("[watch_drop] Saved")

    def drop_for(self, colour):
        return {
            "red":   self.drop_red,
            "blue":  self.drop_blue,
            "green": self.drop_green,
        }.get(colour)

    def set_drop(self, colour, joints):
        joints = [float(v) for v in joints]
        if colour == "red":
            self.drop_red = joints
        elif colour == "blue":
            self.drop_blue = joints
        elif colour == "green":
            self.drop_green = joints

    def ready(self):
        return (self.watch      is not None and
                self.drop_red   is not None and
                self.drop_blue  is not None and
                self.drop_green is not None)

    def status(self):
        lines = [
            f"  WATCH      : {'ready' if self.watch      else 'not taught'}",
            f"  DROP red   : {'ready' if self.drop_red   else 'not taught'}",
            f"  DROP blue  : {'ready' if self.drop_blue  else 'not taught'}",
            f"  DROP green : {'ready' if self.drop_green else 'not taught'}",
        ]
        return "\n".join(lines)


class Robot:

    def __init__(self):
        print(f"Connecting to NED2 at {ROBOT_IP} ...")
        self.r           = NiryoRobot(ROBOT_IP)
        self.r.calibrate_auto()
        self.r.set_learning_mode(False)
        self.r.update_tool()
        self.r.clear_collision_detected()
        self.conveyor_id = None
        print("Connected\n")

    def move(self, joints, speed=60):
        for attempt in range(5):
            try:
                self.r.clear_collision_detected()
                self.r.set_arm_max_velocity(speed)
                self.r.move(JointsPosition(*joints))
                return True
            except Exception as e:
                print(f"  Move attempt {attempt+1} failed: {e}")
                try:
                    self.r.clear_collision_detected()
                except Exception:
                    pass
                time.sleep(0.5)
        print("  All moves failed")
        return False

    def get_joints(self):
        return [float(v) for v in self.r.get_joints()]

    def free_move_on(self):
        self.r.set_learning_mode(True)

    def free_move_off(self):
        self.r.set_learning_mode(False)

    def open_gripper(self):
        self.r.release_with_tool()

    def close_gripper(self):
        self.r.grasp_with_tool()

    def get_frame(self):
        try:
            img = self.r.get_img_compressed()
            return cv2.imdecode(
                np.frombuffer(img, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return None

    def conveyor_start(self):
        try:
            self.conveyor_id = self.r.set_conveyor()
            self.r.run_conveyor(self.conveyor_id,
                                speed=CONVEYOR_SPEED,
                                direction=ConveyorDirection.FORWARD)
            print(f"Conveyor started speed={CONVEYOR_SPEED}")
        except Exception as e:
            print(f"Conveyor start failed: {e}")

    def conveyor_stop(self):
        try:
            if self.conveyor_id:
                self.r.stop_conveyor(self.conveyor_id)
        except Exception as e:
            print(f"Conveyor stop failed: {e}")

    def conveyor_resume(self):
        try:
            if self.conveyor_id:
                self.r.run_conveyor(self.conveyor_id,
                                    speed=CONVEYOR_SPEED,
                                    direction=ConveyorDirection.FORWARD)
        except Exception as e:
            print(f"Conveyor resume failed: {e}")

    def disconnect(self):
        try:
            if self.conveyor_id:
                self.r.stop_conveyor(self.conveyor_id)
                self.r.unset_conveyor(self.conveyor_id)
        except Exception:
            pass
        self.r.close_connection()


class ColorBlobDetector:

    MIN_BLOB_AREA = 400

    def scan(self, frame):
        roi = frame[ZONE_Y_MIN:ZONE_Y_MAX, 0:FRAME_W]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        best_colour, best_cx, best_cy, best_area = None, 0, 0, 0

        for colour, ranges in COLOR_RANGES.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            mask = cv2.erode(mask,  None, iterations=1)
            mask = cv2.dilate(mask, None, iterations=2)

            cnts, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for c in cnts:
                area = cv2.contourArea(c)
                if area < self.MIN_BLOB_AREA:
                    continue
                M = cv2.moments(c)
                if M["m00"] == 0:
                    continue
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"]) + ZONE_Y_MIN
                if area > best_area:
                    best_colour, best_cx, best_cy, best_area = colour, cx, cy, area

        return (best_colour, best_cx, best_cy) if best_colour else None


class CoinDetector:

    def _build_colour_masks(self, hsv_roi):
        masks = {}
        for colour, ranges in COLOR_RANGES.items():
            m = np.zeros(hsv_roi.shape[:2], dtype=np.uint8)
            for lo, hi in ranges:
                m |= cv2.inRange(hsv_roi, np.array(lo), np.array(hi))
            masks[colour] = m
        return masks

    def _classify(self, colour_masks, cx_roi, cy_roi, r):
        sample_r = max(4, int(r * 0.60))
        h, w     = next(iter(colour_masks.values())).shape
        disc     = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(disc, (cx_roi, cy_roi), sample_r, 255, -1)
        total = cv2.countNonZero(disc)
        if total == 0:
            return None
        best_name, best_ratio = None, 0.0
        for colour, mask in colour_masks.items():
            ratio = cv2.countNonZero(cv2.bitwise_and(mask, disc)) / total
            if ratio > best_ratio:
                best_ratio, best_name = ratio, colour
        return best_name if best_ratio >= COLOUR_THRESHOLD else None

    def detect(self, frame, anchors=None):
        roi_bgr      = frame[ZONE_Y_MIN:ZONE_Y_MAX, 0:FRAME_W]
        hsv_roi      = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        colour_masks = self._build_colour_masks(hsv_roi)
        gray_roi     = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        blur_roi     = cv2.GaussianBlur(gray_roi, (5, 5), 1)

        circles = cv2.HoughCircles(
            blur_roi, cv2.HOUGH_GRADIENT,
            dp=HOUGH_DP, minDist=HOUGH_MIN_DIST,
            param1=HOUGH_PARAM1, param2=HOUGH_PARAM2,
            minRadius=COIN_MIN_R, maxRadius=COIN_MAX_R,
        )

        cv2.rectangle(frame, (0, ZONE_Y_MIN), (FRAME_W, ZONE_Y_MAX),
                      (255, 220, 0), 1)

        if anchors:
            for a in anchors:
                cv2.circle(frame, (a["cx"], a["cy"]), 8, (0, 255, 180), 2)
                cv2.putText(frame, "T", (a["cx"] - 4, a["cy"] + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 180), 1)

        detections = []
        if circles is None:
            return frame, detections

        for rx, ry, r in np.round(circles[0]).astype(int):
            fx, fy = int(rx), int(ry + ZONE_Y_MIN)

            fully_inside = (
                fy - r >= ZONE_Y_MIN and
                fy + r <= ZONE_Y_MAX and
                fx - r >= 0          and
                fx + r <= FRAME_W
            )
            entering = not fully_inside and ZONE_Y_MIN < fy < ZONE_Y_MAX

            if entering:
                cv2.circle(frame, (fx, fy), r, (70, 70, 70), 1)
                continue
            if not fully_inside:
                continue

            colour = self._classify(colour_masks, rx, ry, r)
            dc     = DRAW_COLORS.get(colour) if colour else None

            if colour and dc:
                cv2.circle(frame, (fx, fy), r,  dc, 3)
                cv2.circle(frame, (fx, fy), 3,  dc, -1)
                cv2.putText(frame, colour, (fx - r, fy - r - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, dc, 2)
                detections.append((colour, fx, fy, r))
            else:
                cv2.circle(frame, (fx, fy), r, (60, 60, 60), 1)

        return frame, detections


def _teach_single_position(robot, label, current):
    if current:
        print(f"   Current: {[round(v,4) for v in current]}")
        robot.move(current, speed=30)
        time.sleep(0.3)
    input(f"   Press ENTER to enable free-move for {label}: ")
    robot.free_move_on()
    input(f"   Guide arm to {label}, then press ENTER: ")
    robot.free_move_off()
    time.sleep(0.3)
    joints = robot.get_joints()
    print(f"   {label} saved: {[round(v,4) for v in joints]}")
    return joints


def teach_watch_drop(robot, store):
    print("\n" + "-"*50)
    print("  Teaching WATCH + 3 DROP positions")
    print("-"*50)

    print("\n-- WATCH (arm looking at belt) --")
    action = input("   Press ENTER to teach, or 'skip': ").strip().lower()
    if action != "skip":
        store.watch = _teach_single_position(robot, "WATCH", store.watch)

    for colour in COLOURS:
        print(f"\n-- DROP for {colour.upper()} --")
        action = input("   Press ENTER to teach, or 'skip': ").strip().lower()
        if action != "skip":
            joints = _teach_single_position(robot, f"DROP_{colour}",
                                            store.drop_for(colour))
            store.set_drop(colour, joints)

    store.save()
    print("\nWATCH + DROP saved")
    if store.watch:
        robot.move(store.watch, speed=40)


def teach_pick_point(robot, pick_map, watch_joints, cx, cy):
    print(f"\n-- Teaching pick point ({cx},{cy}) --")
    print("   Step 1: APPROACH  (hover above coin, aligned, gripper open)")
    print("   Step 2: PICK      (gripper around coin at exact grab height)")

    robot.move(watch_joints, speed=40)
    time.sleep(0.3)

    print("\n   APPROACH position")
    input("   Press ENTER to enable free-move: ")
    robot.free_move_on()
    input("   Guide arm above coin, then press ENTER: ")
    robot.free_move_off()
    time.sleep(0.3)
    approach_joints = robot.get_joints()
    print(f"   APPROACH: {[round(v,4) for v in approach_joints]}")

    print("\n   PICK position")
    print("   Move arm DOWN until gripper fingers are on both sides of the coin")
    print("   at the exact height where it should close and hold")
    input("   Press ENTER to enable free-move: ")
    robot.free_move_on()
    input("   Guide gripper to exact pick height, then press ENTER: ")
    robot.free_move_off()
    time.sleep(0.3)
    pick_joints = robot.get_joints()
    print(f"   PICK: {[round(v,4) for v in pick_joints]}")

    pick_map.add(cx, cy, approach_joints, pick_joints)
    robot.move(watch_joints, speed=40)
    print(f"\n   Anchor ({cx},{cy}) saved  --  {pick_map.summary()}")


def recentre_coin(robot, detector, expected_colour, cx_prev, cy_prev, max_drift_px=60):
    best_cx, best_cy = cx_prev, cy_prev
    for _ in range(3):
        time.sleep(0.12)
        frame = robot.get_frame()
        if frame is None:
            continue
        _, detections = detector.detect(frame)
        for colour, cx, cy, r in detections:
            if colour != expected_colour:
                continue
            drift = np.hypot(cx - cx_prev, cy - cy_prev)
            if drift <= max_drift_px:
                best_cx, best_cy = cx, cy
                print(f"  [recentre] ({cx_prev},{cy_prev}) -> ({cx},{cy})  drift={drift:.1f}px")
                return best_cx, best_cy
    print(f"  [recentre] kept original ({cx_prev},{cy_prev})")
    return best_cx, best_cy


def execute_pick(robot, pick_map, watch_joints, wd, detector, cx, cy, colour):
    cx, cy = recentre_coin(robot, detector, colour, cx, cy)

    result = pick_map.predict(cx, cy)
    if result is None:
        print("  No pick map data")
        return False

    drop_joints = wd.drop_for(colour)
    if drop_joints is None:
        print(f"  No drop point for '{colour}'")
        return False

    approach_joints, pick_joints = result

    lift_joints    = list(pick_joints)
    lift_joints[1] = watch_joints[1]
    lift_joints[2] = watch_joints[2]

    print(f"  ({cx},{cy})  colour={colour}")

    print("  -> APPROACH")
    if not robot.move(approach_joints, speed=60):
        return False

    print("  -> Open gripper")
    robot.open_gripper()
    time.sleep(0.5)

    print("  -> PICK descend")
    if not robot.move(pick_joints, speed=20):
        robot.open_gripper()
        return False
    time.sleep(0.5)

    print("  -> Close gripper")
    robot.close_gripper()
    time.sleep(1.0)

    print("  -> LIFT")
    if not robot.move(lift_joints, speed=60):
        return False
    time.sleep(0.3)

    print(f"  -> DROP [{colour}]")
    if not robot.move(drop_joints, speed=60):
        return False
    time.sleep(0.3)

    print("  -> Release")
    robot.open_gripper()
    time.sleep(0.5)

    print("  -> WATCH")
    robot.move(watch_joints, speed=60)
    time.sleep(0.3)

    print("  Pick complete\n")
    return True


class Runner:

    BLOB_STABLE_S = 0.6
    HOUGH_RETRIES = 5

    def __init__(self, robot, wd, pick_map):
        self.robot       = robot
        self.wd          = wd
        self.pick_map    = pick_map
        self.blob_det    = ColorBlobDetector()
        self.coin_det    = CoinDetector()
        self.blob_since  = None
        self.blob_colour = None
        self.busy        = False

    def run(self):
        self.robot.move(self.wd.watch, speed=60)
        self.robot.open_gripper()
        time.sleep(0.5)
        self.robot.conveyor_start()

        print("\n=== Running  Q = quit ===\n")

        try:
            while True:
                frame = self.robot.get_frame()
                if frame is None:
                    time.sleep(0.05)
                    continue

                if not self.busy:
                    action, frame = self._phase1(frame)
                    if action == "stop":
                        self.busy = True
                        self._phase2()
                        self.blob_since  = None
                        self.blob_colour = None
                        self.busy        = False
                        self.robot.move(self.wd.watch, speed=60)
                        self.robot.open_gripper()
                        self.robot.conveyor_resume()
                        print("[runner] Belt resumed\n")
                        continue
                else:
                    cv2.putText(frame, "BUSY", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

                cv2.imshow("NED2 Carom Picker", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except KeyboardInterrupt:
            pass
        finally:
            cv2.destroyAllWindows()
            self.robot.conveyor_stop()

    def _phase1(self, frame):
        result = self.blob_det.scan(frame)

        cv2.rectangle(frame, (0, ZONE_Y_MIN), (FRAME_W, ZONE_Y_MAX),
                      (255, 220, 0), 1)
        for a in self.pick_map.anchors:
            cv2.circle(frame, (a["cx"], a["cy"]), 6, (0, 255, 180), 2)

        n  = len(self.pick_map.anchors)
        ac = (0, 210, 100) if n >= 3 else (0, 165, 255) if n > 0 else (0, 60, 255)
        cv2.putText(frame, f"Anchors:{n}", (FRAME_W - 120, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, ac, 2)
        cv2.putText(frame, "Scanning ...", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        if result is None:
            if self.blob_since is not None:
                print("Blob lost")
            self.blob_since  = None
            self.blob_colour = None
            return "watch", frame

        colour, cx, cy = result
        dc = DRAW_COLORS.get(colour, (200, 200, 200))

        if colour != self.blob_colour:
            self.blob_since  = time.time()
            self.blob_colour = colour
            print(f"[blob] {colour} in zone ...")

        elapsed = time.time() - self.blob_since
        bw      = int(min(elapsed, self.BLOB_STABLE_S) / self.BLOB_STABLE_S * 200)
        cv2.circle(frame, (cx, cy), 10, dc, 3)
        cv2.putText(frame, colour, (cx + 12, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, dc, 2)
        cv2.rectangle(frame, (10, 38), (210, 52), (40, 40, 40), -1)
        cv2.rectangle(frame, (10, 38), (10 + bw, 52), dc, -1)
        cv2.putText(frame, f"confirming {elapsed:.1f}s",
                    (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.43, dc, 1)

        if elapsed >= self.BLOB_STABLE_S:
            print(f"[blob] {colour} confirmed -- stopping belt")
            self.robot.conveyor_stop()
            return "stop", frame

        return "watch", frame

    def _phase2(self):
        colour = self.blob_colour
        cx, cy = None, None

        for attempt in range(self.HOUGH_RETRIES):
            time.sleep(0.12)
            frame = self.robot.get_frame()
            if frame is None:
                continue
            _, detections = self.coin_det.detect(frame, self.pick_map.anchors)
            for det_colour, dcx, dcy, dr in detections:
                if det_colour == colour:
                    cx, cy = dcx, dcy
                    print(f"[hough] Locked {colour} at ({cx},{cy})  attempt={attempt+1}")
                    break
            if cx is not None:
                break

        if cx is None:
            print(f"[hough] Could not lock {colour} -- skipping")
            return

        if self.pick_map.has_anchor_near(cx, cy):
            print(f"\n--- {colour.upper()} at ({cx},{cy}) -- PICKING ---")
            execute_pick(self.robot, self.pick_map,
                         self.wd.watch, self.wd,
                         self.coin_det, cx, cy, colour)
        else:
            print(f"\n--- {colour.upper()} at ({cx},{cy}) -- TEACHING ---")
            cv2.destroyAllWindows()
            teach_pick_point(self.robot, self.pick_map,
                             self.wd.watch, cx, cy)
            print(f"[runner] Taught ({cx},{cy})\n")


def menu():
    print("\n" + "="*50)
    print("  NED2 Carom Picker")
    print("="*50)

    robot    = Robot()
    wd       = WatchDropStore()
    pick_map = PickMap()

    while True:
        print(f"""
  Status:
{wd.status()}
    Pick map : {pick_map.summary()}

  [1] Teach WATCH + DROP positions
  [2] Run
  [3] Clear pick map
  [4] Quit
""")
        choice = input("  Your choice: ").strip()

        if choice == "1":
            teach_watch_drop(robot, wd)

        elif choice == "2":
            if not wd.ready():
                print("  Teach WATCH + DROP first (option 1)")
                continue
            runner = Runner(robot, wd, pick_map)
            runner.run()

        elif choice == "3":
            confirm = input("  Clear ALL anchors? (yes/no): ").strip().lower()
            if confirm == "yes":
                pick_map.anchors = []
                pick_map.save()
                print("  Pick map cleared")

        elif choice == "4":
            break
        else:
            print("  Enter 1-4")

    robot.disconnect()
    print("Goodbye")


if __name__ == "__main__":
    menu()