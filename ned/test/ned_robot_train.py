#!/usr/bin/env python3
"""
NED2 Conveyor-Belt Colour Sorter
=================================
Hardware  : Niryo NED2 (6-DOF) + Conveyor + End-of-arm Camera + Gripper
Objects   : Same size, 3 colours only (RED / GREEN / BLUE)

Menu
────
  1  Train   – teach Watch position + per-colour Drop positions
  2  Run     – auto-sort  (+ live teach for unknown pick-up coords)
  3  Clear   – wipe all saved pick-up anchors
  4  Exit    – stop everything and quit

Camera window is open at ALL times (train + run).
Pick-up anchors require PIXEL-EXACT (cx, cy) match for auto mode.
Each anchor stores an APPROACH position + a PICK position (2 × 6 joints).
"""

# ── imports ────────────────────────────────────────────────────────
import json, sys, time, threading
from pathlib import Path

import cv2
import numpy as np

try:
    from pyniryo2 import NiryoRobot, ConveyorDirection
except ImportError:
    sys.exit("pyniryo2 not found – install with:  pip install pyniryo2")


# ═══════════════════════════════════════════════════════════════════
#  CONFIGURATION  (edit to taste)
# ═══════════════════════════════════════════════════════════════════
ROBOT_IP         = "10.10.10.10"
CONVEYOR_SPEED   = 50
CONVEYOR_DIR     = ConveyorDirection.FORWARD   # change if belt runs backwards

WATCH_DROP_FILE  = Path.home() / ".ned2_watch_drop.json"
PICK_MAP_FILE    = Path.home() / ".ned2_pick_map.json"

FRAME_W, FRAME_H = 640, 480                   # camera frame size

# detection zone rectangle (pixels inside the frame)
ZONE_X_MIN, ZONE_X_MAX = 100, 540
ZONE_Y_MIN, ZONE_Y_MAX = 160, 360

# HSV ranges — ONLY red, green, blue are accepted
COLOR_RANGES = {
    "red":   [([0,   90,  50], [12,  255, 255]),   # lower-red hue wrap
              ([165, 90,  50], [180, 255, 255])],   # upper-red hue wrap
    "blue":  [([95,  90,  40], [145, 255, 255])],
    "green": [([35,  40,  40], [85,  255, 255])],
}

# BGR colours for drawing on the OpenCV window
DRAW_COLORS = {
    "red":   (0,   0,   255),
    "blue":  (255, 100, 0),
    "green": (0,   210, 0),
}

COLOURS            = ["red", "green", "blue"]
WINDOW_NAME        = "NED2 Colour Sorter"
MIN_CONTOUR_AREA   = 500       # px² – ignore smaller blobs

DETECT_SETTLE_SEC  = 1.0       # belt keeps running this long after 1st detect
POST_STOP_SETTLE   = 0.5       # pause after belt stops (vibration settles)
GRIP_PAUSE         = 0.4       # pause after every grip / release
CAM_GRAB_INTERVAL  = 0.05      # seconds between camera grabs (~20 fps)


# ═══════════════════════════════════════════════════════════════════
#  SHARED STATE
# ═══════════════════════════════════════════════════════════════════
robot:       NiryoRobot = None                 # assigned in main()
conveyor_id             = None

_cam_lock     = threading.Lock()
_latest_frame = None                           # numpy BGR | None
_cam_running  = False
_overlay      = []                             # lines shown top-left


def _set_overlay(*lines):
    """Set the yellow overlay text shown on the camera window."""
    global _overlay
    _overlay = list(lines)


def _load(path):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None

def _save(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def load_watch_drop():
    return _load(WATCH_DROP_FILE)

def save_watch_drop(d):
    _save(WATCH_DROP_FILE, d)

def load_pick_map():
    d = _load(PICK_MAP_FILE)
    return d if d else {"anchors": []}

def save_pick_map(d):
    _save(PICK_MAP_FILE, d)



def detect_colours(frame):
   
    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    zone = np.zeros(frame.shape[:2], np.uint8)
    zone[ZONE_Y_MIN:ZONE_Y_MAX, ZONE_X_MIN:ZONE_X_MAX] = 255

    results = []
    for colour in COLOURS:
        mask = np.zeros(frame.shape[:2], np.uint8)
        for lo, hi in COLOR_RANGES[colour]:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8),
                                     np.array(hi, np.uint8))
        mask &= zone

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < MIN_CONTOUR_AREA:
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            results.append(dict(
                cx    = int(M["m10"] / M["m00"]),
                cy    = int(M["m01"] / M["m00"]),
                color = colour,
                area  = area,
            ))
    return results


def _cam_grab():
    """Background: continuously pull frames from the robot camera."""
    global _latest_frame
    while _cam_running:
        try:
            raw = robot.vision.get_img_compressed()
            buf = raw if isinstance(raw, (bytes, bytearray)) else bytes(raw)
            img = cv2.imdecode(np.frombuffer(buf, np.uint8),
                               cv2.IMREAD_COLOR)
            if img is not None:
                img = cv2.resize(img, (FRAME_W, FRAME_H))
                with _cam_lock:
                    _latest_frame = img
        except Exception:
            pass
        time.sleep(CAM_GRAB_INTERVAL)


def _cam_show():
    """Background: render annotated frames in an OpenCV window."""
    global _cam_running
    while _cam_running:
        with _cam_lock:
            frame = _latest_frame.copy() if _latest_frame is not None else None
        if frame is None:
            time.sleep(0.05)
            continue

        # ── detection-zone rectangle ────────────────────────
        cv2.rectangle(frame,
                      (ZONE_X_MIN, ZONE_Y_MIN),
                      (ZONE_X_MAX, ZONE_Y_MAX),
                      (255, 255, 0), 2)
        cv2.putText(frame, "Detection Zone",
                    (ZONE_X_MIN, ZONE_Y_MIN - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        # ── live detected blobs ─────────────────────────────
        for d in detect_colours(frame):
            bgr = DRAW_COLORS[d["color"]]
            cx, cy = d["cx"], d["cy"]
            cv2.circle(frame, (cx, cy), 7, bgr, -1)
            label = f'{d["color"]} ({cx},{cy})'
            cv2.putText(frame, label, (cx + 10, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, bgr, 1)

        # ── saved anchor crosses (yellow) ───────────────────
        for a in load_pick_map().get("anchors", []):
            cv2.drawMarker(frame, (a["cx"], a["cy"]),
                           (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
            cv2.putText(frame, f'anchor({a["cx"]},{a["cy"]})',
                        (a["cx"] + 8, a["cy"] + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 255), 1)

        # ── overlay status text ─────────────────────────────
        for i, line in enumerate(_overlay):
            cv2.putText(frame, line, (10, 24 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(50) & 0xFF == ord("q"):
            _cam_running = False
            break


def _grab_frame():
    with _cam_lock:
        return _latest_frame.copy() if _latest_frame is not None else None


def _start_camera():
    global _cam_running
    _cam_running = True
    threading.Thread(target=_cam_grab, daemon=True).start()
    threading.Thread(target=_cam_show, daemon=True).start()
    time.sleep(1.0)


def _stop_camera():
    global _cam_running
    _cam_running = False
    time.sleep(0.3)
    cv2.destroyAllWindows()


# ═══════════════════════════════════════════════════════════════════
#  ANCHOR HELPERS  (pixel-exact match)
# ═══════════════════════════════════════════════════════════════════
def find_anchor(cx, cy, pm):
    """Return the anchor dict whose (cx,cy) EXACTLY matches, or None."""
    for a in pm.get("anchors", []):
        if a["cx"] == cx and a["cy"] == cy:
            return a
    return None


def upsert_anchor(cx, cy, approach_j, pick_j, pm):
    """Insert or overwrite the anchor for the given pixel coords."""
    pm["anchors"] = [a for a in pm["anchors"]
                     if not (a["cx"] == cx and a["cy"] == cy)]
    pm["anchors"].append(dict(
        cx              = cx,
        cy              = cy,
        approach_joints = approach_j,
        pick_joints     = pick_j,
    ))
    save_pick_map(pm)

def _calibrate():
    print("[ARM]  Calibrating …")
    robot.arm.calibrate_auto()
    print("[ARM]  Calibration complete.")


def _move(joints, tag="target"):
    j = [round(v, 4) for v in joints]
    print(f"[ARM]  -> {tag}  {j}")
    robot.arm.move_joints(*joints)


def _joints():
    return list(robot.arm.get_joints())


def _learn_on():
    robot.arm.set_learning_mode(True)
    print("[ARM]  Free-move ON  (move the arm by hand)")


def _learn_off():
    robot.arm.set_learning_mode(False)
    print("[ARM]  Free-move OFF")


def _grip():
    robot.tool.grasp_with_tool()
    time.sleep(GRIP_PAUSE)


def _release():
    robot.tool.release_with_tool()
    time.sleep(GRIP_PAUSE)


def _belt_on():
    if conveyor_id is not None:
        robot.conveyor.run_conveyor(conveyor_id,
                                    CONVEYOR_SPEED, CONVEYOR_DIR)
        print("[BELT] Running")


def _belt_off():
    if conveyor_id is not None:
        robot.conveyor.stop_conveyor(conveyor_id)
        print("[BELT] Stopped")


def menu_train():
    """Interactively teach the Watch position and three Drop positions."""
    data = load_watch_drop() or {}

    # ── watch position ──────────────────────────────────────
    _set_overlay("TRAIN: Move arm to WATCH position")
    print("\n──── WATCH position ────")
    print("Move the arm so the camera overlooks the conveyor belt.")
    _learn_on()
    input("  Press ENTER when ready … ")
    _learn_off()
    data["watch_joints"] = _joints()
    print(f"  Saved watch: {[round(j,4) for j in data['watch_joints']]}")

    # ── per-colour drop positions ───────────────────────────
    data.setdefault("drop_joints", {})
    for colour in COLOURS:
        _set_overlay(f"TRAIN: Move arm to {colour.upper()} DROP")
        print(f"\n──── {colour.upper()} drop position ────")
        print(f"Move the arm to the drop location for {colour.upper()} objects.")
        _learn_on()
        input(f"  Press ENTER when ready … ")
        _learn_off()
        data["drop_joints"][colour] = _joints()
        print(f"  Saved {colour} drop: "
              f"{[round(j,4) for j in data['drop_joints'][colour]]}")

    save_watch_drop(data)
    _set_overlay("TRAIN: All positions saved!")
    print("\n✓  Watch + Drop positions saved to disk.")
    time.sleep(2)
    _set_overlay()


def menu_run():
   
   
    wd = load_watch_drop()
    if not wd or "watch_joints" not in wd:
        print("\n✗  Watch position not trained – run option 1 first.")
        return
    for c in COLOURS:
        if c not in wd.get("drop_joints", {}):
            print(f"\n✗  Drop position for {c} missing – run option 1 first.")
            return

    watch = wd["watch_joints"]
    drops = wd["drop_joints"]
    pm    = load_pick_map()

    _release()
    _move(watch, "WATCH")

    print("\n═══════════════════════════════════")
    print("  RUNNING  –  press Ctrl-C to stop")
    print("═══════════════════════════════════\n")

    try:
        while True:
            # ── 1. go to watch, start belt ──────────────────
            _move(watch, "WATCH")
            _set_overlay("RUN: Conveyor ON – waiting for object …")
            _belt_on()

            # ── 2. wait until a coloured object appears ─────
            det = None
            while det is None:
                f = _grab_frame()
                if f is not None:
                    hits = detect_colours(f)
                    if hits:
                        det = max(hits, key=lambda d: d["area"])
                time.sleep(CAM_GRAB_INTERVAL)

            colour_found = det["color"]
            _set_overlay(
                f"DETECTED: {colour_found} at ({det['cx']},{det['cy']})",
                f"Stopping belt in {DETECT_SETTLE_SEC}s …"
            )
            print(f"[DET]  First sight: {colour_found}  "
                  f"({det['cx']}, {det['cy']})")

            # ── 3. keep belt running briefly, then stop ─────
            time.sleep(DETECT_SETTLE_SEC)
            _belt_off()
            time.sleep(POST_STOP_SETTLE)

            # ── 4. re-detect final position after full stop ─
            f = _grab_frame()
            if f is not None:
                hits = detect_colours(f)
                if hits:
                    det = max(hits, key=lambda d: d["area"])

            cx, cy, colour = det["cx"], det["cy"], det["color"]
            _set_overlay(f"Object: {colour} @ ({cx},{cy})")
            print(f"[DET]  Final pos : {colour}  ({cx}, {cy})")

            # ── 5. exact-match anchor lookup ────────────────
            pm     = load_pick_map()
            anchor = find_anchor(cx, cy, pm)

            if anchor is not None:
                # ═══ AUTO PICK & DROP ═══════════════════════
                _set_overlay(f"AUTO: Picking {colour} @ ({cx},{cy})")
                print(f"[AUTO] Exact anchor match → auto-pick")

                _move(anchor["approach_joints"], "APPROACH")
                _move(anchor["pick_joints"],     "PICK")
                _grip()
                _move(anchor["approach_joints"], "LIFT")
                _move(drops[colour],             f"{colour.upper()} DROP")
                _release()

                _set_overlay(f"AUTO: {colour} sorted ✓")
                print(f"[AUTO] {colour.upper()} object sorted ✓")
                time.sleep(1)

            else:
                # ═══ MANUAL TEACH ═══════════════════════════
                taught = False
                while not taught:
                    print(f"\n[TEACH] No anchor for pixel ({cx},{cy}).")

                    # ── step A: approach position ───────────
                    _set_overlay(
                        f"TEACH: ({cx},{cy})",
                        "Step 1/2 – move arm ABOVE the object (approach)"
                    )
                    print("  Step 1: Move arm ABOVE the object "
                          "(approach / hover position).")
                    _learn_on()
                    input("  Press ENTER when arm is at APPROACH … ")
                    _learn_off()
                    approach_j = _joints()
                    print(f"  Approach recorded: "
                          f"{[round(j,4) for j in approach_j]}")

                    # ── step B: pick position ───────────────
                    _set_overlay(
                        f"TEACH: ({cx},{cy})",
                        "Step 2/2 – lower arm to PICK position"
                    )
                    print("  Step 2: Lower arm to the object "
                          "(pick / grasp position).")
                    _learn_on()
                    input("  Press ENTER when arm is at PICK … ")
                    _learn_off()
                    pick_j = _joints()
                    print(f"  Pick recorded   : "
                          f"{[round(j,4) for j in pick_j]}")

                    # ── step C: VERIFY ──────────────────────
                    _set_overlay("TEST: Returning to WATCH …")
                    print("\n  ── VERIFY ──")
                    _move(watch, "WATCH (verify)")
                    _set_overlay("TEST: Auto-moving to APPROACH …")
                    _move(approach_j, "APPROACH (verify)")
                    _set_overlay("TEST: Auto-moving to PICK …")
                    _move(pick_j, "PICK (verify)")

                    ok = input("  Is the arm at the correct pick "
                               "position? (y/n): ").strip().lower()

                    if ok == "y":
                        # pick, drop, save
                        _grip()
                        _move(approach_j, "LIFT")
                        _move(drops[colour], f"{colour.upper()} DROP")
                        _release()
                        upsert_anchor(cx, cy, approach_j, pick_j, pm)
                        _set_overlay(f"TEACH: Anchor ({cx},{cy}) saved ✓")
                        print(f"[TEACH] Anchor ({cx},{cy}) saved ✓")
                        taught = True
                        time.sleep(1)

                    else:
                        # retrain
                        _release()
                        _set_overlay("TEACH: Retrain – reposition arm")
                        print("[TEACH] Position rejected – retraining …")
                        _move(watch, "WATCH")
                        print("  Ensure the object is still at the "
                              "same spot on the belt.")
                        input("  Press ENTER when ready to retrain … ")

            # ── 6. back to watch for the next cycle ─────────
            _release()
            # loop continues from the top

    except KeyboardInterrupt:
        _belt_off()
        _set_overlay("Stopped by user")
        print("\n[STOP] Returning to menu …")
        time.sleep(1)
        _set_overlay()



def menu_clear():
    pm = load_pick_map()
    n  = len(pm.get("anchors", []))
    if n == 0:
        print("\nNo anchors to clear.")
        return
    print(f"\nCurrently stored anchors ({n}):")
    for a in pm["anchors"]:
        print(f"  ({a['cx']}, {a['cy']})")
    confirm = input(f"Delete all {n} anchor(s)? (y/n): ").strip().lower()
    if confirm == "y":
        pm["anchors"] = []
        save_pick_map(pm)
        _set_overlay("Anchors cleared ✓")
        print(f"✓  {n} anchor(s) deleted.")
        time.sleep(2)
        _set_overlay()
    else:
        print("Cancelled.")


def main():
    global robot, conveyor_id

    print("=" * 56)
    print("   NED2 Conveyor-Belt Colour Sorter")
    print("=" * 56)

    # ── connect to robot ────────────────────────────────────
    print(f"\nConnecting to NED2 at {ROBOT_IP} …")
    robot = NiryoRobot(ROBOT_IP)
    print("Connected ✓")

    # ── calibrate ───────────────────────────────────────────
    _calibrate()

    # ── tool ────────────────────────────────────────────────
    robot.tool.update_tool()
    _release()

    # ── conveyor ────────────────────────────────────────────
    conveyor_id = robot.conveyor.set_conveyor()
    print(f"Conveyor enabled  (id = {conveyor_id})")

    # ── camera always on ────────────────────────────────────
    _start_camera()

    # ── if trained positions exist, go straight to watch ────
    wd = load_watch_drop()
    if wd and "watch_joints" in wd:
        print("Existing watch position found – moving there …")
        _move(wd["watch_joints"], "WATCH")

    # ── menu loop ───────────────────────────────────────────
    try:
        while True:
            if not _cam_running:               # user pressed 'q'
                break

            print()
            print("┌──────────────────────────────────────┐")
            print("│            M  E  N  U                │")
            print("├──────────────────────────────────────┤")
            print("│  1  Train watch + drop positions     │")
            print("│  2  Run   (auto-sort / live teach)   │")
            print("│  3  Clear pick-up anchors            │")
            print("│  4  Stop  & exit                     │")
            print("└──────────────────────────────────────┘")

            choice = input("  Select (1-4): ").strip()

            if   choice == "1":  menu_train()
            elif choice == "2":  menu_run()
            elif choice == "3":  menu_clear()
            elif choice == "4":  break
            else:                print("  Invalid choice – try again.")

    except KeyboardInterrupt:
        pass

    finally:
        # ── clean shutdown ──────────────────────────────────
        print("\nShutting down …")
        _belt_off()
        _stop_camera()
        robot.arm.set_learning_mode(True)
        try:
            robot.conveyor.unset_conveyor(conveyor_id)
        except Exception:
            pass
        robot.end()
        print("Goodbye.\n")


# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()