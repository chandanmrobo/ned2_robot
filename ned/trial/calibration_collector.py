"""
calibration_collector.py
────────────────────────────────────────────────────────────────────────────────
STEP 1 of calibration.

What this script does:
  1. Connects to the robot and moves it to watch position (from anchors.json)
  2. Opens the live camera view
  3. You physically place 9 tape markers on the belt in a 3×3 grid
  4. You LEFT-CLICK each marker on screen — it records the pixel (cx, cy)
  5. You type the real-world mm position for each clicked point
  6. Everything is saved to calibration_raw.json

Controls in camera window:
  LEFT CLICK  → record a point at cursor position
  'u'         → undo last recorded point
  'c'         → clear all points and start over
  'q'         → quit and save whatever was collected
  's'         → save and exit (same as 'q' but explicit)

Output file: calibration_raw.json
────────────────────────────────────────────────────────────────────────────────
"""

import cv2
import json
import numpy as np
import os
import sys
import time

# ── Try importing robot libraries ────────────────────────────────────────────
try:
    from pyniryo import NiryoRobot
    from robot_controller import RobotController
    from anchor_manager import AnchorManager
    ROBOT_AVAILABLE = True
except ImportError:
    ROBOT_AVAILABLE = False
    print("[WARNING] pyniryo / robot_controller not found.")
    print("          Running in OFFLINE mode — camera will use webcam index 0.")

ROBOT_IP             = "10.10.10.10"
CALIBRATION_RAW_FILE = "calibration_raw.json"
VIEW_SIZE            = 640

# ── Colours ──────────────────────────────────────────────────────────────────
COL_CROSSHAIR  = (0,   255, 255)   # cyan
COL_SAVED      = (0,   200, 0  )   # green
COL_LABEL      = (255, 255, 255)   # white
COL_UNDO       = (0,   0,   255)   # red
COL_BOX        = (255, 255, 0  )   # yellow — detection zone reference
COL_GRID_LINE  = (80,  80,  80 )   # dark grey grid lines

# Detection zone constants (must match camera_controller.py)
_BOX_W = 560
_BOX_H = 220
BOX_X1 = (VIEW_SIZE - _BOX_W) // 2
BOX_Y1 = (VIEW_SIZE - _BOX_H) // 2
BOX_X2 = BOX_X1 + _BOX_W
BOX_Y2 = BOX_Y1 + _BOX_H

# ─────────────────────────────────────────────────────────────────────────────

class CalibrationCollector:
    def __init__(self):
        self._points      = []   # list of {"pixel": [u,v], "real_mm": [X,Y,Z]}
        self._cursor      = (0, 0)
        self._click_queue = []   # pixel coords waiting for real-world input
        self._robot_ctrl  = None
        self._cap         = None  # fallback webcam

    # ── Robot / camera init ───────────────────────────────────────────────────
    def _init_robot(self):
        print("\nConnecting to NED2 robot at", ROBOT_IP, "...")
        robot = NiryoRobot(ROBOT_IP)
        print("Connected. Calibrating...")
        robot.calibrate_auto()
        print("Calibration complete.")
        self._robot_ctrl = RobotController(robot)
        return robot

    def _move_to_watch(self, robot_ctrl):
        am = AnchorManager()
        watch = am.get_watch_position()
        if watch is None:
            print("[ERROR] No watch position saved in anchors.json.")
            print("        Train watch position first (main menu option 1).")
            sys.exit(1)
        print("Disabling learning mode and moving to watch position...")
        robot_ctrl.set_learning_mode(False)
        time.sleep(0.5)
        robot_ctrl.move_joints(watch)
        print("Robot is at watch position. Camera is now looking at the belt.")
        return watch

    def _get_frame(self):
        if self._robot_ctrl:
            return self._robot_ctrl.get_camera_frame()
        if self._cap:
            ret, frame = self._cap.read()
            if ret:
                return cv2.resize(frame, (VIEW_SIZE, VIEW_SIZE))
        return None

    # ── Mouse callback ────────────────────────────────────────────────────────
    def _on_mouse(self, event, x, y, flags, param):
        self._cursor = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self._click_queue.append((x, y))

    # ── Draw helpers ──────────────────────────────────────────────────────────
    def _draw_crosshair(self, frame, pos, colour=COL_CROSSHAIR, size=15):
        x, y = pos
        cv2.line(frame, (x - size, y), (x + size, y), colour, 1)
        cv2.line(frame, (x, y - size), (x, y + size), colour, 1)
        cv2.circle(frame, pos, 3, colour, -1)

    def _draw_saved_points(self, frame):
        for i, p in enumerate(self._points):
            u, v = p["pixel"]
            # Filled dot
            cv2.circle(frame, (u, v), 7, COL_SAVED, -1)
            cv2.circle(frame, (u, v), 8, (0, 0, 0), 1)
            # Index label
            real = p["real_mm"]
            label = f"P{i+1} ({real[0]},{real[1]}) mm"
            cv2.putText(frame, label, (u + 10, v - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, COL_LABEL, 1)

    def _draw_grid_lines(self, frame):
        """Once 9 points saved, draw grid lines connecting them in 3×3 order."""
        if len(self._points) < 2:
            return
        pts = [p["pixel"] for p in self._points]
        # Draw lines between consecutive points
        for i in range(len(pts) - 1):
            cv2.line(frame, tuple(pts[i]), tuple(pts[i+1]), COL_GRID_LINE, 1)

    def _draw_hud(self, frame, total_saved):
        """Status overlay at bottom of frame."""
        lines = [
            f"Points saved: {total_saved}  |  Cursor: {self._cursor}",
            "LEFT CLICK = record point   'u' = undo   'c' = clear   's'/'q' = save & exit",
        ]
        for i, txt in enumerate(lines):
            y = VIEW_SIZE - 12 - (len(lines) - 1 - i) * 18
            cv2.putText(frame, txt, (8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

    def _draw_detection_box(self, frame):
        cv2.rectangle(frame, (BOX_X1, BOX_Y1), (BOX_X2, BOX_Y2), COL_BOX, 1)
        cv2.putText(frame, "Detection Zone (reference)",
                    (BOX_X1 + 4, BOX_Y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_BOX, 1)

    # ── Real-world coordinate input (terminal) ────────────────────────────────
    def _ask_real_world(self, u, v, index):
        """Ask user to enter the real-world mm coordinates for the clicked point."""
        print(f"\n  ── Point P{index} clicked at pixel ({u}, {v}) ──")
        print("  Enter the real-world position of this tape marker on the belt.")
        print("  Measured from ROBOT BASE CENTER (mm).")
        print("  X = left/right   Y = forward/back   Z = belt surface height")
        print()

        while True:
            try:
                raw = input(f"  P{index} X_mm (left/right from robot base, negative=left): ").strip()
                x_mm = float(raw)
                raw = input(f"  P{index} Y_mm (forward from robot base): ").strip()
                y_mm = float(raw)
                raw = input(f"  P{index} Z_mm (belt surface height, same for all points): ").strip()
                z_mm = float(raw)
                break
            except ValueError:
                print("  [Invalid] Please enter numbers only.")

        print(f"  Saved: pixel=({u},{v})  real=({x_mm},{y_mm},{z_mm}) mm")
        return [x_mm, y_mm, z_mm]

    # ── Save / load ───────────────────────────────────────────────────────────
    def _save(self):
        data = {
            "format_version": 1,
            "description": "Calibration raw pixel-to-real-world point pairs",
            "point_count": len(self._points),
            "points": self._points
        }
        with open(CALIBRATION_RAW_FILE, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\n[SAVED] {len(self._points)} point(s) → {CALIBRATION_RAW_FILE}")

    def _load_existing(self):
        """Load previously saved points so session can be resumed."""
        if os.path.exists(CALIBRATION_RAW_FILE):
            with open(CALIBRATION_RAW_FILE, "r") as f:
                try:
                    data = json.load(f)
                    pts  = data.get("points", [])
                    if pts:
                        print(f"[INFO] Loaded {len(pts)} existing point(s) from {CALIBRATION_RAW_FILE}")
                        return pts
                except (json.JSONDecodeError, ValueError):
                    pass
        return []

    # ── Main loop ─────────────────────────────────────────────────────────────
    def run(self):
        # ── Init robot or fallback webcam ────────────────────────────────────
        if ROBOT_AVAILABLE:
            robot = self._init_robot()
            self._move_to_watch(self._robot_ctrl)
        else:
            print("[OFFLINE] Opening webcam 0 as camera source.")
            self._cap = cv2.VideoCapture(0)

        # ── Load existing data ───────────────────────────────────────────────
        self._points = self._load_existing()

        print("\n" + "="*60)
        print("  CALIBRATION POINT COLLECTOR")
        print("="*60)
        print("  Place 9 tape markers on the belt in a 3×3 grid.")
        print("  Click each marker in the camera window.")
        print("  Then type its real-world X, Y, Z in mm in the terminal.")
        print("  Recommended order: row by row, left→right, far→near.")
        print("="*60 + "\n")

        window_name = "Calibration Collector"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, self._on_mouse)

        running = True
        while running:
            frame = self._get_frame()
            if frame is None:
                frame = np.zeros((VIEW_SIZE, VIEW_SIZE, 3), dtype=np.uint8)
                cv2.putText(frame, "No camera frame", (200, 300),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            display = frame.copy()

            self._draw_detection_box(display)
            self._draw_grid_lines(display)
            self._draw_saved_points(display)
            self._draw_crosshair(display, self._cursor)
            self._draw_hud(display, len(self._points))

            cv2.imshow(window_name, display)
            key = cv2.waitKey(30) & 0xFF

            # ── Process pending clicks ────────────────────────────────────
            if self._click_queue:
                u, v = self._click_queue.pop(0)
                idx   = len(self._points) + 1
                # Pause rendering while user types in terminal
                cv2.destroyWindow(window_name)
                real_mm = self._ask_real_world(u, v, idx)
                self._points.append({"pixel": [u, v], "real_mm": real_mm})
                self._save()   # auto-save after every point
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.setMouseCallback(window_name, self._on_mouse)

            # ── Keyboard controls ─────────────────────────────────────────
            elif key == ord('u'):
                if self._points:
                    removed = self._points.pop()
                    print(f"[UNDO] Removed P{len(self._points)+1}: {removed}")
                    self._save()
                else:
                    print("[UNDO] Nothing to undo.")

            elif key == ord('c'):
                confirm = input("Clear ALL points? (yes/no): ").strip().lower()
                if confirm == "yes":
                    self._points = []
                    self._save()
                    print("[CLEARED] All points removed.")

            elif key in (ord('s'), ord('q')):
                running = False

        cv2.destroyAllWindows()
        self._save()

        # ── Summary ──────────────────────────────────────────────────────────
        print("\n" + "="*60)
        print(f"  Collection complete. {len(self._points)} point(s) saved.")
        print(f"  File: {CALIBRATION_RAW_FILE}")
        print()
        print("  NEXT STEPS:")
        print("  1. Run grid_verifier.py to visually confirm all points")
        print("  2. If all looks good, run compute_homography.py")
        print("="*60)

        if ROBOT_AVAILABLE and self._robot_ctrl:
            self._robot_ctrl.end()


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    collector = CalibrationCollector()
    collector.run()