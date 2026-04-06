import cv2
import numpy as np

COLOR_RANGES = {
    "red":   [([0,   120,  80], [10,  255, 255]),
              ([168, 120,  80], [180, 255, 255])],
    "blue":  [([100, 150,  80], [130, 255, 255])],
    "green": [([40,   80,  60], [80,  255, 255])],
}

COLOR_BGR = {
    "red":   (0, 0, 255),
    "green": (0, 255, 0),
    "blue":  (255, 0, 0),
}

# Colour used to draw saved pickup anchor markers in the view
ANCHOR_COLOUR = (0, 165, 255)   # orange  — clearly distinct from red/green/blue

MIN_CONTOUR_AREA = 1800
MIN_CIRCULARITY  = 0.45

VIEW_SIZE = 640

_BOX_W = 560
_BOX_H = 220
BOX_X1 = (VIEW_SIZE - _BOX_W) // 2
BOX_Y1 = (VIEW_SIZE - _BOX_H) // 2
BOX_X2 = BOX_X1 + _BOX_W
BOX_Y2 = BOX_Y1 + _BOX_H


class CameraController:
    def __init__(self, robot_ctrl):
        self._robot = robot_ctrl

    def get_frame(self):
        raw = self._robot.get_camera_frame()
        if raw is None:
            return None
        return cv2.resize(raw, (VIEW_SIZE, VIEW_SIZE), interpolation=cv2.INTER_LINEAR)

    def _is_circular_enough(self, contour):
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return False
        circularity = (4 * np.pi * area) / (perimeter * perimeter)
        return circularity >= MIN_CIRCULARITY

    def detect_color(self, frame):
        if frame is None:
            return None, None, None

        roi = frame[BOX_Y1:BOX_Y2, BOX_X1:BOX_X2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        best_color = None
        best_cx    = None
        best_cy    = None
        best_area  = 0

        kernel = np.ones((5, 5), np.uint8)

        for color_name, ranges in COLOR_RANGES.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lower, upper in ranges:
                lower_arr = np.array(lower, dtype=np.uint8)
                upper_arr = np.array(upper, dtype=np.uint8)
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower_arr, upper_arr))

            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < MIN_CONTOUR_AREA:
                    continue
                if not self._is_circular_enough(contour):
                    continue
                if area > best_area:
                    M = cv2.moments(contour)
                    if M["m00"] != 0:
                        cx_roi     = int(M["m10"] / M["m00"])
                        cy_roi     = int(M["m01"] / M["m00"])
                        best_color = color_name
                        best_cx    = BOX_X1 + cx_roi
                        best_cy    = BOX_Y1 + cy_roi
                        best_area  = area

        return best_color, best_cx, best_cy

    def draw_overlay(self, frame, color=None, cx=None, cy=None,
                     label="", anchor_points=None):
        """
        Draw the detection-zone box, optional live detection dot, and —
        when anchor_points is supplied — all saved pickup anchor markers.

        anchor_points : dict  — the raw pickup_anchors dict whose keys are
                                "cx_cy" strings, e.g. {"320_241": {...}, ...}
                        OR list of (cx, cy) tuples.
                        Pass None (default) to skip anchor drawing.
        """
        if frame is None:
            return None

        display = frame.copy()

        # ── Detection zone box ──────────────────────────────────────────────
        cv2.rectangle(display, (BOX_X1, BOX_Y1), (BOX_X2, BOX_Y2),
                      (255, 255, 0), 2)
        cv2.putText(display, "Detection Zone",
                    (BOX_X1 + 5, BOX_Y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        # ── Mode label (top-left) ───────────────────────────────────────────
        if label:
            cv2.putText(display, label, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # ── Saved pickup anchor markers ─────────────────────────────────────
        if anchor_points:
            # Accept either a dict {"cx_cy": {...}} or a list of (cx, cy)
            if isinstance(anchor_points, dict):
                coords = []
                for key in anchor_points:
                    try:
                        ax, ay = key.split("_")
                        coords.append((int(ax), int(ay)))
                    except ValueError:
                        continue          # skip malformed keys silently
            else:
                coords = list(anchor_points)

            for ax, ay in coords:
                # Small filled dot — no labels or crosshairs
                cv2.circle(display, (ax, ay), 5, (0, 0, 0), -1)       # black shadow
                cv2.circle(display, (ax, ay), 4, ANCHOR_COLOUR, -1)   # orange dot

            # ── Small legend in the bottom-left corner ──────────────────────
            legend_y = VIEW_SIZE - 12
            cv2.circle(display, (18, legend_y - 3), 6, ANCHOR_COLOUR, 2)
            cv2.line(display,   (12, legend_y - 3), (24, legend_y - 3),
                     ANCHOR_COLOUR, 1)
            cv2.line(display,   (18, legend_y - 9), (18, legend_y + 3),
                     ANCHOR_COLOUR, 1)
            cv2.putText(display,
                        f"Trained anchors: {len(coords)}",
                        (30, legend_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, ANCHOR_COLOUR, 1)

        # ── Live detected object dot ────────────────────────────────────────
        if color and cx is not None and cy is not None:
            dot_color = COLOR_BGR.get(color, (255, 255, 255))
            cv2.circle(display, (cx, cy), 12, dot_color, -1)
            cv2.circle(display, (cx, cy), 14, (255, 255, 255), 2)

        return display