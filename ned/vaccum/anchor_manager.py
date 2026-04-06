import json
import os
import math

ANCHORS_FILE        = "anchors.json"
PICKUP_ANCHORS_FILE = "pickup_anchors.json"


PICKUP_MATCH_THRESHOLD = 1      # ← change this single value to tune the tolerance


class AnchorManager:
    def __init__(self):
        self._anchors        = self._load(ANCHORS_FILE)
        self._pickup_anchors = self._load(PICKUP_ANCHORS_FILE)

    def _load(self, filepath):
        if os.path.exists(filepath):
            with open(filepath, "r") as f:
                try:
                    data = json.load(f)
                    return data if isinstance(data, dict) else {}
                except (json.JSONDecodeError, ValueError):
                    return {}
        return {}

    def _save_anchors(self):
        with open(ANCHORS_FILE, "w") as f:
            json.dump(self._anchors, f, indent=2)

    def _save_pickup_anchors(self):
        with open(PICKUP_ANCHORS_FILE, "w") as f:
            json.dump(self._pickup_anchors, f, indent=2)

    # ── Watch / middle / drop positions ─────────────────────────────────────
    def get_watch_position(self):
        return self._anchors.get("watch_position")

    def set_watch_position(self, joints):
        self._anchors["watch_position"] = list(joints)
        self._save_anchors()

    def get_middle_position(self):
        return self._anchors.get("middle_position")

    def set_middle_position(self, joints):
        self._anchors["middle_position"] = list(joints)
        self._save_anchors()

    def get_drop_position(self, color):
        return self._anchors.get(f"drop_{color}")

    def set_drop_position(self, color, joints):
        self._anchors[f"drop_{color}"] = list(joints)
        self._save_anchors()

    def has_required_positions(self):
        required_keys = ["watch_position", "middle_position",
                         "drop_red", "drop_green", "drop_blue"]
        return all(self._anchors.get(k) is not None for k in required_keys)

    # ── Pickup anchors ───────────────────────────────────────────────────────
    def pickup_anchor_count(self):
        return len(self._pickup_anchors)

    def get_pickup_anchor(self, cx, cy, threshold=None):
        """
        Find the closest saved anchor whose Euclidean distance to (cx, cy) is
        within `threshold` pixels.

        Parameters
        ----------
        cx, cy    : int  — camera centroid of the detected object
        threshold : int | None
                    Override the module-level PICKUP_MATCH_THRESHOLD for this
                    call.  Pass None (default) to use the module constant.

        Returns
        -------
        dict  {"joints": [...]}   — the best matching anchor, or
        None                      — if no anchor is within threshold distance.

        The method also prints a short diagnostic so you can see how close the
        match was while tuning.
        """
        if threshold is None:
            threshold = PICKUP_MATCH_THRESHOLD

        best_key      = None
        best_distance = float("inf")

        for key in self._pickup_anchors:
            try:
                ax, ay = key.split("_")
                ax, ay = int(ax), int(ay)
            except ValueError:
                continue  # skip malformed keys

            dist = math.hypot(cx - ax, cy - ay)
            if dist < best_distance:
                best_distance = dist
                best_key      = key

        if best_key is None:
            # No anchors saved at all
            print(f"[AnchorManager] No anchors saved — cx={cx}, cy={cy}")
            return None

        if best_distance <= threshold:
            print(
                f"[AnchorManager] Anchor hit  key={best_key}  "
                f"dist={best_distance:.2f} px  threshold={threshold} px"
            )
            return self._pickup_anchors[best_key]

        # Closest anchor is outside the threshold → trigger re-training
        print(
            f"[AnchorManager] No match  cx={cx}, cy={cy}  "
            f"closest={best_key}  dist={best_distance:.2f} px  "
            f"threshold={threshold} px  → re-training required"
        )
        return None

    def get_all_pickup_anchors(self):
        """Return the raw dict so the camera overlay can draw anchor dots."""
        return self._pickup_anchors     # {} when nothing saved

    def set_pickup_anchor(self, cx, cy, joints):
        """
        Save a vacuum pickup position for the given camera coordinate.
        Format: { "cx_cy": { "joints": [...] }, ... }
        """
        key = f"{cx}_{cy}"
        self._pickup_anchors[key] = {
            "joints": list(joints),
        }
        self._save_pickup_anchors()
        print(f"[AnchorManager] Pickup anchor saved  key={key}  total={len(self._pickup_anchors)}")

    def clear_pickup_anchors(self):
        self._pickup_anchors = {}
        self._save_pickup_anchors()