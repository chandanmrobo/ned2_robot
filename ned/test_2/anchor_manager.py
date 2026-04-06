import json
import os

ANCHORS_FILE        = "anchors.json"
PICKUP_ANCHORS_FILE = "pickup_anchors.json"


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
        required_keys = ["watch_position", "middle_position", "drop_red", "drop_green", "drop_blue"]
        return all(self._anchors.get(k) is not None for k in required_keys)

    def pickup_anchor_count(self):
        return len(self._pickup_anchors)

    def get_pickup_anchor(self, cx, cy):
        key = f"{cx}_{cy}"
        return self._pickup_anchors.get(key)

    def get_all_pickup_anchors(self):
      
        return self._pickup_anchors          # empty dict {} when nothing saved

    def set_pickup_anchor(self, cx, cy, approach_joints, grip_joints):
        key = f"{cx}_{cy}"
        self._pickup_anchors[key] = {
            "approach": list(approach_joints),
            "grip":     list(grip_joints),
        }
        self._save_pickup_anchors()
        print(f"Pickup anchor saved  key={key}  total={len(self._pickup_anchors)}")

    def clear_pickup_anchors(self):
        self._pickup_anchors = {}
        self._save_pickup_anchors()