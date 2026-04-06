#!/usr/bin/env python3
from pyniryo import NiryoRobot, ConveyorID, ConveyorDirection, JointsPosition
import cv2
import numpy as np


COLOR_RANGES = {
    "red":    ([0,   120,  70],  [10,  255, 255]),
    "blue":   ([100, 150,  50],  [140, 255, 255]),
    "green":  ([40,  70,   50],  [80,  255, 255]),
    "yellow": ([20,  100, 100],  [35,  255, 255]),
}


def connect_robot(ip):
    try:
        robot = NiryoRobot(ip)
        robot.calibrate_auto()
        robot.set_learning_mode(False)
        return robot
    except Exception as e:
        print(f"Connection failed: {e}")
        return None


def move_right(robot):
    try:
        robot.move(JointsPosition(-1.6, 0, 0, 0, 0, 0))
        print("Robot moved right")
    except Exception as e:
        print(f"Move right failed: {e}")


def open_camera(robot):
    try:
        img_compressed = robot.get_img_compressed()
        frame = cv2.imdecode(np.frombuffer(img_compressed, dtype=np.uint8), cv2.IMREAD_COLOR)
        return frame
    except Exception as e:
        print(f"Camera read failed: {e}")
        return None


def detect_color_boxes(frame):
    try:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        detected = []

        for color_name, (lower, upper) in COLOR_RANGES.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            mask = cv2.erode(mask, None, iterations=2)
            mask = cv2.dilate(mask, None, iterations=2)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 800:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                cx, cy = x + w // 2, y + h // 2
                detected.append((color_name, cx, cy, x, y, w, h))

                box_colors = {
                    "red":    (0, 0, 255),
                    "blue":   (255, 0, 0),
                    "green":  (0, 255, 0),
                    "yellow": (0, 255, 255),
                }
                draw_color = box_colors.get(color_name, (255, 255, 255))
                cv2.rectangle(frame, (x, y), (x + w, y + h), draw_color, 2)
                cv2.circle(frame, (cx, cy), 5, draw_color, -1)
                cv2.putText(frame, f"{color_name} ({cx},{cy})", (x, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, draw_color, 2)

        return frame, detected
    except Exception as e:
        print(f"Detection failed: {e}")
        return frame, []


def start_conveyor(robot, conveyor_id, speed, direction):
    try:
        robot.run_conveyor(conveyor_id, speed=speed, direction=direction)
        print(f"Conveyor running at speed {speed}")
    except Exception as e:
        print(f"Conveyor start failed: {e}")


def stop_conveyor(robot, conveyor_id):
    try:
        robot.stop_conveyor(conveyor_id)
        print("Conveyor stopped")
    except Exception as e:
        print(f"Conveyor stop failed: {e}")


def run(robot):
    try:
        move_right(robot)

        conveyor_id = robot.set_conveyor()
        print(f"Conveyor attached: {conveyor_id}")
        start_conveyor(robot, conveyor_id, speed=50, direction=ConveyorDirection.FORWARD)

        print("Camera feed open — press Q to quit")
        while True:
            frame = open_camera(robot)
            if frame is not None:
                frame, detected = detect_color_boxes(frame)

                for color_name, cx, cy, x, y, w, h in detected:
                    print(f"Detected: {color_name} at center ({cx}, {cy})")

                cv2.imshow("Niryo Camera - Color Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cv2.destroyAllWindows()
        stop_conveyor(robot, conveyor_id)
        robot.unset_conveyor(conveyor_id)

    except Exception as e:
        print(f"Run failed: {e}")


robot = connect_robot('10.10.10.10')

if robot:
    run(robot)
    robot.close_connection()