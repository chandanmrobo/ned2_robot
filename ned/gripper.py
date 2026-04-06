#!/usr/bin/env python3
from pyniryo import NiryoRobot, JointsPosition, ConveyorDirection
import cv2
import numpy as np


WATCH_JOINTS = JointsPosition(-1.571, -0.095, -0.482, -0.159, -0.989, 0.170)


def connect_robot(ip):
    try:
        robot = NiryoRobot(ip)
        robot.calibrate_auto()
        robot.clear_collision_detected()
        robot.set_learning_mode(False)
        robot.update_tool()
        robot.clear_collision_detected()
        print("Connected")
        return robot
    except Exception as e:
        print(f"Connection failed: {e}")
        return None


def start_conveyor(robot):
    try:
        conveyor_id = robot.set_conveyor()
        robot.run_conveyor(conveyor_id, speed=30, direction=ConveyorDirection.FORWARD)
        print(f"Conveyor started")
        return conveyor_id
    except Exception as e:
        print(f"Conveyor start failed: {e}")
        return None


def stop_conveyor(robot, conveyor_id):
    try:
        robot.stop_conveyor(conveyor_id)
        print("Conveyor stopped")
    except Exception as e:
        print(f"Conveyor stop failed: {e}")


def get_frame(robot):
    try:
        img_compressed = robot.get_img_compressed()
        frame = cv2.imdecode(np.frombuffer(img_compressed, dtype=np.uint8), cv2.IMREAD_COLOR)
        return frame
    except Exception as e:
        return None


def wait_for_color_then_stop(robot, conveyor_id):
    print("Belt running — waiting to detect a color box before teaching pick height...")
    color_ranges = {
        "red":   ([0,   120,  70],  [10,  255, 255]),
        "blue":  ([100, 150,  50],  [140, 255, 255]),
        "green": ([40,  70,   50],  [80,  255, 255]),
    }
    while True:
        frame = get_frame(robot)
        if frame is None:
            continue
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        for color_name, (lower, upper) in color_ranges.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            mask = cv2.erode(mask, None, iterations=2)
            mask = cv2.dilate(mask, None, iterations=2)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                if cv2.contourArea(cnt) < 800:
                    continue
                print(f"Detected {color_name} box — stopping belt!")
                stop_conveyor(robot, conveyor_id)
                cv2.imshow("Detected", frame)
                cv2.waitKey(1000)
                cv2.destroyAllWindows()
                return color_name
        cv2.imshow("Waiting for box...", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


def teach_positions(robot):
    robot.move(WATCH_JOINTS)
    print("Arm moved to belt watch position\n")

    conveyor_id = start_conveyor(robot)
    color_seen = wait_for_color_then_stop(robot, conveyor_id)
    print(f"\nBox detected: {color_seen} — belt stopped. Now teach pick height.")

    print(">>> STEP 1: Teach PICK position")
    print("    Learning mode ON — push the arm DOWN so the gripper is around the box on the belt")
    robot.set_learning_mode(True)
    input("    Press ENTER when gripper is at the right height to grab the box...")
    pick_joints = list(robot.get_joints())
    robot.set_learning_mode(False)
    print(f"    Pick saved: {[round(v,4) for v in pick_joints]}\n")

    print(">>> STEP 2: Teach LIFT position")
    print("    Learning mode ON — push the arm straight UP to a safe carry height")
    robot.set_learning_mode(True)
    input("    Press ENTER when arm is at safe lift height...")
    lift_joints = list(robot.get_joints())
    robot.set_learning_mode(False)
    print(f"    Lift saved: {[round(v,4) for v in lift_joints]}\n")

    pj = [round(v, 4) for v in pick_joints]
    lj = [round(v, 4) for v in lift_joints]

    print("\n====== COPY THIS INTO pick_and_place.py ======\n")
    print(f"PICK_JOINTS = JointsPosition({pj[0]}, {pj[1]}, {pj[2]}, {pj[3]}, {pj[4]}, {pj[5]})")
    print(f"LIFT_JOINTS = JointsPosition({lj[0]}, {lj[1]}, {lj[2]}, {lj[3]}, {lj[4]}, {lj[5]})")
    print("\n===============================================")


robot = connect_robot('10.10.10.10')

if robot:
    teach_positions(robot)
    robot.close_connection()