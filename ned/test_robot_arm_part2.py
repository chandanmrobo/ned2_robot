#!/usr/bin/env python3
from pyniryo import NiryoRobot, JointsPosition

import time
import math

robot = NiryoRobot('10.10.10.10')
robot.calibrate_auto()
robot.set_learning_mode(False)
robot.clear_collision_detected()
robot.move_to_home_pose()
time.sleep(2)
print([m for m in dir(robot) if 'led' in m.lower() or 'ring' in m.lower()])

joints = robot.get_joints()

home = JointsPosition(*joints)

robot.led_ring_solid([0, 0, 0])
print("New movement test")
robot.move(JointsPosition(-1.6, -0.8, -0.6, 0, 0.5, 0))

robot.led_ring_solid([255, 0, 0])

robot.move(JointsPosition(
    math.radians(-45),
    math.radians(0),
    math.radians(30),
    math.radians(0),
    math.radians(0),
    math.radians(0)
))
robot.led_ring_solid([0, 0, 255])

print("going back to sleep")
time.sleep(2)
robot.move(home)
robot.led_ring_snake([255, 0, 255])
time.sleep(1)
robot.led_ring_flashing([0, 255, 0])

print("the start of letters")


def go_to_position(robot, position):
    try:
        robot.move(position)
        time.sleep(0.3)
    except Exception as e:
        print(f"Move failed: {e}")


def draw_letter_A(robot):
    try:
        bottom_left   = JointsPosition(math.radians(-18), math.radians(-15), math.radians(25), 0, math.radians(55), 0)
        apex          = JointsPosition(math.radians(0),   math.radians(-45), math.radians(5),  0, math.radians(65), 0)
        bottom_right  = JointsPosition(math.radians(18),  math.radians(-15), math.radians(25), 0, math.radians(55), 0)
        crossbar_left  = JointsPosition(math.radians(-10), math.radians(-30), math.radians(15), 0, math.radians(60), 0)
        crossbar_right = JointsPosition(math.radians(10),  math.radians(-30), math.radians(15), 0, math.radians(60), 0)

        go_to_position(robot, bottom_left)
        go_to_position(robot, apex)
        go_to_position(robot, bottom_right)
        go_to_position(robot, crossbar_left)
        go_to_position(robot, crossbar_right)

    except Exception as e:
        print(f"Letter A failed: {e}")


def run_letters(robot):
    try:
        robot.led_ring_solid([255, 255, 0])
        draw_letter_A(robot)
        robot.move(home)
        robot.led_ring_solid([0, 255, 0])
    except Exception as e:
        print(f"run_letters failed: {e}")


run_letters(robot)

robot.close_connection()