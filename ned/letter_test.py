#!/usr/bin/env python3
from pyniryo import NiryoRobot, JointsPosition, PoseObject
import time

robot = NiryoRobot('10.10.10.10')
robot.calibrate_auto()
robot.set_learning_mode(False)
robot.clear_collision_detected()
robot.move_to_home_pose()
time.sleep(2)

# Writing surface settings - adjust these to match your setup
Z_DOWN = 0.01   # pen touching surface
Z_UP   = 0.05   # pen lifted up
ROLL, PITCH, YAW = 0.0, 1.57, 0.0  # pointing straight down

def pen_down(x, y):
    robot.move_pose(x, y, Z_DOWN, ROLL, PITCH, YAW)

def pen_up(x, y):
    robot.move_pose(x, y, Z_UP, ROLL, PITCH, YAW)

def move_to(x, y):
    """Move without drawing"""
    robot.move_pose(x, y, Z_UP, ROLL, PITCH, YAW)

# ─── Letter definitions ───────────────────────────────

def draw_a(x_start, y_start):
    """A = two diagonal lines meeting at top + crossbar"""
    mid_x = x_start + 0.02
    top_x = x_start + 0.04

    move_to(x_start, y_start)       # go to start

    # Left diagonal line (bottom-left to top-center)
    pen_down(x_start, y_start)
    pen_down(mid_x, y_start + 0.06)

    # Right diagonal line (top-center to bottom-right)
    pen_down(top_x, y_start)

    # Lift pen, go to crossbar start
    pen_up(x_start + 0.01, y_start + 0.03)

    # Crossbar
    pen_down(x_start + 0.01, y_start + 0.03)
    pen_down(top_x - 0.01, y_start + 0.03)

    pen_up(top_x, y_start)  # lift pen


def draw_b(x_start, y_start):
    """B = vertical line + two bumps on right"""
    move_to(x_start, y_start)

    # Vertical line bottom to top
    pen_down(x_start, y_start)
    pen_down(x_start, y_start + 0.06)

    # Top bump
    pen_down(x_start + 0.03, y_start + 0.055)
    pen_down(x_start + 0.04, y_start + 0.045)
    pen_down(x_start + 0.03, y_start + 0.03)
    pen_down(x_start, y_start + 0.03)

    # Bottom bump
    pen_down(x_start + 0.03, y_start + 0.025)
    pen_down(x_start + 0.04, y_start + 0.015)
    pen_down(x_start + 0.03, y_start + 0.005)
    pen_down(x_start, y_start)

    pen_up(x_start, y_start)


def draw_c(x_start, y_start):
    """C = curved open arc"""
    move_to(x_start + 0.04, y_start + 0.05)

    # Top of C going left
    pen_down(x_start + 0.04, y_start + 0.05)
    pen_down(x_start + 0.02, y_start + 0.06)
    pen_down(x_start, y_start + 0.045)

    # Left curve going down
    pen_down(x_start, y_start + 0.03)
    pen_down(x_start, y_start + 0.015)

    # Bottom of C going right
    pen_down(x_start + 0.02, y_start + 0.0)
    pen_down(x_start + 0.04, y_start + 0.01)

    pen_up(x_start + 0.04, y_start + 0.01)


# ─── Main program ─────────────────────────────────────

letter = input("Enter a letter (a, b, or c): ").lower().strip()

# Writing starts at this position on your surface
START_X = 0.25
START_Y = 0.0

if letter == 'a':
    robot.led_ring_solid([0, 0, 255])   # blue
    draw_a(START_X, START_Y)
elif letter == 'b':
    robot.led_ring_solid([0, 255, 0])   # green
    draw_b(START_X, START_Y)
elif letter == 'c':
    robot.led_ring_solid([255, 0, 0])   # red
    draw_c(START_X, START_Y)
else:
    print("Only a, b, c supported right now!")

robot.move_to_home_pose()
robot.led_ring_turn_off()
robot.close_connection()