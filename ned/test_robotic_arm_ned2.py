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
# Check available LED IDs
print([m for m in dir(robot) if 'led' in m.lower() or 'ring' in m.lower()])

joints = robot.get_joints()

home = JointsPosition(*joints)

robot.led_ring_solid([0, 0, 0])
# test begins now
print("New movement test")
robot.move(JointsPosition(-1.6, -0, 0, 0, 0.5, 0))

# new color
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

robot.close_connection()