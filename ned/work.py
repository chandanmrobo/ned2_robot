#!/usr/bin/env python3
import rospy
import math
from niryo_robot_python_ros_wrapper.ros_wrapper import NiryoRosWrapper
from niryo_robot_utils.dataclasses.JointsPosition import JointsPosition

if __name__ == '__main__':
    rospy.init_node('my_niryo_program')
    robot = NiryoRosWrapper()  # ← no IP needed, connects via ROS

    robot.request_new_calibration()
    robot.calibrate_auto()
    robot.move_to_sleep_pose()

    # Check LED methods
    print([m for m in dir(robot.led_ring) if not m.startswith('_')])

    # Turn off LED
    robot.led_ring.turn_off()

    print("New movement test")
    robot.move(JointsPosition(-1.6, -0.8, -0.6, 0, 0.5, 0))

    # Red LED
    robot.led_ring.solid([255, 0, 0])

    # Move with degrees
    robot.move(JointsPosition(
        math.radians(-45),
        math.radians(0),
        math.radians(30),
        math.radians(0),
        math.radians(0),
        math.radians(0)
    ))

    # Blue LED
    robot.led_ring.solid([0, 0, 255])

    rospy.sleep(2)

    # Go back to sleep pose
    robot.move_to_sleep_pose()

    # Snake then flashing effect
    robot.led_ring.snake([255, 0, 255])
    rospy.sleep(2)
    robot.led_ring.flashing([0, 255, 0])
    rospy.sleep(2)

    robot.led_ring.turn_off()