#!/usr/bin/env python3
from pyniryo import NiryoRobot


def teach(robot):
    positions = {}
    labels = [
        ("above_pick", "Move arm ABOVE the belt where box will be — safe approach height"),
        ("pick",       "Move arm DOWN to where gripper actually grabs the box on belt"),
        ("place_red",  "Move arm to where RED boxes should be dropped"),
        ("place_blue", "Move arm to where BLUE boxes should be dropped"),
        ("place_green","Move arm to where GREEN boxes should be dropped"),
    ]

    robot.set_learning_mode(True)
    print("Learning mode ON — you can now move the arm freely by hand\n")

    for key, instruction in labels:
        print(f"\n>>> {instruction}")
        input("    When arm is in position press ENTER to record...")
        pose = robot.get_pose()
        joints = robot.get_joints()
        positions[key] = {
            "pose":   [round(v, 4) for v in [pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw]],
            "joints": [round(v, 4) for v in joints]
        }
        print(f"    Saved {key}: pose={positions[key]['pose']}")

    robot.set_learning_mode(False)
    print("\n\n====== COPY THIS INTO camera_conveyor.py ======\n")

    p = positions
    print(f"ABOVE_PICK_POSE = PoseObject(")
    print(f"    x={p['above_pick']['pose'][0]}, y={p['above_pick']['pose'][1]}, z={p['above_pick']['pose'][2]},")
    print(f"    roll={p['above_pick']['pose'][3]}, pitch={p['above_pick']['pose'][4]}, yaw={p['above_pick']['pose'][5]}")
    print(f")\n")

    print(f"PICK_POSE = PoseObject(")
    print(f"    x={p['pick']['pose'][0]}, y={p['pick']['pose'][1]}, z={p['pick']['pose'][2]},")
    print(f"    roll={p['pick']['pose'][3]}, pitch={p['pick']['pose'][4]}, yaw={p['pick']['pose'][5]}")
    print(f")\n")

    print(f"PLACE_POSITIONS = {{")
    for color in ["red", "blue", "green"]:
        j = p[f"place_{color}"]['joints']
        print(f'    "{color}": JointsPosition({j[0]}, {j[1]}, {j[2]}, {j[3]}, {j[4]}, {j[5]}),')
    print(f"}}")

    print("\n===============================================")


robot = NiryoRobot('10.10.10.10')
robot.calibrate_auto()
robot.update_tool()
teach(robot)
robot.close_connection()