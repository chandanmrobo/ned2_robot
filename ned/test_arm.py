from pyniryo import NiryoRobot

# Connect to the robot (replace with your robot's IP)
robot = NiryoRobot("10.10.10.10")
robot.calibrate_auto()

# --- Get Joint Positions (in radians) ---
joints = robot.get_joints()
print("Joint Positions (radians):", joints)

# --- Get Cartesian Pose (x, y, z, roll, pitch, yaw) ---
pose = robot.get_pose()
print("Cartesian Pose:")
print(f"  X     : {pose.x:.4f} m")
print(f"  Y     : {pose.y:.4f} m")
print(f"  Z     : {pose.z:.4f} m")
print(f"  Roll  : {pose.roll:.4f} rad")
print(f"  Pitch : {pose.pitch:.4f} rad")
print(f"  Yaw   : {pose.yaw:.4f} rad")

robot.end()