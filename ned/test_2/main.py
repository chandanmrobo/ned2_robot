import sys
import time
from pyniryo import NiryoRobot
from ned.test_2.robot_controller import RobotController
from ned.test_2.anchor_manager import AnchorManager
from ned.test_2.trainer import Trainer
from ned.test_2.runner import Runner

ROBOT_IP = "10.10.10.10"


def print_loaded_status(anchor_manager):
    print("\n--- Loaded Positions ---")

    watch = anchor_manager.get_watch_position()
    if watch:
        print(f"  Watch position      : {[round(j, 4) for j in watch]}")
    else:
        print("  Watch position      : not trained yet")

    middle = anchor_manager.get_middle_position()
    if middle:
        print(f"  Middle position     : {[round(j, 4) for j in middle]}")
    else:
        print("  Middle position     : not trained yet")

    for color in ("red", "green", "blue"):
        drop = anchor_manager.get_drop_position(color)
        if drop:
            print(f"  Drop position ({color:5s}): {[round(j, 4) for j in drop]}")
        else:
            print(f"  Drop position ({color:5s}): not trained yet")

    count = anchor_manager.pickup_anchor_count()
    if count > 0:
        print(f"  Pickup anchors      : {count} anchor(s) saved")
    else:
        print("  Pickup anchors      : none saved")

    print("------------------------")


def main():
    print("Connecting to NED2 robot...")
    robot = NiryoRobot(ROBOT_IP)
    print("Connected. Calibrating to home position...")
    robot.calibrate_auto()
    print("Calibration complete.")

    anchor_manager = AnchorManager()
    robot_ctrl     = RobotController(robot)
    trainer        = Trainer(robot_ctrl, anchor_manager)
    runner         = Runner(robot_ctrl, anchor_manager)

    print_loaded_status(anchor_manager)

    # ── Move to watch position after calibration ──
    # calibrate_auto() leaves the hardware in learning mode internally.
    # We call set_learning_mode(False) directly on the raw robot object,
    # wait 1 s for the hardware to fully switch, then move.
    watch_pos = anchor_manager.get_watch_position()
    if watch_pos:
        print("Watch position found. Disabling learning mode...")
        robot.set_learning_mode(False)      # raw robot call — bypasses any wrapper state
        time.sleep(1.0)                     # wait for hardware to accept the mode change
        print("Moving to watch position...")
        robot_ctrl.move_joints(watch_pos)
        print("Robot is now at watch position.")
    else:
        print("No watch position trained yet. Use option 1 to train positions.")

    while True:
        print("\n--- MAIN MENU ---")
        print("1> Train watch and drop positions")
        print("2> Run")
        print("3> Clear pickup anchor data")
        print("4> Exit")

        if not anchor_manager.has_required_positions():
            print("  (Option 2 and 3 require watch + drop positions to be trained first)")

        choice = input("\nEnter choice: ").strip()

        if choice == "1":
            trainer.run_training_menu()
            print_loaded_status(anchor_manager)

        elif choice == "2":
            if not anchor_manager.has_required_positions():
                print("Watch and all drop positions must be trained first. Use option 1.")
            else:
                runner.run()

        elif choice == "3":
            if not anchor_manager.has_required_positions():
                print("Train watch and drop positions first before using this option.")
            elif anchor_manager.pickup_anchor_count() == 0:
                print("No pickup anchor data to clear.")
            else:
                confirm = input(
                    f"Clear {anchor_manager.pickup_anchor_count()} pickup anchor(s)? (yes/no): "
                ).strip().lower()
                if confirm == "yes":
                    anchor_manager.clear_pickup_anchors()
                    print("Pickup anchor data cleared. Watch and drop positions are untouched.")
                else:
                    print("Clear cancelled.")

        elif choice == "4":
            print("Shutting down robot and exiting...")
            robot.set_learning_mode(True)
            robot_ctrl.end()
            sys.exit(0)

        else:
            print("Invalid choice. Enter 1, 2, 3, or 4.")


if __name__ == "__main__":
    main()