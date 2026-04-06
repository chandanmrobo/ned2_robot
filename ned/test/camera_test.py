import cv2
from robot import Robot
from fail.config import WINDOW_NAME

robot = Robot()
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

try:
    while True:
        frame = robot.get_frame()
        if frame is not None:
            cv2.imshow(WINDOW_NAME, frame)
        else:
            print("[camera] no frame")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    cv2.destroyAllWindows()
    robot.disconnect()