
Robotic arm that can play chess vs Human

### Software Requirements

  Python Libraries Used:
  
    1)open-cv
    2)numpy
    3)chess
    4)time
    5)pyniryo
  
  Chess Engine - Stockfish Chess Engine (Open Source)

### Hardware Requirement

1) 6 Axis Robotic Arm - Niryo Ned 2(with gripper)
2) Chess Bord & Pieces
3) Camera (placed approx 90 degrees above chessboard)

### How it works

1) Camera captures the image and checks if there is chessboard & pieces are in correct place.
2) Based on which color is facing the robot(black or white) and then game begins.
3) When a move is made by user, the changed position is sent to Stockfish in UCI(Universal Chess Interface) format(eg. e2e4) and it gets validated by the chess engine and sends the most appropraite move for robot to play.
4) Robot picks the piece and places it in the postion( eg. : Stockfish move is d7d5), then robot goes to d7 , grabs the piece using the gripper and goes to to d5 and release the piece.
5) Step 1 & 3 goes in a loop till the game is completed.

### Key features

1) The robot has different led light configuration indicating when user plays and robot plays (Note: This led ring is mounted to the robot).
2) It also warns the user during a 'check' by flashing orange led and a red light when it wins.
3) Doesn't proceed with next move if the user has played an illegal move.
4) Using a very powerful Stockfih chess engine, which makes the robot unbeatable.
5) Can play all the special moves like castling, pawn promotion and en passant.
6) All the processes are completely automated, only thing the human has to do is play the game .
7) Color thresholding and contour detection are used for image processing of chessboard and pieces.


### Led Ring Light Notations:

    Green solid - Valid move

    Blue flashing -  Robot is playing move

    Purple solid - Image processing takes place

    Orange flashing - It's a check

    Red swipe - Game over, robot wins

    Green flashing - Game over, robot loses

    Green & Red alternate - Draw

    Red, Green & Blue alternate - Robot going to disconnect

### How to run it in your system:

Step 1:

    git clone https://github.com/pranavrnair22/Automated-Chess-Playing-Robot-Using-Stockfish-Chess-Engine-And-Image-Processing

Step 2:

    Download stockfish from the official website

Step 3: 

    Go towards the end of the code in main.py and update the stockfish path with your path 

Step 4:

    Adjust the camera index in the code -->cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  and also adjust the lighting for accurate image processing

Step 5:

    In the robot_cord() function udpate the four corners with your chessboard coordinates

Step 5:

    Now run the code and play chess with the robot!!
