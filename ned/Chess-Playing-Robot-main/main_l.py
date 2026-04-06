import cv2
import numpy as np
import chess
import chess.engine
import time
from pyniryo import *

def detect_chessboard(image):
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    edges = cv2.Canny(blurred,  10, 150, apertureSize=3)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours by area and select the largest one
    large_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 500]
    if not large_contours:
        return None
    
    # Get the bounding box of the largest contour
    x, y, w, h = cv2.boundingRect(np.vstack(large_contours))
    
    # Adjust the bounding box to ensure it covers the entire chessboard
    cropped_img = image[y:y+h, x:x+w]
    cropped_img = cv2.resize(cropped_img, (1000, 1000))
    
    # Mark the corners of the detected chessboard
    corners = [(0, 0), (0, cropped_img.shape[1]-1), (cropped_img.shape[0]-1, 0), (cropped_img.shape[0]-1, cropped_img.shape[1]-1)]
    for corner in corners:
        cv2.circle(cropped_img, corner, 5, (0, 255, 0), -1)  # Green circles

    return cropped_img

def piece_in_square(square_mask):
    contours, _ = cv2.findContours(square_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered_contours = []
    for contour in contours:
        if cv2.contourArea(contour) > 500 :  # Filter small contours
            # Additional checks for contour characteristics
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / h
            area = cv2.contourArea(contour)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area

            if 0.5 < aspect_ratio < 2.0 and solidity > 0.5:
                filtered_contours.append(contour)
    return len(filtered_contours) > 0, filtered_contours

def analyze_chessboard(cropped_img):
    hsv = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2HSV)

    # Define HSV range for white pieces
    white_lower = np.array([0, 0, 158])
    white_upper = np.array([30, 220, 250])

    # Define HSV range for black pieces
    black_lower = np.array([0, 0, 0])
    black_upper = np.array([180, 255, 120])

    # Define HSV range for light green squares
    light_green_lower = np.array([35, 40, 50])
    light_green_upper = np.array([85, 255, 255])

    # Define HSV range for light red squares
    light_red_lower1 = np.array([0, 40, 50])
    light_red_upper1 = np.array([10, 255, 255])
    light_red_lower2 = np.array([170, 40, 50])
    light_red_upper2 = np.array([180, 255, 255])

    # Threshold the image to get only white and black pieces
    mask_white = cv2.inRange(hsv, white_lower, white_upper)
    mask_black = cv2.inRange(hsv, black_lower, black_upper)

    # Create masks for light green and light red squares
    mask_light_green = cv2.inRange(hsv, light_green_lower, light_green_upper)
    mask_light_red1 = cv2.inRange(hsv, light_red_lower1, light_red_upper1)
    mask_light_red2 = cv2.inRange(hsv, light_red_lower2, light_red_upper2)
    mask_light_red = cv2.bitwise_or(mask_light_red1, mask_light_red2)

    # Combine light green and light red masks
    mask_board = cv2.bitwise_or(mask_light_green, mask_light_red)

    # Invert the board mask to get areas that are not light green or light red
    mask_board_inv = cv2.bitwise_not(mask_board)

    # Apply the inverted board mask to white and black piece masks
    mask_white = cv2.bitwise_and(mask_white, mask_board_inv)
    mask_black = cv2.bitwise_and(mask_black, mask_board_inv)

    # Apply morphological operations to reduce noise
    kernel = np.ones((3, 3), np.uint8)
    mask_white = cv2.morphologyEx(mask_white, cv2.MORPH_CLOSE, kernel)
    mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_CLOSE, kernel)

    block_size = (cropped_img.shape[0] // 8, cropped_img.shape[1] // 8)
    genmatrix = np.zeros((8, 8), dtype=np.uint8)

    for i in range(8):
        for j in range(8):
            square_white = mask_white[i*block_size[0]:(i+1)*block_size[0], j*block_size[1]:(j+1)*block_size[1]]
            square_black = mask_black[i*block_size[0]:(i+1)*block_size[0], j*block_size[1]:(j+1)*block_size[1]]

            # Determine if the square contains a white or black piece
            has_white_piece, white_contours = piece_in_square(square_white)
            has_black_piece, black_contours = piece_in_square(square_black)

            if has_white_piece:
                genmatrix[i, j] = 2
                for cnt in white_contours:
                    cv2.drawContours(cropped_img[i*block_size[0]:(i+1)*block_size[0], j*block_size[1]:(j+1)*block_size[1]], [cnt], -1, (0, 255, 0), 1)
            elif has_black_piece:
                genmatrix[i, j] = 1
                for cnt in black_contours:
                    cv2.drawContours(cropped_img[i*block_size[0]:(i+1)*block_size[0], j*block_size[1]:(j+1)*block_size[1]], [cnt], -1, (0, 255, 0), 1)
            else:
                genmatrix[i, j] = 0

    genmatrix = np.rot90(genmatrix, 1)

    #print("Generated Matrix:")
    #print(genmatrix)

    # Define the window name and make it resizable
    window_name = 'Cropped Chessboard with Divided Boxes'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 600, 600)  # Set desired window size here

    # Show the image in the resized window
    cv2.imshow(window_name, cropped_img)
    cv2.waitKey(4000)
    cv2.destroyAllWindows()
    
    return cropped_img, genmatrix


def capture_image_from_webcam():
    cap = cv2.VideoCapture(0)  # Adjust camera index as needed (CAP_DSHOW removed - Windows only)
    initial_width = 500
    initial_height = 500

    # Set the capture properties to initial resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, initial_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, initial_height)

    if not cap.isOpened():
        print("Error: Unable to capture from webcam.")
        return None
    
    # Show camera feed in a resizable window
    cv2.namedWindow('Webcam Feed', cv2.WINDOW_NORMAL)
    
    # Give some time for the camera to warm up
    time.sleep(2)

    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture image from webcam.")
        cap.release()
        cv2.destroyWindow('Webcam Feed')
        return None

    # Display the captured frame briefly
    cv2.imshow('Webcam Feed', frame)
    cv2.waitKey(1000)  # Display the frame for 1 second

    cap.release()
    cv2.destroyWindow('Webcam Feed')
    return frame

def move_robot_to_positions(positions):
    global current_position
    #robotopen_gripper(speed=70, max_torque_percentage=70, hold_torque_percentage=70)
    # Split the input into start and end positions
    start_position = positions[:2]
    end_position = positions[2:4]
    promotion_position=positions[-1]

    matrix_value = position_to_matrix_value[end_position]

    #print("value at",end_position," : ",matrix_value)

    
    if start_position in position_to_matrix_index and end_position in position_to_matrix_index:
        start_row, start_col = position_to_matrix_index[start_position]
        end_row, end_col = position_to_matrix_index[end_position]
        
        # Get pick and place poses
      
        pick_x, pick_y = position_matrix[start_row][start_col]
        place_x, place_y = position_matrix[end_row][end_col]


        def dump_move():
        
            pick2_x, pick2_y = place_x, place_y 
            dump_x, dump_y = 0.259, 0.167

            #print("Opening gripper...")
            robot.open_gripper(speed=70, max_torque_percentage=70, hold_torque_percentage=70)

            hover_pick_pose2 = PoseObject(
            x=pick2_x, y=pick2_y, z=0.233,
            roll=-0.23, pitch=1.475, yaw=1.325
            )
            #print(f"Moving to place pose at {end_position}...")
            robot.move_pose(hover_pick_pose2)
            
            pick_pose = PoseObject(
                x=pick2_x, y=pick2_y, z=0.105,
                roll=-0.23, pitch=1.475, yaw=1.325
            )
            
            #print(f"Moving to pick pose at {start_position}...")
            robot.move_pose(pick_pose)
            
            #print("Grasping...")
            robot.close_gripper(speed=45, max_torque_percentage=45, hold_torque_percentage=45)
            #print(f"Picked coordinates: ({pick2_x}, {pick2_y})")
            
            nav_pose = PoseObject(
            x=pick2_x, y=pick2_y, z=0.233,
            roll=-0.23, pitch=1.475, yaw=1.325
            )
        
            # Return to observation pose
            #print("Returning to navigation pose...")
            robot.move_pose(nav_pose)

            hover_dump_pose = PoseObject(
                x=dump_x, y=dump_y, z=0.233,
                roll=0.751, pitch=1.23, yaw=0.953
            )
            #print(f"Moving to dump pose at {end_position}...")
            robot.move_pose(hover_dump_pose)
        
            
            dump_pose = PoseObject(
                x=dump_x, y=dump_y, z=0.138,
                roll=0.751, pitch=1.23, yaw=0.953
            )
            #print(f"Moving to dump pose at {end_position}...")
            robot.move_pose(dump_pose)
            
            #print("Releasing...")
            robot.open_gripper(speed=70, max_torque_percentage=70, hold_torque_percentage=70)
            #print(f"Placed coordinates: ({dump_x}, {dump_y})")
            robot.move_pose(hover_dump_pose)
            
            #print("Returning to observation pose...")
            

        if matrix_value == 2 or matrix_value ==1 :  #piece capture
            dump_move()
        
        elif r_enpass==1:
            dump_move()
            return
            
       
        robot.open_gripper(speed=70, max_torque_percentage=70, hold_torque_percentage=70)

        hover_pick_pose = PoseObject(
            x=pick_x, y=pick_y, z=0.233,
            roll=-0.23, pitch=1.475, yaw=1.325
        )
        #print(f"Moving to place pose at {end_position}...")
        robot.move_pose(hover_pick_pose)

        # Move to pick pose
        pick_pose = PoseObject(
            x=pick_x, y=pick_y, z=0.103,
            roll=-0.23, pitch=1.475, yaw=1.325
        )
        
        #print(f"Moving to pick pose at {start_position}...")
        
        #robot.release_with_tool()
        robot.move_pose(pick_pose)
        #robot.release_with_tool()
        # Grasp the tool
        #print("Grasping...")
        ##robotgrasp_with_tool()
        robot.close_gripper(speed=70, max_torque_percentage=70, hold_torque_percentage=70)
        
        # Print picked coordinates
        #print(f"Picked coordinates: ({pick_x}, {pick_y})")

        nav_pose = PoseObject(
            x=pick_x, y=pick_y, z=0.233,
            roll=-0.23, pitch=1.475, yaw=1.325
        )
        
        # Return to observation pose
        #print("Returning to navigation pose...")
        robot.move_pose(nav_pose)

        hover_place_pose = PoseObject(
            x=place_x, y=place_y, z=0.233,
            roll=-0.23, pitch=1.475, yaw=1.325
        )
        #print(f"Moving to place pose at {end_position}...")
        robot.move_pose(hover_place_pose)

        # Move to place pose
        place_pose = PoseObject(
            x=place_x, y=place_y, z=0.103,
            roll=-0.23, pitch=1.475, yaw=1.325
        )
        #print(f"Moving to place pose at {end_position}...")
        robot.move_pose(place_pose)
        
        # Release the tool
        #print("Releasing...")
        robot.open_gripper(speed=70, max_torque_percentage=70, hold_torque_percentage=70)
        #robot.release_with_tool()
        
        hover_place_pose = PoseObject(
            x=place_x, y=place_y, z=0.233,
            roll=-0.23, pitch=1.475, yaw=1.325
        )
        #print(f"Moving to place pose at {end_position}...")
        robot.move_pose(hover_place_pose)
        # Print placed coordinates
        #print(f"Placed coordinates: ({place_x}, {place_y})")
        
        # Return to observation pose
        #print("Returning to observation pose...")
        robot.move_pose(observation_pose)
        robot.close_gripper(speed=70, max_torque_percentage=70, hold_torque_percentage=70)
        #robot.grasp_with_tool()
        
        current_position = end_position

        #queen promotion
        if promotion_position == 'q'or promotion_position == 'Q':
            dump_move()
            robot.open_gripper(speed=70, max_torque_percentage=70, hold_torque_percentage=70)
            # Move to promotion pose
            if robot_piece=='1':
                promotion_x,promotion_y=0.27,0.015
            else:
                promotion_x,promotion_y=0.39,0.015 

            promotion_pose = PoseObject(
                x=promotion_x, y=promotion_y, z=0.103,
                roll=-2.948, pitch=1.533, yaw=-2.833
            )
                
            #print(f"Moving to pick pose at {start_position}...")
            hover_promotion_pose = PoseObject(
                x=promotion_x, y=promotion_y, z=0.233,
                roll=-2.948, pitch=1.533, yaw=-2.833
            )
            robot.move_pose(hover_promotion_pose)
                #robot.release_with_tool()
            robot.move_pose(promotion_pose)
                #robot.release_with_tool()
                # Grasp the tool
            #print("Grasping...")
                ##robotgrasp_with_tool()
            robot.close_gripper(speed=70, max_torque_percentage=70, hold_torque_percentage=70)
                
                # Print picked coordinates
            #print(f"Picked coordinates: ({pick_x}, {pick_y})")
                
                # Return to observation pose
            #print("Returning to observation pose...")
            robot.move_pose(hover_promotion_pose)

            robot.move_pose(hover_place_pose)
        
                
                # Move to place pose
            place_pose = PoseObject(
                    x=place_x, y=place_y, z=0.103,
                    roll=-0.23, pitch=1.475, yaw=1.325
                )
            #print(f"Moving to place pose at {end_position}...")
            robot.move_pose(place_pose)
                
                # Release the tool
            #print("Releasing...")
            robot.open_gripper(speed=70, max_torque_percentage=70, hold_torque_percentage=70)
                #robot.release_with_tool()
                
                # Print placed coordinates
            #print(f"Placed coordinates: ({place_x}, {place_y})")
                
                # Return to observation pose
            #print("Returning to observation pose...")
            robot.move_pose(hover_place_pose)

            robot.move_pose(observation_pose)

            robot.close_gripper(speed=70, max_torque_percentage=70, hold_torque_percentage=70)
            #robot.grasp_with_tool()



    else:
        print(f"Positions {start_position} or {end_position} are not valid.\n")

def game_check():
    global check
    check=0
    if board.is_check():
        check=1
        print("Check!\n")
        frequency = 5  # Hz
        robot.led_ring_flashing([255, 65, 0],1./frequency, 0, False)
        

    if board.is_game_over():
        print(board)
        print("Game over!\n")
        print("Result:", board.result())
        result = board.result()

        if robot_piece==1:

            if result == "1-0": 
                print("Congratulation you won!\n")
                frequency = 7  # Hz
                robot.led_ring_flashing([0, 255, 0], 1./frequency, 0, True)
                        
            elif result == "0-1":
                print("Robot wins!\n")
                robot.led_ring_chase([255, 0, 0], iterations=7, wait=True)

                        
            elif result == "1/2-1/2":
                print("Draw!\n")
                color_list = [
                [0, 255, 0],
                [255, 0, 0]
                ]
                robot.led_ring_alternate(color_list, 1, 10, True)
            else:
                print("Unknown result:", result)
            return True  # Game is over
        else:
            if result == "0-1" :
                print("Congratulation you won!\n")
                frequency = 7  # Hz
                robot.led_ring_flashing([0, 255, 0], 1./frequency, 0, True)
                        
            elif result == "1-0":
                print("Robot wins!\n")
                robot.led_ring_chase([255, 0, 0], iterations=4, wait=True)

                        
            elif result == "1/2-1/2":
                print("Draw!\n")
                color_list = [
                [0, 255, 0],
                [255, 0, 0]
                ]
                robot.led_ring_alternate(color_list, 1, 10, True)
            else:
                print("Unknown result:", result)
            return True  # Game is over
    return False  # Game continue


 
def play_game():
    # Initialize the chess board
    global board
    board = chess.Board()

    # Create an 8x8 matrix with the initial chess position (for example, all 1s for pawns and pieces)
    
    global current_matrix
    first_iteration=True
    global enpass_capture
    global r_enpass
    global position_to_matrix_value

    initial_matrix1 = np.zeros((8, 8), dtype=int)
    initial_matrix1[:2, :] = 1
    initial_matrix1[-2:, :] = 2

    initial_matrix2 = np.zeros((8, 8), dtype=int)
    initial_matrix2[:2, :] = 2
    initial_matrix2[-2:, :] = 1
    image_capt_iter=True
    global robot_piece

        # Open Stockfish engine
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
        while True:

            while image_capt_iter:
                # Capture image from webcam
                
                print("Capturing image from webcam...\n")
                image = capture_image_from_webcam()
                if image is None:
                    print("Failed to capture image. Retrying in 10 seconds...\n")
                    time.sleep(10)
                    continue

                # Detect and analyze chessboard
                cropped_chessboard = detect_chessboard(image)

                if cropped_chessboard is None:
                    print("Failed to detect chessboard. Retrying in 10 seconds...\n")
                    time.sleep(10)
                    continue

                result_img,genmatrix = analyze_chessboard(cropped_chessboard)

                # Calculate the difference matrix
                result_matrix1 = initial_matrix1.astype(int) - genmatrix.astype(int)
                result_matrix2 = initial_matrix2.astype(int) - genmatrix.astype(int)
                # Check if there are any differences; if not, retry in 10 seconds
                if np.all(np.logical_or(result_matrix1 == 0, result_matrix2 == 0)):
                    robot.led_ring_solid([0, 255, 0])
                    print("Game begins!!\n")
                    print(board)
                    print()
                    
                    image_capt_iter = False
                    

            # Print the matrices for debugging purposes
            if first_iteration:
                if np.all(genmatrix[:2, :] == 2):
                    stockfish_is_white = True
                    robot_piece = 2
                    current_matrix=genmatrix
                else:
                    stockfish_is_white = False
                    robot_piece = 1
                    current_matrix=genmatrix
                first_iteration = False

            robot_cord()
        

            if stockfish_is_white:

                print("stockfish play white\n")
                
                print()

                # Define rows and columns for chessboard notation
                rows = '12345678'
                cols = 'hgfedcba'

                # Create the position_to_matrix_index dictionary
               

                position_to_matrix_value = {}

                # Function to convert chessboard position to matrix index
                def chess_position_to_index(position):
                    col, row = position
                    matrix_row = int(row)-1  # Convert row to matrix index (0-based)
                    matrix_col = cols.index(col)  # Convert column to matrix index (0-based)
                    return (matrix_row, matrix_col)
                
                

                # Populate the dictionary with values from current_matrix
                for row in rows:
                    for col in cols:
                        position = col + row
                        matrix_index = chess_position_to_index(position)
                        position_to_matrix_value[position] = genmatrix[matrix_index]
                

        

                result = engine.play(board, chess.engine.Limit(time=2.0))
                frequency = 5  # Hz
                robot.led_ring_flashing([0, 0, 255], 1./frequency, 0, False)
                move=result.move
                piece = board.piece_at(move.from_square)


                if piece is not None and piece.piece_type == chess.PAWN:
                    
                    if chess.square_rank(move.to_square) == 7:  # Check for promotion rank for white pawns
                       
                        move = chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)
                        print("White pawn promotion to Queen")
                        result.move = move


                print(f"Stockfish's move: {result.move}\n")
                board.push(move)
                print()

                # Convert Stockfish's move to concatenated position format
                
                stockfish_move = move.uci()
                stockfish_concatenated_positions = stockfish_move[:2] + stockfish_move[2:]
                #print(f"Stockfish's concatenated positions: {stockfish_concatenated_positions}")

                #enpass check()
                # En passant check
                
                r_enpass = 0

                # Get the previous move
                previous_move = board.peek() if len(board.move_stack) > 1 else None

                # Check if the previous move was a double-step pawn move
                previous_double_step = (
                    previous_move and 
                    board.piece_at(previous_move.to_square).piece_type == chess.PAWN and 
                    abs(chess.square_rank(previous_move.to_square) - chess.square_rank(previous_move.from_square)) == 2
                )

                # Check if Stockfish's move is an en passant capture
                
               

                if piece and piece.piece_type == chess.PAWN and previous_double_step:
                    from_square = result.move.from_square
                    to_square = result.move.to_square
                    if abs(chess.square_file(from_square) - chess.square_file(to_square)) == 1 and \
                    abs(chess.square_rank(from_square) - chess.square_rank(to_square)) == 1 and \
                    not board.piece_at(to_square):
                        r_enpass = 1
                        
                        print("Stockfish's move is an en passant capture\n")
                        # Determine the rank of the pawn being captured
                        target_rank = str(int(stockfish_move[3]) + (1 if piece.color == chess.WHITE else -1))
                        enpass_capture = stockfish_move[:2] + stockfish_move[2] + target_rank
                        move_robot_to_positions(enpass_capture)
                    
                # Split the concatenated string into two parts
                from_position = stockfish_concatenated_positions[:2]
                to_position = stockfish_concatenated_positions[2:]

                # Map the positions to matrix indices
                from_col = cols.index(from_position[0])
                from_row = rows.index(from_position[1])
                to_col = cols.index(to_position[0])
                to_row = rows.index(to_position[1])

                # Update the current matrix with the move
                

                move_robot_to_positions(stockfish_concatenated_positions)
                # Print the final board and result
                current_matrix[from_row, from_col] = 0
                current_matrix[to_row, to_col] = 2


                #castling for robot
                if piece is not None and piece.piece_type == chess.KING:
                    if move.from_square == chess.E1:
                        if move.to_square == chess.G1:  # Kingside castling
                            print("Castling detected: White kingside\n")
                            castle = "h1f1"
                        elif move.to_square == chess.C1:  # Queenside castling
                            print("Castling detected: White queenside\n")
                            castle = "a1d1"

                        # Move the rook for castling
                        move_robot_to_positions(castle)

                        from_position = castle[:2]
                        to_position = castle[2:]

                        # Map the positions to matrix indices
                        from_col = cols.index(from_position[0])
                        from_row = rows.index(from_position[1])
                        to_col = cols.index(to_position[0])
                        to_row = rows.index(to_position[1])

                        # Update the current matrix with the move
                        current_matrix[from_row, from_col] = 0
                        current_matrix[to_row, to_col] = 2

                print(f"Board Scenario after Stockfish move: {result.move}\n")
                print(board)
                print()
                
                game_over = game_check()
                if check==0:
                    robot.led_ring_solid([0, 255, 0])

                if game_over:
                    break

                image_cap=True

                time_check=True

                while image_cap:

                    while time_check:

                        time.sleep(10)
                        time_check=False

                    if check==0:
                        robot.led_ring_solid([128, 0, 128])
                    # Capture image from webcam
                    
                    print("Capturing image from webcam...\n")
                    image = capture_image_from_webcam()
                    if image is None:
                        print("Failed to capture image. Retrying soon...\n")
                        time.sleep(10)
                        continue

                    # Detect and analyze chessboard
                    cropped_chessboard = detect_chessboard(image)
                    if cropped_chessboard is None:
                        print("Failed to detect chessboard. Retrying in 10 seconds...\n")
                        time.sleep(10)
                        continue

                    result_img,genmatrix = analyze_chessboard(cropped_chessboard)

                    # Calculate the difference matrix
                    result_matrix = current_matrix.astype(int) - genmatrix.astype(int)

                    # Check if there are any differences; if not, retry in 10 seconds
                    if np.all(result_matrix == 0):
                        print("No chess moves done. Retrying in 10 seconds...\n")
                        time.sleep(10)
                        continue

                    # Find and concatenate the positions where the values differ
                    concatenated_positions = ""
                    for row in range(result_matrix.shape[0]):
                        for col in range(result_matrix.shape[1]):
                            if result_matrix[row, col] == 1 or result_matrix[row, col] == 2:
                                notation = f"{cols[col]}{rows[row]}"
                                concatenated_positions = notation + concatenated_positions
                            elif result_matrix[row, col] == -1 or result_matrix[row, col] == -2:
                                notation = f"{cols[col]}{rows[row]}"
                                concatenated_positions = concatenated_positions + notation

                    #print(f"\nConcatenated positions: {concatenated_positions}")

                    #user side castling

                    if concatenated_positions=="e8h8g8f8":
                        concatenated_positions="e8g8"

                    elif concatenated_positions=="a8e8d8c8":
                        concatenated_positions="e8c8"

                    # Ensure concatenated_positions is a valid UCI move string
                    user_move = concatenated_positions.strip()
                    if len(user_move)<6:
                        print(f"Your move (in UCI format, e.g., e2e4): {user_move}\n")
                    user_enpass=0

                    try:
                        # Validate and apply the user's move
                        move = chess.Move.from_uci(user_move)
                        piece = board.piece_at(move.from_square)

                        if move in board.legal_moves:

        

                            if board.piece_at(move.from_square).piece_type == chess.PAWN:
                                if chess.square_rank(move.to_square) == 0 :
                                    if move.promotion is None:
                                        move.promotion = chess.QUEEN

                            previous_move = board.peek() if len(board.move_stack) > 1 else None

                            if previous_move is not None:
                                previous_piece = board.piece_at(previous_move.to_square)
                                if previous_piece is not None:
                                    previous_double_step = (
                                        previous_piece.piece_type == chess.PAWN and
                                        abs(chess.square_rank(previous_move.to_square) - chess.square_rank(previous_move.from_square)) == 2
                                    )

                                    if previous_double_step:
                                        from_square = previous_move.from_square
                                        to_square = previous_move.to_square

                                        if abs(chess.square_file(from_square) - chess.square_file(to_square)) == 1 and \
                                        abs(chess.square_rank(from_square) - chess.square_rank(to_square)) == 1 and \
                                        not board.piece_at(to_square):
                                            user_enpass = 1

                            board.push(move)
                            current_matrix = genmatrix
                            robot.led_ring_solid([0, 255, 0])
                            image_cap=False
                        else:
                            print("Illegal move! Try again.\n")
                            continue  # Restart the loop if the move is illegal
                    except ValueError:
                        #print("Invalid move format! Try again.")
                        continue  # Restart the loop if the move format is invalid

                # Check if the game is over after the user's move


            
                if user_enpass==1:

                    enpass_move = concatenated_positions.strip()

                # Display user's concatenated positions
                
                    print("User's move is an en passant capture\n")
                    target_rank = str(int(enpass_move[3]) + 1)  # Subtract 1 from the target rank for White's en passant
                    enpass_capture = enpass_move[:2] + enpass_move[2] + target_rank

                    from_position = enpass_capture[:2]
                    to_position = enpass_capture[2:]

                # Map the positions to matrix indices
                    
                    #update en passant of user move after robot move
                    current_matrix[to_row, to_col] = 0
                print(f"Board Scenario after user move: {user_move}\n")
                print(board)
                print()
                
                robot.led_ring_solid([0, 255, 0])

                game_over = game_check()

                if game_over:
                    break
            
            else:

                result_matrix = current_matrix.astype(int) - genmatrix.astype(int)
                game_over = game_check()
                
                if game_over:
                    break

                print("user plays white\n")
               


                # Define rows and columns for chessboard notation
                rows = '87654321'
                cols = 'abcdefgh'

                # Create the position_to_matrix_index dictionary
               

                position_to_matrix_value = {}

                # Function to convert chessboard position to matrix index
                def chess_position_to_index(position):
                    col, row = position
                    matrix_row = 8-int(row) # Convert row to matrix index (0-based)
                    matrix_col = cols.index(col)  # Convert column to matrix index (0-based)
                    return (matrix_row, matrix_col)
                
                

                # Populate the dictionary with values from current_matrix
                for row in rows:
                    for col in cols:
                        position = col + row
                        matrix_index = chess_position_to_index(position)
                        position_to_matrix_value[position] = genmatrix[matrix_index]
                
                # Print the matrices for debugging purposes
                '''print("Current Matrix:")
                print(current_matrix)
                print("\nGenerated Matrix:")
                print(genmatrix)
                print("\nResult Matrix (current - generated):")
                print(result_matrix)'''

                # Chessboard notation mapping
                rows = '87654321'
                cols = 'abcdefgh'

                image_cap=True
                time_check=True

                while image_cap:

                    while time_check:

                        time.sleep(10)
                        time_check=False

                    if check==0:

                        robot.led_ring_solid([128, 0, 128])

                    # Capture image from webcam
                    print("Capturing image from webcam...\n")
                    image = capture_image_from_webcam()
                    if image is None:
                        print("Failed to capture image. Retrying in 10 seconds...\n")
                        time.sleep(10)
                        continue

                    # Detect and analyze chessboard
                    cropped_chessboard = detect_chessboard(image)
                    if cropped_chessboard is None:
                        print("Failed to detect chessboard. Retrying in 10 seconds...\n")
                        time.sleep(10)
                        continue

                    result_img,genmatrix = analyze_chessboard(cropped_chessboard)

                    # Calculate the difference matrix
                    result_matrix = current_matrix.astype(int) - genmatrix.astype(int)

                    # Check if there are any differences; if not, retry in 10 seconds
                    if np.all(result_matrix == 0):
                        print("No chess moves done, retrying in 10 seconds\n")
                        time.sleep(10)
                        continue

                    # Find and concatenate the positions where the values differ
                    concatenated_positions = ""
                    for row in range(result_matrix.shape[0]):
                        for col in range(result_matrix.shape[1]):
                            if result_matrix[row, col] == 1 or result_matrix[row, col] == 2:
                                notation = f"{cols[col]}{rows[row]}"
                                concatenated_positions = notation + concatenated_positions
                            elif result_matrix[row, col] == -1 or result_matrix[row, col] == -2:
                                notation = f"{cols[col]}{rows[row]}"
                                concatenated_positions = concatenated_positions + notation

                    #print(f"\nConcatenated positions: {concatenated_positions}")

                    #user side castling

                    if concatenated_positions=="h1e1f1g1":
                        concatenated_positions="e1g1"

                    elif concatenated_positions=="e1a1c1d1":
                        concatenated_positions="e1c1"

                    # Ensure concatenated_positions is a valid UCI move string
                    user_move = concatenated_positions.strip()
                    if len(user_move)<6:
                        print(f"Your move (in UCI format, e.g., e2e4): {user_move}\n")
                    user_enpass=0

                    try:
                        # Validate and apply the user's move
                        move = chess.Move.from_uci(user_move)
                        piece = board.piece_at(move.from_square)

                        if move in board.legal_moves:
                            
                        

                            if board.piece_at(move.from_square).piece_type == chess.PAWN:
                                if chess.square_rank(move.to_square) == 7 or chess.square_rank(move.to_square) == 0:
                                    if move.promotion is None:
                                        move.promotion = chess.QUEEN

                            previous_move = board.peek() if len(board.move_stack) > 1 else None

                            if previous_move is not None:
                                previous_piece = board.piece_at(previous_move.to_square)
                                if previous_piece is not None:
                                    previous_double_step = (
                                        previous_piece.piece_type == chess.PAWN and
                                        abs(chess.square_rank(previous_move.to_square) - chess.square_rank(previous_move.from_square)) == 2
                                    )

                                    if previous_double_step:
                                        from_square = previous_move.from_square
                                        to_square = previous_move.to_square

                                        if abs(chess.square_file(from_square) - chess.square_file(to_square)) == 1 and \
                                        abs(chess.square_rank(from_square) - chess.square_rank(to_square)) == 1 and \
                                        not board.piece_at(to_square):
                                            user_enpass = 1

                            board.push(move)
                            current_matrix = genmatrix
                            robot.led_ring_solid([0, 255, 0])
                            image_cap=False
                        else:
                            print("Illegal move! Try again.\n")
                            continue  # Restart the loop if the move is illegal
                    except ValueError:
                        #print("Invalid move format! Try again.")
                        continue  # Restart the loop if the move format is invalid

                # Check if the game is over after the user's move
                # Define rows and columns for chessboard notation
                rows = '87654321'
                cols = 'abcdefgh'

                # Create the position_to_matrix_index dictionary
            

                position_to_matrix_value = {}

                # Function to convert chessboard position to matrix index
                def chess_position_to_index(position):
                    col, row = position
                    matrix_row = 8-int(row) # Convert row to matrix index (0-based)
                    matrix_col = cols.index(col)  # Convert column to matrix index (0-based)
                    return (matrix_row, matrix_col)
                
                

                # Populate the dictionary with values from current_matrix
                for row in rows:
                    for col in cols:
                        position = col + row
                        matrix_index = chess_position_to_index(position)
                        position_to_matrix_value[position] = genmatrix[matrix_index]
                    

                game_over = game_check()

                print(f"Board Scenario after user move:{user_move}\n")
                print(board)
                print()

                if game_over:
                    break

            

                result = engine.play(board, chess.engine.Limit(time=2.0))
                frequency = 5  # Hz
                robot.led_ring_flashing([0, 0, 255], 1./frequency, 0, False)
                move=result.move
                piece = board.piece_at(move.from_square)

                if piece is not None and piece.piece_type == chess.PAWN:
                    if chess.square_rank(move.to_square) == 7:  # Check for promotion rank for black pawns
                        if move.promotion is None:
                            move.promotion = chess.QUEEN


                print(f"Stockfish's move: {result.move}\n")
                board.push(move)

                # Convert Stockfish's move to concatenated position format
                
                stockfish_move = move.uci()
                stockfish_concatenated_positions = stockfish_move[:2] + stockfish_move[2:]
                #print(f"Stockfish's concatenated positions: {stockfish_concatenated_positions}")

                #enpass check()
                # En passant check
                
                r_enpass = 0

                # Get the previous move
                previous_move = board.peek() if len(board.move_stack) > 1 else None

                # Check if the previous move was a double-step pawn move
                previous_double_step = (
                    previous_move and 
                    board.piece_at(previous_move.to_square).piece_type == chess.PAWN and 
                    abs(chess.square_rank(previous_move.to_square) - chess.square_rank(previous_move.from_square)) == 2
                )

                # Check if Stockfish's move is an en passant capture
                
               

                if piece and piece.piece_type == chess.PAWN and previous_double_step:
                    from_square = result.move.from_square
                    to_square = result.move.to_square
                    if abs(chess.square_file(from_square) - chess.square_file(to_square)) == 1 and \
                    abs(chess.square_rank(from_square) - chess.square_rank(to_square)) == 1 and \
                    not board.piece_at(to_square):
                        r_enpass = 1
                        
                        print("Stockfish's move is an en passant capture\n")
                        # Determine the rank of the pawn being captured
                        target_rank = str(int(stockfish_move[3]) + (1 if piece.color == chess.WHITE else -1))
                        enpass_capture = stockfish_move[:2] + stockfish_move[2] + target_rank
                        move_robot_to_positions(enpass_capture)
                    
                # Split the concatenated string into two parts
                from_position = stockfish_concatenated_positions[:2]
                to_position = stockfish_concatenated_positions[2:]

                # Map the positions to matrix indices
                from_col = cols.index(from_position[0])
                from_row = rows.index(from_position[1])
                to_col = cols.index(to_position[0])
                to_row = rows.index(to_position[1])

                # Update the current matrix with the move
                

                move_robot_to_positions(stockfish_concatenated_positions)
                # Print the final board and result
                current_matrix[from_row, from_col] = 0
                current_matrix[to_row, to_col] = 1


                #castling for robot
                if piece is not None and piece.piece_type == chess.KING:
                    if move.from_square == chess.E8:
                        if move.to_square == chess.G8:  # Kingside castling
                            print("Castling detected: Black kingside\n")
                            castle = "h8f8"
                        elif move.to_square == chess.C8:  # Queenside castling
                            print("Castling detected: Black queenside\n")
                            castle = "a8d8"

                        # Move the rook for castling
                        move_robot_to_positions(castle)

                        from_position = castle[:2]
                        to_position = castle[2:]

                        # Map the positions to matrix indices
                        from_col = cols.index(from_position[0])
                        from_row = rows.index(from_position[1])
                        to_col = cols.index(to_position[0])
                        to_row = rows.index(to_position[1])

                        # Update the current matrix with the move
                        current_matrix[from_row, from_col] = 0
                        current_matrix[to_row, to_col] = 1

                if user_enpass==1:

                    enpass_move = concatenated_positions.strip()

                # Display user's concatenated positions
                
                    print("User's move is an en passant capture\n")
                    target_rank = str(int(enpass_move[3]) - 1)  # Subtract 1 from the target rank for White's en passant
                    enpass_capture = enpass_move[:2] + enpass_move[2] + target_rank

                    from_position = enpass_capture[:2]
                    to_position = enpass_capture[2:]

                # Map the positions to matrix indices
                    
                    #update en passant of user move after robot move
                    current_matrix[to_row, to_col] = 0

                print(f"Board Scenario after Stockfish move: {result.move}\n")
                print(board)
                print()
                
                if check==0:

                    robot.led_ring_solid([0, 255, 0])

                game_over = game_check()

                if game_over:
                    break

            
            
def robot_config():
    workspace_name = "chess_workspace2"  # #robot's Workspace Name
    robot_ip_address = "10.10.10.10"
    global robot
    robot = NiryoRobot(robot_ip_address)
    robot.calibrate_auto()  # Calibrate if needed
    robot.update_tool()
    
    global observation_pose
    # Pose definitions
    observation_pose = PoseObject(
        x=0, y=0.124, z=0.225,
        roll=3.124, pitch=1.332, yaw=-1.622
    )

    robot.move_pose(observation_pose)
    robot.open_gripper(speed=70, max_torque_percentage=70, hold_torque_percentage=70)

    

def robot_cord():
    
    # Define the corner coordinates of the chessboard (clockwise starting from top-left)
    top_left = (-0.110, 0.427)
    top_right = (0.160, 0.427)
    bottom_right = (0.160, 0.145)
    bottom_left = (-0.110, 0.145)

    # Number of divisions along each axis
    divisions = 8

    # Calculate the grid step size
    step_x = (top_right[0] - top_left[0]) / divisions
    step_y = (bottom_left[1] - top_left[1]) / divisions

    # Initialize a matrix to store coordinates
    global position_matrix
    position_matrix = [['' for _ in range(divisions)] for _ in range(divisions)]

    # Populate the position matrix and map positions
    global position_to_matrix_index
    position_to_matrix_index = {}

    #STOCKFISH PLAY BLACK
    if robot_piece==1 :
        rows_cord = '12345678'
        cols_cord = 'hgfedcba'

    #STOCKFISH PLAY WHITE
    else:
        rows_cord = '87654321'
        cols_cord = 'abcdefgh'

    for row in range(divisions):
        for col in range(divisions):
            # Calculate center of the current box
            center_x = top_left[0] + col * step_x + step_x / 2
            center_y = top_left[1] + row * step_y + step_y / 2
            
            # Generate position label
            position_label = f"{cols_cord[col]}{rows_cord[row]}"
            
            # Store in matrix and mapping
            position_matrix[row][col] = (center_x, center_y)
            position_to_matrix_index[position_label] = (row, col)
    #print(position_to_matrix_index)

    
if __name__ == "__main__":
    STOCKFISH_PATH = "/home/YOUR_USERNAME/stockfish/stockfish-ubuntu-x86-64-avx2"  

    robot_config()

    global check
    check=0

    play_game()
    color_list = [
    [255, 0, 0],
    [0, 255, 0],
    [0, 0, 255],
    ]
    robot.led_ring_alternate(color_list, iterations=5, wait=True)

    robot.close_connection()