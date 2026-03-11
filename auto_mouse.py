import cv2
import pyautogui
import numpy as np # Used for smoother math mapping
from ultralytics import YOLO
import time

# --- 1. CONFIGURATION ---
model = YOLO('best.pt')
conf_threshold = 0.6  # Only detect if 60% sure (reduces false clicks)

# Camera Setup
cam_w, cam_h = 640, 480
cap = cv2.VideoCapture(0)
cap.set(3, cam_w)
cap.set(4, cam_h)

# Screen Setup
screen_w, screen_h = pyautogui.size()

# SMOOTHING VARIABLES (Crucial for non-jittery mouse)
# Closer to 0 = smoother but more lag. Closer to 1 = faster but shakier.
smooth_factor = 0.5
prev_x, prev_y = 0, 0
curr_x, curr_y = 0, 0

# CLICK STATE (To prevent spamming clicks)
# We only click once when the gesture *starts*
is_clicking = False
last_gesture = ""

# FRAME MARGIN (Makes it easier to reach corners of screen)
# You don't have to move your hand to the very edge of the camera view.
frame_margin = 100 

print("--- AI MOUSE STARTED ---")
print(f"Screen Size: {screen_w}x{screen_h}")
print("Use 'Paper' to move, 'rock' to click, 'Scissor' to double click.")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # 1. Flip frame horizontally so moving right moves cursor right (mirror view)
    frame = cv2.flip(frame, 1)

    # 2. Run AI Inference
    results = model(frame, verbose=False, stream=True, conf=conf_threshold)
    
    detected_this_frame = False

    for r in results:
        frame = r.plot() # Draw boxes for debugging

        if len(r.boxes) > 0:
            detected_this_frame = True
            
            # Get the strongest detection
            box = r.boxes[0]
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            
            # Get center coordinates of the hand box
            x1, y1, x2, y2 = box.xyxy[0]
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            # Draw the center point for visual feedback
            cv2.circle(frame, (center_x, center_y), 10, (0, 255, 255), cv2.FILLED)

            # --- ACTION LOGIC ---

            # MODE 1: CURSOR MOVEMENT (PAPER)
            if class_name == 'Paper':
                # Reset clicking state so we can click again later
                is_clicking = False 
                last_gesture = 'Paper'

                # Map camera coordinates to screen coordinates with margins
                # This complex line ensures your hand doesn't need to leave the camera view
                x3 = np.interp(center_x, (frame_margin, cam_w - frame_margin), (0, screen_w))
                y3 = np.interp(center_y, (frame_margin, cam_h - frame_margin), (0, screen_h))

                # Smoothing logic (Weighted Average)
                curr_x = prev_x + (x3 - prev_x) * smooth_factor
                curr_y = prev_y + (y3 - prev_y) * smooth_factor

                # Move the actual mouse
                pyautogui.moveTo(screen_w - curr_x, curr_y) # screen_w - curr_x handles mirroring fix
                
                # Update previous positions for next frame
                prev_x, prev_y = curr_x, curr_y

            # MODE 2: SINGLE CLICK (ROCK)
            elif class_name == 'Rock':
                # Only click if we weren't already clicking and this is a new gesture hold
                if not is_clicking and last_gesture != 'rock':
                    print(">>> Left Click")
                    pyautogui.click()
                    is_clicking = True # Lock clicking until gesture changes
                    last_gesture = 'Rock'

            # MODE 3: DOUBLE CLICK (SCISSOR)
            elif class_name == 'Scissors':
                 if not is_clicking and last_gesture != 'Scissor':
                    print(">>> Double Click")
                    pyautogui.doubleClick()
                    is_clicking = True
                    last_gesture = 'Scissor'
        
    # If hand moves out of frame, reset the clicking mechanism
    if not detected_this_frame:
        is_clicking = False
        last_gesture = ""

    # Show the camera feed (Optional, comment out for performance)
    cv2.imshow('AI Mouse Debug View', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()