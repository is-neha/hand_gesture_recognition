import cv2
import pyautogui
from ultralytics import YOLO
import time

# --- 1. SETUP ---
# Load your trained model
model = YOLO('best.pt') 

# Get the names of your classes (prints them to terminal so you can check spelling)
print("Model Classes:", model.names)

# Cooldown settings (prevents spamming the same key)
last_action_time = 0
action_cooldown = 1  # Wait 2 seconds between actions

# --- 2. DEFINE YOUR ACTIONS ---
def perform_action(class_name):
    global last_action_time
    
    # Check cooldown
    if time.time() - last_action_time < action_cooldown:
        return

    # --- EDIT THIS SECTION FOR YOUR 3 CLASSES ---
    
    # CLASS 1 ACTION
    if class_name == "Rock": 
        print(f"Action: {class_name} detected -> Volume UP")
        pyautogui.press('volumeup')
        last_action_time = time.time()

    # CLASS 2 ACTION
    elif class_name == "Scissors":
        print(f"Action: {class_name} detected -> Volume DOWN")
        pyautogui.press('volumedown')
        last_action_time = time.time()

    # CLASS 3 ACTION
    elif class_name == "Paper":
        print(f"Action: {class_name} detected -> Mute")
        pyautogui.press('volumemute') 
        last_action_time = time.time()

    # DEBUG: Unrecognized class
    else:
        print(f"Saw {class_name}, but no action assigned.")

# --- 3. RUN CAMERA ---
cap = cv2.VideoCapture(0)

# Set camera resolution (Optional: makes it faster)
cap.set(3, 640)
cap.set(4, 480)

while True:
    ret, frame = cap.read()
    if not ret: break

    # Run AI
    results = model(frame, verbose=False, stream=True, conf=0.5) # conf=0.5 means 50% sure

    for r in results:
        frame = r.plot() # Draw boxes
        
        if len(r.boxes) > 0:
            # Get the top detected class
            class_id = int(r.boxes.cls[0])
            class_name = model.names[class_id]
            
            # Trigger Action
            perform_action(class_name)

    cv2.imshow('My AI Project', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()