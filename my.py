import cv2

cap = cv2.VideoCapture(0) # Try 1 if 0 fails

if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Camera is working! Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    cv2.imshow('Camera Test', frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()