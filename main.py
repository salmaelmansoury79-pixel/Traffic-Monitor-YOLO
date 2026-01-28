import cv2
from ultralytics import YOLO

# charge of the YOLO model
print("⏳ Loading Model...")
model = YOLO('yolov8n.pt') 

# open the video file
cap = cv2.VideoCapture('traffic.mp4')

# check if video opened successfully
if not cap.isOpened():
    print("❌ Error: Video not found or cannot be opened!")
    exit()

print("✅ Video started! Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    
    # the if condition checks if the video has ended
    if not ret:
        print("End of video.")
        break

    # minimize the frame size for faster processing
    frame = cv2.resize(frame, (1020, 600))

    # detect objects in the frame
    results = model(frame, stream=True)

    # draw the quadricules and boxes around detected objects
    for r in results:
        im_array = r.plot()

    # show the frame with detections
    cv2.imshow("Salma's Traffic Monitor", im_array)

    # exit if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()