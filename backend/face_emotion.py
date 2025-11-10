import cv2
import mediapipe as mp

# Initialize Mediapipe face detection
mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

# Start webcam
cam = cv2.VideoCapture(0)

with mp_face.FaceDetection(min_detection_confidence=0.5) as face_detection:
    while True:
        ret, frame = cam.read()
        if not ret:
            break

        # Convert the image color (BGR → RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process frame for face detection
        results = face_detection.process(rgb_frame)

        # Draw rectangles if any faces are detected
        if results.detections:
            for detection in results.detections:
                mp_draw.draw_detection(frame, detection)

        # Display the result
        cv2.imshow("NeuroNudge Face Detection", frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cam.release()
cv2.destroyAllWindows()
