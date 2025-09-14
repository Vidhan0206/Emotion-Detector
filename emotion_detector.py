import cv2
from fer import FER

cap = cv2.VideoCapture(0)

# Create emotion detector
detector = FER()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # 1 = horizontal flip


    # Convert BGR to RGB for FER
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect emotions
    result = detector.detect_emotions(rgb_frame)

    # Display results
    for face in result:
        (x, y, w, h) = face["box"]
        x, y = max(0, x), max(0, y)
        emotions = face["emotions"]

        # Get dominant emotion
        dominant_emotion = max(emotions, key=emotions.get)

        # Draw face box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Display dominant emotion
        cv2.putText(frame, dominant_emotion, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # Show window
    cv2.imshow("Emotion Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam
cap.release()
cv2.destroyAllWindows()
