import cv2
import pandas as pd
from datetime import datetime

# Open Webcam
cap = cv2.VideoCapture(0)

# Face Detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

attendance = []

while True:
    ret, frame = cap.read()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        # Draw Rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (255, 0, 0),
            2
        )

        # Attendance Time
        time_now = datetime.now().strftime("%H:%M:%S")

        attendance.append([time_now])

    cv2.imshow("Smart Attendance System", frame)

    # Press Q to Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Save Attendance
df = pd.DataFrame(attendance, columns=["Time"])

df.to_csv("attendance.csv", index=False)

print("Attendance Saved")

cap.release()

cv2.destroyAllWindows()
