import cv2
import csv
from datetime import datetime
import os

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/model.yml")

# Automatically create label map
dataset_path = "dataset"
label_map = {}
for i, person in enumerate(os.listdir(dataset_path)):
    label_map[i] = person

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

# To avoid duplicate entries
marked_names = set()

def mark_attendance(name):
    if name not in marked_names:
        with open("attendance.csv", "a", newline="") as f:
            writer = csv.writer(f)
            time = datetime.now().strftime("%H:%M:%S")
            writer.writerow([name, time])
        marked_names.add(name)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        label, confidence = recognizer.predict(face)
        name = label_map.get(label, "Unknown")

        if confidence < 70:
            mark_attendance(name)
        else:
            name = "Unknown"

        cv2.putText(frame, name, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()