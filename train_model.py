import cv2
import os
import numpy as np

dataset_path = "dataset"

faces = []
labels = []
label_map = {}
label_id = 0

for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)

    label_map[label_id] = person

    for image in os.listdir(person_path):
        img_path = os.path.join(person_path, image)
        img = cv2.imread(img_path, 0)

        faces.append(img)
        labels.append(label_id)

    label_id += 1

# Train model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))

# Save model
os.makedirs("trainer", exist_ok=True)
recognizer.save("trainer/model.yml")

print("Model trained successfully!")
print("Label map:", label_map)