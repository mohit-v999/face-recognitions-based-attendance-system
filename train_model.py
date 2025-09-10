import cv2
import numpy as np
import os
from PIL import Image

def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

    # Path of training images
    path = 'TrainingImage'

    def get_images_and_labels(path):
        imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
        faceSamples = []
        ids = []

        for imagePath in imagePaths:
            pilImage = Image.open(imagePath).convert('L')  # grayscale
            imageNp = np.array(pilImage, 'uint8')
            Id = int(os.path.split(imagePath)[-1].split(".")[1])
            faces = detector.detectMultiScale(imageNp)

            for (x, y, w, h) in faces:
                faceSamples.append(imageNp[y:y+h, x:x+w])
                ids.append(Id)
        return faceSamples, ids

    faces, Ids = get_images_and_labels(path)
    recognizer.train(faces, np.array(Ids))

    # Create folder if not exists
    if not os.path.exists("TrainingImageLabel"):
        os.makedirs("TrainingImageLabel")

    recognizer.save("TrainingImageLabel/Trainner.yml")
    print("✅ Model trained and saved as TrainingImageLabel/Trainner.yml")

if __name__ == "__main__":
    train_model()
