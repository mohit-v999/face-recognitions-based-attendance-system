import cv2
import os

def take_images():
    # Haarcascade load
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

    # Student details input
    Id = input("Enter Your ID: ")
    Name = input("Enter Your Name: ")

    # Create folder if not exists
    if not os.path.exists("TrainingImage"):
        os.makedirs("TrainingImage")

    cam = cv2.VideoCapture(0)
    sampleNum = 0

    while True:
        ret, img = cam.read()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x,y,w,h) in faces:
            sampleNum += 1
            cv2.imwrite("TrainingImage/" + Name + "." + Id + '.' + str(sampleNum) + ".jpg", gray[y:y+h, x:x+w])
            cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
            cv2.imshow('Frame', img)

        # Stop after 50 images OR press 'q'
        if sampleNum >= 50:
            break
        if cv2.waitKey(100) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    print("✅ Images Saved for ID:", Id, " Name:", Name)

if __name__ == "__main__":
    take_images()
