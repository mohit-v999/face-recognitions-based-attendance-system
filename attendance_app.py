import cv2
import os
import pandas as pd
import numpy as np
from datetime import datetime
from tkinter import *
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

# ------------------- FILE PATHS -------------------
STUDENT_DETAILS = "StudentDetails.csv"
TRAINING_IMAGE_DIR = "TrainingImage"
TRAINER_FILE = "trainer.yml"
ATTENDANCE_DIR = "Attendance"

os.makedirs(TRAINING_IMAGE_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)

# ------------------- ROOT WINDOW -------------------
root = Tk()
root.title("Face Recognition Attendance System")
root.geometry("950x650")
root.configure(bg="#1e1e2f")  # Dark blue-purple background

# ------------------- STYLES -------------------
style = ttk.Style()
style.theme_use("clam")
style.configure("Treeview", background="#2e2e3f", foreground="white", rowheight=30, fieldbackground="#2e2e3f")
style.map('Treeview', background=[('selected', '#4a90e2')])

style.configure("TButton", font=("Helvetica", 12, "bold"), padding=6, background="#4a90e2", foreground="white")
style.map("TButton",
          foreground=[('active', 'white')],
          background=[('active', '#357ABD')])

# ------------------- TREEVIEW -------------------
tree_frame = Frame(root, bg="#1e1e2f")
tree_frame.pack(pady=20, fill=X)

tree = ttk.Treeview(tree_frame, columns=("ID", "Name", "DateTime"), show="headings", height=12)
tree.heading("ID", text="ID")
tree.heading("Name", text="Name")
tree.heading("DateTime", text="Date & Time")
tree.column("ID", width=100, anchor='center')
tree.column("Name", width=200, anchor='center')
tree.column("DateTime", width=200, anchor='center')
tree.pack(fill=X, padx=20)

# ------------------- FACE RECOGNIZER -------------------
recognizer = cv2.face.LBPHFaceRecognizer_create()

# ------------------- FUNCTIONS -------------------
def register_student():
    Id = entry_id.get()
    name = entry_name.get()

    if not Id.isdigit() or name.strip() == "":
        messagebox.showerror("Error", "Enter valid ID (number) and Name")
        return

    cam = cv2.VideoCapture(0)
    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    count = 0

    while True:
        ret, img = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            cv2.imwrite(f"{TRAINING_IMAGE_DIR}/{name}.{Id}.{count}.jpg", gray[y:y+h, x:x+w])
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 255), 2)

        cv2.imshow("Register Face", img)
        if cv2.waitKey(100) & 0xFF == ord('q') or count >= 30:
            break

    cam.release()
    cv2.destroyAllWindows()

    row = {"ID": int(Id), "NAME": name}
    if os.path.exists(STUDENT_DETAILS):
        df = pd.read_csv(STUDENT_DETAILS)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(STUDENT_DETAILS, index=False)
    messagebox.showinfo("Success", f"Student {name} registered successfully")

def train_model():
    faces, ids = [], []
    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    imagePaths = [os.path.join(TRAINING_IMAGE_DIR, f) for f in os.listdir(TRAINING_IMAGE_DIR)]
    for path in imagePaths:
        pilImage = Image.open(path).convert("L")
        img_numpy = np.array(pilImage, "uint8")
        Id = int(path.split(".")[1])
        faces.append(img_numpy)
        ids.append(Id)

    if faces:
        recognizer.train(faces, np.array(ids))
        recognizer.save(TRAINER_FILE)
        messagebox.showinfo("Training", "Model trained and saved successfully")
    else:
        messagebox.showerror("Error", "No images found for training")

def take_attendance():
    if not os.path.exists(TRAINER_FILE):
        messagebox.showerror("Error", "Please train the model first")
        return

    recognizer.read(TRAINER_FILE)
    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    df = pd.read_csv(STUDENT_DETAILS)
    attendance = pd.DataFrame(columns=["ID", "NAME", "DATETIME"])

    cam = cv2.VideoCapture(0)
    while True:
        ret, img = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:
            id_pred, conf = recognizer.predict(gray[y:y+h, x:x+w])
            if conf < 70:
                row = df.loc[df["ID"] == id_pred]
                if not row.empty:
                    name = row.iloc[0]["NAME"]
                    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    if not ((attendance["ID"] == id_pred) & (attendance["NAME"] == name)).any():
                        attendance = pd.concat([attendance, pd.DataFrame([[id_pred, name, now]], columns=["ID", "NAME", "DATETIME"])], ignore_index=True)
                        tree.insert("", "end", values=(id_pred, name, now))
                    cv2.putText(img, f"{name}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            else:
                cv2.putText(img, "Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 255), 2)

        cv2.imshow("Attendance", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()
    filename = f"{ATTENDANCE_DIR}/Attendance_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv"
    attendance.to_csv(filename, index=False)
    messagebox.showinfo("Saved", f"Attendance saved in {filename}")

# ------------------- INPUT FRAME -------------------
input_frame = Frame(root, bg="#1e1e2f")
input_frame.pack(pady=10)

Label(input_frame, text="Student ID:", bg="#1e1e2f", fg="white", font=("Helvetica", 12, "bold")).grid(row=0, column=0, padx=10, pady=5)
entry_id = Entry(input_frame, font=("Helvetica", 12))
entry_id.grid(row=0, column=1, padx=10, pady=5)

Label(input_frame, text="Name:", bg="#1e1e2f", fg="white", font=("Helvetica", 12, "bold")).grid(row=1, column=0, padx=10, pady=5)
entry_name = Entry(input_frame, font=("Helvetica", 12))
entry_name.grid(row=1, column=1, padx=10, pady=5)

Button(input_frame, text="Register Student", command=register_student).grid(row=2, column=0, pady=10, padx=5)
Button(input_frame, text="Train Model", command=train_model).grid(row=2, column=1, pady=10, padx=5)
Button(input_frame, text="Take Attendance", command=take_attendance).grid(row=3, column=0, columnspan=2, pady=10)

root.mainloop()
