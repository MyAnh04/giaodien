# gui.py
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import cv2
import threading
import time
import drowsiness_detection as dd
import os

SHAPE_PREDICTOR_PATH = os.path.join(os.path.dirname(__file__), "shape_predictor_68_face_landmarks.dat")

class DrowsinessGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Driver Drowsiness Detection")
        self.root.geometry("720x580")
        self.running = False

        dd.init_predictor(SHAPE_PREDICTOR_PATH)

        self.video_label = tk.Label(root)
        self.video_label.pack(pady=10)

        self.ear_label = tk.Label(root, text="EAR: 0.0 MAR: 0.0", font=("Arial", 14))
        self.ear_label.pack()

        self.start_button = tk.Button(root, text="Bắt đầu", width=20, command=self.toggle_camera)
        self.start_button.pack(pady=5)

        self.guide_button = tk.Button(root, text="Hướng dẫn sử dụng", width=20, command=self.show_guide)
        self.guide_button.pack(pady=5)

    def show_guide(self):
        messagebox.showinfo("Hướng dẫn sử dụng",
                            "1. Nhấn 'Bắt đầu' để mở camera.\n"
                            "2. Nhìn vào camera để hệ thống theo dõi buồn ngủ.\n"
                            "3. Khi mệt mỏi, cảnh báo phát MP3.")

    def toggle_camera(self):
        if not self.running:
            self.cap = cv2.VideoCapture(0)
            self.running = True
            self.start_button.config(text="Dừng")
            threading.Thread(target=self.update_frame, daemon=True).start()
        else:
            self.running = False
            self.start_button.config(text="Bắt đầu")
            if self.cap:
                self.cap.release()
                self.video_label.config(image='')
                self.ear_label.config(text="EAR: 0.0 MAR: 0.0")

    def update_frame(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                frame, EAR, MAR, drowsy, yawn_flag = dd.process_frame(
                    frame,
                    alarm_func=dd.sound_alarm
                )

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk
                self.video_label.config(image=imgtk)
                self.ear_label.config(text=f"EAR: {EAR:.2f} MAR: {MAR:.2f}")

            time.sleep(0.03)

if __name__ == "__main__":
    root = tk.Tk()
    app = DrowsinessGUI(root)
    root.mainloop()
