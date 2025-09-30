import tkinter as tk
from tkinter import filedialog
import cv2
from PIL import Image
from PIL import ImageTk

class GUI:
    def __init__(self, root, video_processor):
        self.root = root
        self.video_processor = video_processor
        self.status_lbl = tk.Label(root, text="No Video Feed", font=("Arial", 26))
        self.status_lbl.pack(padx=25, pady=25)
        self.video_lbl = tk.Label(root)
        self.video_lbl.pack()
        choose_vid_btn = tk.Button(root, text="Choose Video", command=self.choose_video)
        choose_vid_btn.pack()

    def choose_video(self):
        filename = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.avi *.mov"), ("All files", "*.*")])
        if filename:
            print("Selected video file:", filename)
            self.video_processor.process_video(filename)

    def update_display(self, frame, fall_detected):
        if fall_detected:
            self.status_lbl.config(text="Fall detected", fg="red")
        else:
            self.status_lbl.config(text="No fall detected", fg="green")
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_tk = ImageTk.PhotoImage(img_pil)
        self.video_lbl.imgtk = img_tk
        self.video_lbl.config(image=img_tk)