from ultralytics import YOLO
import tkinter as tk
#import classes
from GUI import GUI
from PoseFallDetector import PoseFallDetector
from VideoProcessor import VideoProcessor
from YOLOModel import YOLOModel
#model.export(format="openvino")

def main():
    root = tk.Tk()
    model = YOLOModel('yolo11n-pose_openvino_model/', device="intel:gpu")
    pose_detector = PoseFallDetector()
    gui = GUI(root, None)
    processor = VideoProcessor(model, pose_detector, gui)
    gui.video_processor = processor

    root.mainloop()

if __name__ == '__main__':
    main()