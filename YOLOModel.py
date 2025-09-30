from ultralytics import YOLO

class YOLOModel:
    def __init__(self, model_path, device='intel:gpu'):
        self.model = YOLO(model_path)
        self.device = device

    def predict_pose(self, frame):
        return self.model.predict(frame, task="pose", device=self.device)
