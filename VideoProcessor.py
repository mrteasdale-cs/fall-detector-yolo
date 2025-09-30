import cv2

class VideoProcessor:
    def __init__(self, yolo_model, pose_detector, gui):
        self.yolo_model = yolo_model
        self.pose_detector = pose_detector
        self.gui = gui
        self.events = []

    def process_video(self, filename="falling1.mp4"):
        cap = cv2.VideoCapture(filename)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        out = cv2.VideoWriter("runs/annotated_output.mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        frame_idx = 0

        def process_frame():
            nonlocal frame_idx
            ret, frame = cap.read()
            if not ret:
                cap.release()
                out.release()
                cv2.destroyAllWindows()
                return
            results = self.yolo_model.predict_pose(frame)
            fall_detected = False
            for result in results:
                if result.keypoints is not None:
                    for kp in result.keypoints.xy:
                        if self.pose_detector.check_fallen(kp):
                            fall_detected = True
                            xs = [int(x) for x, y in kp]
                            ys = [int(y) for x, y in kp]
                            top_left = (min(xs), min(ys))
                            bottom_right = (max(xs), max(ys))
                            text_display = (top_left[0], top_left[1] + 30)
                            cv2.rectangle(frame, top_left, bottom_right, (0, 0, 255), 2)
                            cv2.putText(frame,"Fall Detected",text_display,cv2.FONT_HERSHEY_PLAIN,2,(0,0,255))
                            self.events.append([frame_idx, frame_idx/fps])
                        for idx, (x, y) in enumerate(kp):
                            cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 255), -1)
                            cv2.putText(frame, str(idx), (int(x)+4, int(y)-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
            self.gui.update_display(frame, fall_detected)
            frame_idx += 1
            out.write(frame)
            self.gui.root.after(20, process_frame)
        process_frame()