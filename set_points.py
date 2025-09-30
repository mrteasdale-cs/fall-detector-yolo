from ultralytics import YOLO
import cv2
bodyparts = [
    "Nose", "Left Eye", "Right Eye", "Left Ear", "Right Ear",
    "Left Shoulder", "Right Shoulder", "Left Elbow", "Right Elbow",
    "Left Wrist", "Right Wrist", "Left Hip", "Right Hip",
    "Left Knee", "Right Knee", "Left Ankle", "Right Ankle"
]
# Load the pose model (exported OpenVINO or PyTorch is fine)
model = YOLO('yolo11n-pose.pt')  # or model = YOLO('yolo11n-pose_openvino_model/')

# Read an image
img = cv2.imread('test/person.jpg')

# Run pose inference
results = model.predict(img, task="pose")

# Loop over detections
for result in results:
    if result.keypoints is not None:
        for kp in result.keypoints.xy:
            for idx, (x, y) in enumerate(kp):
                # Draw circle for each keypoint
                cv2.circle(img, (int(x), int(y)), 5, (0, 255, 255), -1)
                # Overlay index number
                cv2.putText(img, str(idx), (int(x)+5, int(y)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(img, bodyparts[idx], (int(x)+15, int(y)+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)


# Show the result
cv2.imshow("Keypoints and Indexes", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.imwrite('test/result.jpg', img)