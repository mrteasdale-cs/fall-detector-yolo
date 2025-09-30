import numpy as np

class PoseFallDetector:
    def __init__(self, threshold=0.5, angle_thresh_lower=80, angle_thresh_upper=135):
        self.threshold = threshold
        self.angle_thresh_lower = angle_thresh_lower
        self.angle_thresh_upper = angle_thresh_upper

    @staticmethod
    def tensor_safe(kp):
        return float(kp.item()) if hasattr(kp, 'item') else float(kp)

    def check_fallen(self, keypoints):
        kp = [tuple(self.tensor_safe(x) for x in point) for point in keypoints]
        # Defensive: Ensure expected keypoints are present
        if len(kp) < 16:
            print('Not enough keypoints detected!')
            return False

        #get the overall p[ersons height
        head_y = kp[0][1]
        hip_y = (kp[11][1] + kp[12][1]) / 2
        shoulder_left = kp[5]
        shoulder_right = kp[6]
        ankle_left = kp[15]
        # Use body height to normalise
        body_height = abs(ankle_left[1] - shoulder_left[1])
        if body_height < 10:  # Avoid zero or very small height
            return False
        height_metric = abs(head_y - hip_y) / body_height

        #get the persons angle from their shoulders
        dx = shoulder_right[0] - shoulder_left[0]
        dy = shoulder_right[1] - shoulder_left[1]
        angle = abs(np.degrees(np.arctan2(dy, dx)))

        #get the angle from torso to their head
        torso_dx = hip_y - head_y
        torso_angle = abs(np.degrees(np.arctan2(torso_dx, body_height)))

        print(f"height metric:{height_metric:.2f}, angle:{angle:.2f}, torso_angle:{torso_angle:.2f}")

        #check flags
        red_flags = 0
        #height too low then fallen over
        if height_metric < self.threshold:
            red_flags += 1
        # Angle near 0 or 180: shoulders are horizontal in image
        if self.angle_thresh_lower <= angle <= self.angle_thresh_upper:
            red_flags += 1
        if torso_angle < 20:
            red_flags += 1

        return red_flags >= 2
