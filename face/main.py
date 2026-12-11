
import cv2
import mediapipe as mp
import numpy as np
import os
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


model_path = os.path.join(os.path.dirname(__file__), "face_landmarker.task")

base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

landmarker = vision.FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    print("Cannot open Mac webcam")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Cannot read webcam frame")
        break

    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp = int(time.monotonic() * 1000)

    result = landmarker.detect_for_video(
        mp_image,
        timestamp
    )

    direction = "Face Not Detected"

    if result.face_landmarks:

        landmarks = result.face_landmarks[0]

        image_points = []

        landmark_ids = [1, 152, 33, 263, 61, 291]

        for landmark_id in landmark_ids:
            landmark = landmarks[landmark_id]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            image_points.append([x, y])

        image_points = np.array(
            image_points,
            dtype=np.float64
        )

        model_points = np.array([
            [0.0, 0.0, 0.0],
            [0.0, -330.0, -65.0],
            [-225.0, 170.0, -135.0],
            [225.0, 170.0, -135.0],
            [-150.0, -150.0, -125.0],
            [150.0, -150.0, -125.0]
        ], dtype=np.float64)

        focal_length = width

        camera_matrix = np.array([
            [focal_length, 0, width / 2],
            [0, focal_length, height / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        distortion = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if success:

            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

            angles, _, _, _, _, _ = cv2.RQDecomp3x3(
                rotation_matrix
            )

            pitch = angles[0]
            yaw = angles[1]

            

            if yaw > 15:
                direction = "Looking Left"

            elif yaw < -15:
                direction = "Looking Right"

            elif pitch > 15:
                direction = "Looking Up"

            elif pitch < -15:
                direction = "Looking Down"

            else:
                direction = "Looking Straight"

        for landmark_id in landmark_ids:
            landmark = landmarks[landmark_id]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(
                frame,
                (x, y),
                4,
                (0, 255, 0),
                -1
            )

    cv2.putText(
        frame,
        direction,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Face Direction Detection - Mac", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()
