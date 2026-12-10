# Live face identification from a webcam.
# Run:  python identify_camera.py      Press q to quit.

from pathlib import Path

import cv2
import face_recognition
from ultralytics import YOLO

# Settings
FACE_MODEL = "yolov11n-face.pt"
KNOWN_DIR = Path("known_faces")
TOLERANCE = 0.5
CAMERA = 0          # 0 = first webcam. Try 1 if it opens the wrong one.
EVERY_N_FRAMES = 5  # identify every 5th frame to keep the video smooth

# Learn the known people (same as identify.py)
known_names, known_encodings = [], []
for path in sorted(KNOWN_DIR.iterdir()):
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        found = face_recognition.face_encodings(face_recognition.load_image_file(path))
        if found:
            known_names.append(path.stem)
            known_encodings.append(found[0])
print("Known people:", ", ".join(known_names))

detector = YOLO(FACE_MODEL)

# Connect to the webcam and ask for 1280x720 (faster than full 1080p)
cam = cv2.VideoCapture(CAMERA)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cam.isOpened():
    raise SystemExit("Could not open the webcam")

frame_count = 0
labels = []  # last results: list of (box, name), reused between checks

while True:
    ok, frame = cam.read()  # grab one picture from the camera
    if not ok:
        break

    # Every few frames, find and identify faces again
    if frame_count % EVERY_N_FRAMES == 0:
        boxes = detector(frame, verbose=False)[0].boxes.xyxy.cpu().numpy().astype(int)
        locations = [(y1, x2, y2, x1) for x1, y1, x2, y2 in boxes]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(rgb, known_face_locations=locations)

        labels = []
        for loc, enc in zip(locations, encodings):
            name = "Unknown"
            if known_encodings:
                distances = face_recognition.face_distance(known_encodings, enc)
                best = distances.argmin()
                if distances[best] <= TOLERANCE:
                    name = known_names[best]
            labels.append((loc, name))
    frame_count += 1

    # Draw the latest boxes and names on every frame
    for (top, right, bottom, left), name in labels:
        color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, name, (left, max(top - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Show the video in a window; press q to quit
    cv2.imshow("Face ID (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
