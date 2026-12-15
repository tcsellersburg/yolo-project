# Live face identification from a webcam (performance-tuned for the Jetson Nano).
# Run:  python3 identify_camera.py      Press q to quit.

import threading
import time
from pathlib import Path

import cv2
import face_recognition
import torch
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
FACE_MODEL = "yolov11n-face.pt"   # use "yolov11n-face.engine" after a TensorRT export
KNOWN_DIR = Path("known_faces")
TOLERANCE = 0.5          # lower = stricter matching
CAMERA = 0               # webcam device number (/dev/video0)
FRAME_WIDTH = 640        # smaller frames = faster (was 1280x720)
FRAME_HEIGHT = 480
YOLO_IMG_SIZE = 416      # YOLO's internal image size; 320 is faster, 640 more accurate
EVERY_N_FRAMES = 5       # identify every Nth frame; higher = smoother video
SHOW_FPS = True          # show frames-per-second in the corner

# Use the GPU if PyTorch can see it
DEVICE = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = DEVICE == 0   # half precision is faster on the GPU


class Camera:
    """Reads the webcam in a background thread and always keeps only the
    newest frame. This removes the delay caused by old frames piling up."""

    def __init__(self, src, width, height):
        self.cap = cv2.VideoCapture(src)
        # MJPG lets USB webcams send higher frame rates
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise SystemExit("Could not open the webcam")
        self.ok, self.frame = self.cap.read()
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._update, daemon=True).start()

    def _update(self):
        while self.running:
            ok, frame = self.cap.read()
            with self.lock:
                self.ok, self.frame = ok, frame

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ok, self.frame.copy()

    def release(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


def load_known_faces():
    names, encodings = [], []
    for path in sorted(KNOWN_DIR.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        found = face_recognition.face_encodings(face_recognition.load_image_file(path))
        if not found:
            print(f"Warning: no face found in {path.name}, skipping")
            continue
        names.append(path.stem)
        encodings.append(found[0])
    return names, encodings


def main():
    known_names, known_encodings = load_known_faces()
    print("Known people:", ", ".join(known_names), flush=True)
    print("YOLO running on:", "GPU" if DEVICE == 0 else "CPU", flush=True)

    detector = YOLO(FACE_MODEL)
    cam = Camera(CAMERA, FRAME_WIDTH, FRAME_HEIGHT)

    frame_count = 0
    labels = []                     # last results, reused between checks
    fps, last_time = 0.0, time.time()

    while True:
        ok, frame = cam.read()
        if not ok:
            continue

        # Every few frames: find faces with YOLO, then identify them
        if frame_count % EVERY_N_FRAMES == 0:
            result = detector(frame, imgsz=YOLO_IMG_SIZE, device=DEVICE,
                              half=USE_HALF, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().numpy().astype(int)
            locations = [(y1, x2, y2, x1) for x1, y1, x2, y2 in boxes]

            labels = []
            if locations:   # skip the slow step when nobody is in view
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                encodings = face_recognition.face_encodings(
                    rgb, known_face_locations=locations)
                for loc, enc in zip(locations, encodings):
                    name = "Unknown"
                    if known_encodings:
                        distances = face_recognition.face_distance(known_encodings, enc)
                        best = distances.argmin()
                        if distances[best] <= TOLERANCE:
                            name = known_names[best]
                    labels.append((loc, name))
        frame_count += 1

        # Draw the latest boxes and names
        for (top, right, bottom, left), name in labels:
            color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, name, (left, max(top - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Frames per second (smoothed)
        if SHOW_FPS:
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_time, 1e-6))
            last_time = now
            cv2.putText(frame, f"{fps:.1f} FPS", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Face ID (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
