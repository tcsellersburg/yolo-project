# Live face identification from a webcam (low-latency version for the Jetson Nano).
# Run:  python3 identify_camera.py      Press q in the video window (or Ctrl+C) to quit.
#
# Three parts run at the same time so the video never waits:
#   1. Camera thread   - keeps only the newest webcam frame
#   2. Worker thread   - finds faces (YOLO, GPU) and identifies them (face_recognition)
#   3. Main loop       - shows each new frame with the latest boxes and names

import threading
import time
from pathlib import Path

import cv2
import face_recognition
import numpy as np
import torch
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
# TensorRT engine (faster on the Jetson) if it has been exported, otherwise the regular model
FACE_MODEL = "yolov11n-face.engine" if Path("yolov11n-face.engine").exists() else "yolov11n-face.pt"
KNOWN_DIR = Path("known_faces")
TOLERANCE = 0.5            # lower = stricter matching
CAMERA = 0                 # webcam device number (/dev/video0)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
YOLO_IMG_SIZE = 416        # 320 is faster, 640 more accurate
RECOGNIZE_EVERY_S = 0.5    # re-identify faces at most this often (seconds)
MAX_DETECT_FPS = 15        # cap on face detection speed; frees the processor for smooth video
SHOW_STATS = True          # show camera and detection speed in the corner

DEVICE = 0 if torch.cuda.is_available() else "cpu"
CHECKING = "Checking..."   # label shown while a new face is being identified


class Camera:
    """Reads the webcam in the background, keeping only the newest frame."""

    def __init__(self, src, width, height):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise SystemExit("Could not open the webcam")
        print("Camera: {}x{} at {:.0f} FPS (reported)".format(
            int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            self.cap.get(cv2.CAP_PROP_FPS)), flush=True)
        self.frame, self.frame_id = None, 0
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._update, daemon=True).start()

    def _update(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.frame_id = frame, self.frame_id + 1

    def read(self):
        """Returns (frame_id, frame). frame_id only changes when a new frame arrives."""
        with self.lock:
            return self.frame_id, self.frame

    def release(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


class FaceWorker:
    """Finds and identifies faces in the background, so the video never waits."""

    def __init__(self, camera, known_names, known_encodings):
        self.camera = camera
        self.known_names = known_names
        self.known_encodings = known_encodings
        self.detector = YOLO(FACE_MODEL)
        self.results = []              # list of ((top, right, bottom, left), name)
        self.detect_fps = 0.0
        self.last_start = 0.0
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _identify(self, rgb, locations):
        names = []
        encodings = face_recognition.face_encodings(rgb, known_face_locations=locations)
        for enc in encodings:
            name = "Unknown"
            if self.known_encodings:
                distances = face_recognition.face_distance(self.known_encodings, enc)
                best = distances.argmin()
                if distances[best] <= TOLERANCE:
                    name = self.known_names[best]
            names.append(name)
        return names

    @staticmethod
    def _center(loc):
        top, right, bottom, left = loc
        return np.array([(left + right) / 2, (top + bottom) / 2])

    def _carry_names(self, locations, previous):
        """Between identifications, give each box the name of the nearest
        previous box, so names follow people as they move."""
        names = []
        for loc in locations:
            name = "Unknown"
            if previous:
                dists = [np.linalg.norm(self._center(loc) - self._center(p)) for p, _ in previous]
                i = int(np.argmin(dists))
                width = loc[1] - loc[3]
                if dists[i] < width:          # close enough to be the same person
                    name = previous[i][1]
            names.append(name)
        return names

    def _run(self):
        try:
            self._loop()
        except Exception:
            import traceback
            traceback.print_exc()

    def _loop(self):
        last_id, last_recognize = -1, 0.0
        previous = []
        while self.running:
            # Cap the detection rate so the video and camera threads get processor time.
            # Waiting happens before reading, so detection always uses the newest frame.
            wait = (1.0 / MAX_DETECT_FPS) - (time.time() - self.last_start)
            if wait > 0:
                time.sleep(wait)

            frame_id, frame = self.camera.read()
            if frame is None or frame_id == last_id:
                time.sleep(0.002)
                continue
            last_id = frame_id
            start = time.time()
            self.last_start = start

            result = self.detector(frame, imgsz=YOLO_IMG_SIZE, device=DEVICE, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().numpy().astype(int)
            locations = [(y1, x2, y2, x1) for x1, y1, x2, y2 in boxes]

            now = time.time()
            if not locations:
                names = []
            elif (now - last_recognize >= RECOGNIZE_EVERY_S
                  or len(locations) != len(previous)):
                # Show the boxes straight away, before the slower identification step
                quick = self._carry_names(locations, previous)
                quick = [n if n != "Unknown" else CHECKING for n in quick]
                with self.lock:
                    self.results = list(zip(locations, quick))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                names = self._identify(rgb, locations)
                last_recognize = now
            else:
                names = self._carry_names(locations, previous)

            previous = list(zip(locations, names))
            elapsed = time.time() - start
            with self.lock:
                self.results = previous
                self.detect_fps = 0.8 * self.detect_fps + 0.2 * (1.0 / max(elapsed, 1e-6))

    def latest(self):
        with self.lock:
            return list(self.results), self.detect_fps

    def stop(self):
        self.running = False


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

    cam = Camera(CAMERA, FRAME_WIDTH, FRAME_HEIGHT)
    worker = FaceWorker(cam, known_names, known_encodings)

    window = "Face ID (press q to quit)"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    last_id = -1
    cam_fps, last_time = 0.0, time.time()
    reason = "unknown"
    try:
        while True:
            frame_id, frame = cam.read()
            if frame is None or frame_id == last_id:
                time.sleep(0.002)          # wait for the next camera frame
                continue
            last_id = frame_id
            frame = frame.copy()

            # Real frames per second shown on screen (new camera frames only)
            now = time.time()
            cam_fps = 0.9 * cam_fps + 0.1 * (1.0 / max(now - last_time, 1e-6))
            last_time = now

            results, detect_fps = worker.latest()
            for (top, right, bottom, left), name in results:
                if name == CHECKING:
                    color = (0, 200, 255)          # yellow: still identifying
                elif name == "Unknown":
                    color = (0, 0, 255)            # red: not recognised
                else:
                    color = (0, 200, 0)            # green: known person
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.putText(frame, name, (left, max(top - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if SHOW_STATS:
                cv2.putText(frame, f"Video {cam_fps:.0f} FPS | Detect {detect_fps:.0f} FPS",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                reason = "q pressed"
                break
    except KeyboardInterrupt:
        reason = "Ctrl+C pressed"
    finally:
        print("Stopped:", reason, flush=True)
        worker.stop()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
