# Live face identification from a webcam (low-latency version for the Jetson Nano).
# Run:  python3 identify_camera.py      Press q in the video window (or Ctrl+C) to quit.
#
# The work is split so nothing waits on anything else:
#   1. Camera thread         - keeps only the newest webcam frame
#   2. Detection thread      - finds faces with YOLO on the GPU, many times per second
#   3. Identification process - works out WHO each face is (face_recognition, on the CPU),
#                               in a separate process so it never slows down detection
#   4. Main loop             - shows each new frame with the latest boxes and names

import multiprocessing as mp
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
# TensorRT engine (faster on the Jetson) if it has been exported, otherwise the regular model
FACE_MODEL = "yolov11n-face.engine" if Path("yolov11n-face.engine").exists() else "yolov11n-face.pt"
KNOWN_DIR = Path("known_faces")
CACHE_FILE = KNOWN_DIR / "encodings_cache.npz"   # saved face measurements for faster startup
TOLERANCE = 0.5            # lower = stricter matching
CAMERA = 0                 # webcam device number (/dev/video0)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
YOLO_IMG_SIZE = 416        # must match the size used for the TensorRT export
MAX_DETECT_FPS = 25        # cap on face detection speed
RECOGNIZE_EVERY_S = 1.0    # re-check who each face is this often (new faces are checked at once)
SHOW_STATS = True          # show speeds in the corner

CHECKING = "Checking..."   # label shown while a new face is being identified


# ---------------------------------------------------------------------------
# KNOWN FACES (with a cache so startup doesn't re-measure every photo)
# ---------------------------------------------------------------------------
def load_known_faces():
    import face_recognition

    files = sorted(p for p in KNOWN_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    signature = [f"{p.name}:{p.stat().st_mtime_ns}:{p.stat().st_size}" for p in files]

    # Reuse saved measurements if the photos haven't changed
    if CACHE_FILE.exists():
        try:
            data = np.load(CACHE_FILE, allow_pickle=False)
            if [str(s) for s in data["signature"]] == signature:
                return [str(n) for n in data["names"]], list(data["encodings"])
        except Exception:
            pass

    names, encodings = [], []
    for path in files:
        found = face_recognition.face_encodings(face_recognition.load_image_file(path))
        if not found:
            print(f"Warning: no face found in {path.name}, skipping", flush=True)
            continue
        names.append(path.stem)
        encodings.append(found[0])

    try:
        np.savez(CACHE_FILE, signature=np.array(signature), names=np.array(names),
                 encodings=np.array(encodings))
    except Exception as e:
        print("Note: could not save face cache:", e, flush=True)
    return names, encodings


# ---------------------------------------------------------------------------
# IDENTIFICATION PROCESS (runs separately so it can't slow down detection)
# ---------------------------------------------------------------------------
def identify_process(requests, results):
    import face_recognition

    names, encodings = load_known_faces()
    results.put(("ready", names))

    while True:
        request = requests.get()
        if request is None:
            break
        request_id, items = request
        start = time.time()
        answers = []
        for track_id, crop, loc in items:
            found = face_recognition.face_encodings(crop, known_face_locations=[loc])
            name = "Unknown"
            if found and encodings:
                distances = face_recognition.face_distance(encodings, found[0])
                best = int(distances.argmin())
                if distances[best] <= TOLERANCE:
                    name = names[best]
            answers.append((track_id, name))
        results.put(("result", request_id, answers, time.time() - start))


# ---------------------------------------------------------------------------
# CAMERA
# ---------------------------------------------------------------------------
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
        with self.lock:
            return self.frame_id, self.frame

    def release(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


# ---------------------------------------------------------------------------
# DETECTION THREAD (+ simple tracking so names follow people between checks)
# ---------------------------------------------------------------------------
def center(loc):
    top, right, bottom, left = loc
    return np.array([(left + right) / 2.0, (top + bottom) / 2.0])


class FaceWorker:
    def __init__(self, camera, detector, device, requests, results):
        self.camera = camera
        self.detector = detector
        self.device = device
        self.requests = requests
        self.results_q = results
        self.tracks = []            # list of {"id", "loc", "name"}
        self.next_id = 0
        self.display = []           # what the main loop draws: [(loc, name)]
        self.detect_fps = 0.0
        self.id_ms = 0.0
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _update_tracks(self, locations):
        """Match each new box to the nearest existing face, so its name carries over."""
        new_tracks, used = [], set()
        for loc in locations:
            width = max(loc[1] - loc[3], 1)
            best, best_dist = None, float("inf")
            for i, t in enumerate(self.tracks):
                if i in used:
                    continue
                d = np.linalg.norm(center(loc) - center(t["loc"]))
                if d < best_dist:
                    best, best_dist = i, d
            if best is not None and best_dist < width:
                used.add(best)
                new_tracks.append({"id": self.tracks[best]["id"], "loc": loc,
                                   "name": self.tracks[best]["name"]})
            else:
                new_tracks.append({"id": self.next_id, "loc": loc, "name": CHECKING})
                self.next_id += 1
        self.tracks = new_tracks

    @staticmethod
    def _crop(frame_rgb, loc):
        """Cut out the face with a margin, and give its position inside the crop."""
        top, right, bottom, left = loc
        h, w = frame_rgb.shape[:2]
        mx, my = (right - left) // 4, (bottom - top) // 4
        x1, y1 = max(left - mx, 0), max(top - my, 0)
        x2, y2 = min(right + mx, w), min(bottom + my, h)
        crop = np.ascontiguousarray(frame_rgb[y1:y2, x1:x2])
        return crop, (top - y1, right - x1, bottom - y1, left - x1)

    def _run(self):
        try:
            self._loop()
        except Exception:
            import traceback
            traceback.print_exc()

    def _loop(self):
        last_frame_id = -1
        last_start = 0.0
        pending, request_id, last_request = False, 0, 0.0

        while self.running:
            # Cap the detection rate (wait first, so detection uses the newest frame)
            wait = (1.0 / MAX_DETECT_FPS) - (time.time() - last_start)
            if wait > 0:
                time.sleep(wait)

            frame_id, frame = self.camera.read()
            if frame is None or frame_id == last_frame_id:
                time.sleep(0.002)
                continue
            last_frame_id = frame_id
            last_start = time.time()

            # 1. Find faces (GPU)
            result = self.detector(frame, imgsz=YOLO_IMG_SIZE, device=self.device, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().numpy().astype(int)
            locations = [(y1, x2, y2, x1) for x1, y1, x2, y2 in boxes]
            self._update_tracks(locations)
            detect_time = time.time() - last_start

            # 2. Collect any finished identifications
            now = time.time()
            try:
                while True:
                    msg = self.results_q.get_nowait()
                    if msg[0] == "result":
                        _, rid, answers, took = msg
                        names = dict(answers)
                        for t in self.tracks:
                            if t["id"] in names:
                                t["name"] = names[t["id"]]
                        pending = False
                        self.id_ms = 0.8 * self.id_ms + 0.2 * took * 1000
            except queue.Empty:
                pass
            if pending and now - last_request > 5:     # give up on a lost request
                pending = False

            # 3. Ask the identification process about faces, without waiting for the answer
            needs_check = any(t["name"] == CHECKING for t in self.tracks)
            if (self.tracks and not pending
                    and (needs_check or now - last_request >= RECOGNIZE_EVERY_S)):
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                items = []
                for t in self.tracks:
                    crop, loc = self._crop(rgb, t["loc"])
                    items.append((t["id"], crop, loc))
                try:
                    self.requests.put_nowait((request_id, items))
                    pending, last_request = True, now
                    request_id += 1
                except queue.Full:
                    pass

            with self.lock:
                self.display = [(t["loc"], t["name"]) for t in self.tracks]
                self.detect_fps = 0.8 * self.detect_fps + 0.2 * (1.0 / max(detect_time, 1e-6))

    def latest(self):
        with self.lock:
            return list(self.display), self.detect_fps, self.id_ms

    def stop(self):
        self.running = False


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    # Start identification first, so it loads the known faces while YOLO loads
    ctx = mp.get_context("spawn")
    requests, results = ctx.Queue(maxsize=1), ctx.Queue()
    id_proc = ctx.Process(target=identify_process, args=(requests, results), daemon=True)
    id_proc.start()

    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    print("YOLO running on:", "GPU" if device == 0 else "CPU", "| model:", FACE_MODEL, flush=True)
    detector = YOLO(FACE_MODEL, task="detect")
    # Warm up the GPU now, so the first real detection isn't slow
    detector(np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), np.uint8),
             imgsz=YOLO_IMG_SIZE, device=device, verbose=False)

    # Wait for the identification process to finish loading known faces
    while True:
        try:
            msg = results.get(timeout=1)
            if msg[0] == "ready":
                print("Known people:", ", ".join(msg[1]), flush=True)
                break
        except queue.Empty:
            if not id_proc.is_alive():
                raise SystemExit("Identification process failed to start")

    cam = Camera(CAMERA, FRAME_WIDTH, FRAME_HEIGHT)
    worker = FaceWorker(cam, detector, device, requests, results)

    window = "Face ID (press q to quit)"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    last_id = -1
    cam_fps, last_time = 0.0, time.time()
    reason = "unknown"
    try:
        while True:
            frame_id, frame = cam.read()
            if frame is None or frame_id == last_id:
                time.sleep(0.002)
                continue
            last_id = frame_id
            frame = frame.copy()

            now = time.time()
            cam_fps = 0.9 * cam_fps + 0.1 * (1.0 / max(now - last_time, 1e-6))
            last_time = now

            display, detect_fps, id_ms = worker.latest()
            for (top, right, bottom, left), name in display:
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
                cv2.putText(frame, f"Video {cam_fps:.0f} | Detect {detect_fps:.0f} FPS | ID {id_ms:.0f} ms",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                reason = "q pressed"
                break
    except KeyboardInterrupt:
        reason = "Ctrl+C pressed"
    finally:
        print("Stopped:", reason, flush=True)
        worker.stop()
        try:
            requests.put_nowait(None)
        except Exception:
            pass
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
