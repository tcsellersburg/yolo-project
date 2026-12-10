"""
Identify people in a photo.

Setup:
  - Put one clear photo of each known person in a folder called known_faces/,
    named after the person, e.g. known_faces/alice.jpg, known_faces/bob.png
  - Put yolov11n-face.pt in the same folder as this script.

Run:
  python identify.py group_photo.jpg
Output:
  Prints who was found and saves result.jpg with labelled boxes.
"""

# ---------------------------------------------------------------------------
# IMPORTS: the tools this script uses
#   sys              - reads the image name you type after "python identify.py"
#   Path             - handles files and folders
#   cv2 (OpenCV)     - opens images, draws boxes, saves the result
#   face_recognition - makes "face fingerprints" and compares them
#   YOLO             - the face detector (finds where faces are)
# ---------------------------------------------------------------------------
import sys
from pathlib import Path

import cv2
import face_recognition
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# SETTINGS
#   FACE_MODEL - the trained YOLO face model (.pt file) to load
#   KNOWN_DIR  - folder with one photo per person the script should know
#   TOLERANCE  - how close two faces must be to count as a match.
#                Lower = stricter. If it mixes people up, lower it (e.g. 0.45).
#                If it misses people it should know, raise it (max ~0.6).
# ---------------------------------------------------------------------------
FACE_MODEL = "yolov11n-face.pt"
KNOWN_DIR = Path("known_faces")
TOLERANCE = 0.5


def load_known_faces():
    """
    Runs once at the start to "learn" the known people.
    For every photo in known_faces/:
      1. skip anything that isn't a .jpg/.jpeg/.png
      2. find the face and turn it into a fingerprint (a list of 128 numbers)
      3. store that fingerprint with the file name as the person's name
    If no face is visible in a photo, it warns you and skips that photo.
    """
    names, encodings = [], []
    for path in sorted(KNOWN_DIR.iterdir()):
        # 1. Only use image files
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        # 2. Load the photo and make a fingerprint for the face in it
        image = face_recognition.load_image_file(path)
        found = face_recognition.face_encodings(image)
        if not found:
            print(f"Warning: no face found in {path.name}, skipping")
            continue

        # 3. Remember the name (file name without .jpg) and the fingerprint
        names.append(path.stem)
        encodings.append(found[0])

    print(f"Loaded {len(names)} known people: {', '.join(names)}")
    return names, encodings


def main():
    # -----------------------------------------------------------------------
    # SETUP
    # Make sure an image name was given, e.g. "python identify.py photo.jpg"
    # -----------------------------------------------------------------------
    if len(sys.argv) != 2:
        print("Usage: python identify.py <image>")
        sys.exit(1)

    # Learn the known people and load the YOLO face detector
    known_names, known_encodings = load_known_faces()
    detector = YOLO(FACE_MODEL)

    # Open the photo to check. OpenCV loads colours in BGR order,
    # but face_recognition expects RGB, so we also make an RGB copy.
    bgr = cv2.imread(sys.argv[1])
    if bgr is None:
        print(f"Could not open {sys.argv[1]}")
        sys.exit(1)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # -----------------------------------------------------------------------
    # STEP 1: YOLO finds the faces
    # YOLO gives each face a box as (left, top, right, bottom).
    # face_recognition wants the same numbers as (top, right, bottom, left),
    # so the second line reorders them.
    # -----------------------------------------------------------------------
    boxes = detector(bgr, verbose=False)[0].boxes.xyxy.cpu().numpy().astype(int)
    locations = [(y1, x2, y2, x1) for x1, y1, x2, y2 in boxes]

    # -----------------------------------------------------------------------
    # STEP 2: Make a fingerprint for every face YOLO found
    # Passing YOLO's boxes in means face_recognition doesn't use its own,
    # weaker face finder.
    # -----------------------------------------------------------------------
    encodings = face_recognition.face_encodings(rgb, known_face_locations=locations)

    # -----------------------------------------------------------------------
    # STEP 3: Match each face against the known people and draw the result
    # -----------------------------------------------------------------------
    for (top, right, bottom, left), enc in zip(locations, encodings):
        name = "Unknown"
        if known_encodings:
            # How different is this face from each known person?
            # (smaller distance = more alike)
            distances = face_recognition.face_distance(known_encodings, enc)

            # Pick the closest person, but only accept them if they're
            # within TOLERANCE; otherwise leave the face as "Unknown"
            best = distances.argmin()
            if distances[best] <= TOLERANCE:
                name = known_names[best]
        print(f"Found: {name}")

        # Draw a box and name: green = recognised, red = unknown
        # (OpenCV colours are BGR, so (0, 0, 255) is red)
        color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(bgr, (left, top), (right, bottom), color, 2)
        cv2.putText(bgr, name, (left, max(top - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # -----------------------------------------------------------------------
    # SAVE: write the labelled image and report how many faces were found
    # -----------------------------------------------------------------------
    cv2.imwrite("result.jpg", bgr)
    print(f"{len(locations)} face(s) found. Saved result.jpg")


# Run main() when this file is started directly ("python identify.py ...").
# Standard Python boilerplate.
if __name__ == "__main__":
    main()
