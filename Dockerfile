# Builds the faceid image: Ultralytics for Jetson (JetPack 4) + face_recognition.
# Build it with:  docker-compose build   (takes an hour or more the first time)

# Start from Ultralytics' official image for the Jetson Nano:
# newer Python + GPU-enabled PyTorch + YOLO
FROM ultralytics/ultralytics:latest-jetson-jetpack4

# Tools needed to compile dlib (used by face_recognition)
RUN apt-get update && \
    apt-get install -y --no-install-recommends cmake build-essential && \
    rm -rf /var/lib/apt/lists/*

# Older setuptools avoids a "pkg_resources" error in face_recognition
RUN pip install "setuptools<81"

# Face recognition library (compiles dlib - this is the slow step)
RUN pip install face_recognition

# The project folder is mounted here by docker-compose.yml
WORKDIR /app
