[Facial Recognition project yolo.md](https://github.com/user-attachments/files/35699220/Facial.Recognition.project.yolo.md)
# Facial Recognition Project (yolo-project)

Identifies known people in a photo or live from a webcam. [YOLO](https://github.com/ultralytics/ultralytics) finds the faces, and [face_recognition](https://github.com/ageitgey/face_recognition) matches each one against photos of people you've added.

Each recognized person gets a **green** box with their name. Everyone else gets a **red** box labeled "Unknown".

## Hardware

- Yahboom Jetson Nano kit (NVIDIA Jetson Nano, B01 carrier board)
- USB webcam (tested with a Veiluera 1080p HD webcam)
- microSD card, **64 GB or larger** (the Docker image alone is several GB)
- 5V 4A barrel-jack power supply recommended (micro-USB power can be unstable under GPU load)

## Operating system

This project uses **Yahboom's Jetson Nano OS image**, from the download materials that come with the Yahboom kit. It is built on NVIDIA's JetPack 4 (Ubuntu 18.04). Flash it following Yahboom's instructions for your kit.

The Jetson Nano only supports JetPack 4. Later JetPack versions are for newer Jetson boards.

> Yahboom's image may set the system language to Chinese, so some command output (such as dates) can appear in Chinese. This doesn't affect the project.

## Why Docker?

JetPack 4 comes with Python 3.6. Ultralytics needs Python 3.8 or newer, and NVIDIA only provides GPU-enabled PyTorch for Python 3.6. Installing a newer Python yourself loses GPU support.

Ultralytics' official JetPack 4 Docker image solves this. It runs a newer Python with GPU-enabled PyTorch inside a container, without changing the Nano's own system.

> Do not replace or upgrade the Nano's system `python3`; the operating system depends on it.

## Setup

### 1. Flash the OS and check storage

After flashing Yahboom's image and completing the first-boot setup, **confirm the system is running from the SD card** before installing anything:

```bash
df -h /
```

The **Size** column should roughly match your SD card (for example about 58G for a 64 GB card). If it shows about **14G**, the system is running from the board's small built-in storage (eMMC) instead of the SD card. Stop and fix this before continuing (see [Troubleshooting](#troubleshooting)), because the Docker image will fill that storage and the Nano can then fail to boot.

Also check free space at any time with `df -h /`. Keep at least 10 GB free.

### 2. Check the JetPack version

```bash
cat /etc/nv_tegra_release
```

The output should start with `R32` (JetPack 4).

### 3. Set up Docker for the GPU

Docker comes with JetPack, but it must be able to use the GPU through the `nvidia` runtime. Check:

```bash
sudo docker info | grep -i runtime
```

If `nvidia` is not listed, install NVIDIA's Docker add-on and restart Docker:

```bash
sudo apt update
sudo apt install -y nvidia-docker2
sudo systemctl restart docker
```

Run the check again. If `nvidia` is still missing, set the contents of `/etc/docker/daemon.json` to:

```json
{
    "runtimes": {
        "nvidia": {
            "path": "nvidia-container-runtime",
            "runtimeArgs": []
        }
    }
}
```

then run `sudo systemctl restart docker`.

### 4. Clone the project

```bash
git clone https://github.com/YOUR-USERNAME/yolo-project.git ~/yolo-project
cd ~/yolo-project
```

### 5. Download the face model

Open the [yolo-face releases page](https://github.com/akanametov/yolo-face/releases), right-click `yolov11n-face.pt` under **Assets**, choose **Copy Link**, then:

```bash
cd ~/yolo-project
wget PASTE-LINK-HERE
ls -lh yolov11n-face.pt
```

The file should be about 5 MB. If it's only a few KB, you downloaded a web page; copy the link again from the **Assets** list.

Larger models (`s`, `m`, `l`) are more accurate but slower. If you use one, change `FACE_MODEL` at the top of both scripts to match. Stick to the `yolov11` and older models: the JetPack 4 Docker image may not support the newer `yolo26` models.

### 6. Add known people

Create a `known_faces/` folder with one clear, front-facing photo per person. The file name becomes the name shown on screen:

```
known_faces/
├── alice.jpg
└── bob.png
```

### 7. Check the webcam

Plug in the webcam and run:

```bash
ls /dev/video*
```

You should see `/dev/video0`. If not, see [Troubleshooting](#troubleshooting).

### 8. Create the container (first time only)

```bash
xhost +local:
sudo docker pull ultralytics/ultralytics:latest-jetson-jetpack4
```

Then type the following as **one line**:

```bash
sudo docker run -it --ipc=host --network host --runtime=nvidia --device /dev/video0 -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix -v ~/yolo-project:/app -w /app --name faceid ultralytics/ultralytics:latest-jetson-jetpack4
```

| Part | What it does |
|---|---|
| `xhost +local:` | Allows the container to open windows on the screen |
| `--network host` | Shares the Nano's network connection (avoids a network error on some Nano kernels) |
| `--runtime=nvidia` | Gives the container access to the GPU |
| `--device /dev/video0` | Gives the container access to the webcam |
| `-e DISPLAY=...` / `-v /tmp/.X11-unix...` | Lets the live video window appear |
| `-v ~/yolo-project:/app` | Makes the project folder available inside the container as `/app` |
| `-w /app` | Starts inside the project folder |
| `--name faceid` | Names the container so it can be restarted later |

When it works, the prompt changes to something like `root@<hostname>:/app#`, meaning you're inside the container. The project folder stays in sync: files changed in `~/yolo-project` appear in `/app`, and the reverse.

### 9. Install face_recognition (inside the container, first time only)

```bash
apt-get update && apt-get install -y cmake build-essential
pip install face_recognition
```

This compiles `dlib` and can take an hour or more on the Nano. It only needs to be done once, because the installed packages stay in the `faceid` container. If you get an error about `pkg_resources`, run `pip install "setuptools<81"` and try again.

## Usage

### Starting the container again later

```bash
xhost +local:
sudo docker start -ai faceid
```

Use this instead of `docker run`. Running `docker run` again creates a new container without `face_recognition` installed.

Type `exit` to leave the container.

### Live webcam

Inside the container:

```bash
python identify_camera.py
```

A window shows the live video with boxes and names. Click the window and press **q** to quit.

### Single photo

Put the photo in `~/yolo-project`, then inside the container:

```bash
python identify.py group_photo.jpg
```

The script prints who it found and saves the labeled image as `result.jpg`.

## Tuning

These settings are at the top of each script.

| Setting | Script | What to change |
|---|---|---|
| `TOLERANCE` | both | Mixes people up → lower it (e.g. `0.45`). Misses known people → raise it (up to `0.6`). |
| `EVERY_N_FRAMES` | camera | Video is choppy → raise it (e.g. `10`). Names lag behind movement → lower it (e.g. `3`). |
| `CAMERA` | camera | Wrong camera opens → change `0` to `1`. |
| `FACE_MODEL` | both | Set this to match the model file name if you use a larger model. |

## Troubleshooting

**`df -h /` shows about 14G instead of the SD card size**

The Nano is booting from its built-in eMMC storage, not the SD card. Some kits ship with the production Jetson Nano module, which has 16 GB of eMMC and boots from it first. Options:

- Use a module without eMMC (the standard Developer Kit module boots from the SD card), or
- Configure the system to use the SD card as its root filesystem before installing anything. Follow Yahboom's instructions for your kit (look for "boot from SD card" or "expand to SD card"), or NVIDIA's instructions for moving the root filesystem to the SD card.

Do not install Docker images to the eMMC: they will fill it.

**The Nano boot-loops after installing software**

Usually the system storage filled up. Re-flash the SD card, then follow [step 1](#1-flash-the-os-and-check-storage) to confirm the system is running from the SD card before installing anything.

**`docker: invalid reference format`**

The `docker run` command was split incorrectly. Type it as one line with no `\` characters.

**`Unknown runtime specified nvidia`**

Docker isn't set up for the GPU. Follow [step 3](#3-set-up-docker-for-the-gpu).

**`failed to create endpoint ... operation not supported`**

Add `--network host` to the `docker run` command (already included in step 8). If it still fails, run `sudo reboot` and try again.

**`Conflict. The container name "/faceid" is already in use`**

A previous attempt left a container behind. Remove it with `sudo docker rm faceid` and run step 8 again. You will need to repeat step 9 as well.

**`/dev/video0` doesn't exist**

1. Check that the camera is detected: `lsusb`
2. Load the webcam driver: `sudo modprobe uvcvideo`
3. Unplug and replug the webcam, then run `ls /dev/video*` again.
4. If it's still missing, check `sudo dmesg | grep -i -E "uvc|video|usb" | tail -20` for errors.

**"Could not open the webcam" inside the container**

The container was created before the webcam was connected, or the camera is on a different device number. Check `ls /dev/video*` on the Nano. If the number changed, remove the container with `sudo docker rm faceid` and repeat steps 8 and 9 with the right device.

**The video window doesn't appear**

Run `xhost +local:` on the Nano (outside the container) before starting the container.

## Project structure

```
yolo-project/
├── identify.py           # identify people in a single photo
├── identify_camera.py    # identify people live from the webcam
├── requirements.txt      # Python packages from the original LattePanda setup (not used on the Jetson)
├── README.md
├── .gitignore
├── yolov11n-face.pt      # face model (download, not in Git)
└── known_faces/          # photos of known people (not in Git)
```

`known_faces/`, `*.pt` and `result.jpg` are listed in `.gitignore` so they aren't uploaded.

## Project history

1. **LattePanda (Debian):** first version, using a Python virtual environment. Live webcam recognition had too much latency.
2. **First Yahboom Jetson Nano:** moved for GPU acceleration, with Docker solving the Python version problem. The system was running from the module's built-in storage instead of the SD card; installing the Docker image filled it, and the Nano boot-looped on restart.
3. **Second Yahboom Jetson Nano:** current setup, still using Yahboom's OS, with a storage check added as the first setup step.

## Privacy and licensing

- Only add people to `known_faces/` who have agreed to it. Some places, including Illinois, Texas and the EU, regulate collecting face data.
- The YOLO face models were trained on the WIDER FACE dataset, which is published for non-commercial research use. Check the licenses of Ultralytics, yolo-face and the dataset before using this commercially.
