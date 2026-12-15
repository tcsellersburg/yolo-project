# Facial Recognition Project (yolo-project)

Identifies known people in a photo or live from a webcam. [YOLO](https://github.com/ultralytics/ultralytics) finds the faces, and [face_recognition](https://github.com/ageitgey/face_recognition) matches each one against photos of people you've added.

Each recognized person gets a **green** box with their name. Everyone else gets a **red** box labeled "Unknown".

## Hardware

- Yahboom Jetson Nano kit (NVIDIA Jetson Nano, B01 carrier board)
- Seagate 1 TB external USB hard drive, named **docker-storage** (holds the home folder, the project and all Docker data)
- USB webcam (tested with a Veiluera 1080p HD webcam)
- *Planned:* Arducam Time of Flight (ToF) camera, SKU B0410, for depth sensing (see [Adding the Arducam ToF camera](#adding-the-arducam-tof-camera-planned))
- microSD card, 32 GB or larger (holds only the operating system)
- 5V 4A barrel-jack power supply (needed to power the Nano, webcam and hard drive together; micro-USB power can brown out under load). A powered USB hub for the hard drive also works.

## Operating system

This project uses **Yahboom's Jetson Nano OS image**, from the download materials that come with the Yahboom kit. It is built on NVIDIA's JetPack 4 (Ubuntu 18.04). Flash it following Yahboom's instructions for your kit.

The Jetson Nano only supports JetPack 4. Later JetPack versions are for newer Jetson boards.

> Yahboom's image may set the system language to Chinese, so some command output (such as dates) can appear in Chinese. This doesn't affect the project.

## Why Docker?

JetPack 4 comes with Python 3.6. Ultralytics needs Python 3.8 or newer, and NVIDIA only provides GPU-enabled PyTorch for Python 3.6. Installing a newer Python yourself loses GPU support.

Ultralytics' official JetPack 4 Docker image solves this. It runs a newer Python with GPU-enabled PyTorch inside a container, without changing the Nano's own system.

> Do not replace or upgrade the Nano's system `python3`; the operating system depends on it.

## Why an external hard drive?

The Docker image and container take up several GB. On the first Nano they filled the system storage and the Nano boot-looped. In this setup, the system storage holds only the operating system. **Everything else lives on the docker-storage drive:** the whole home folder (`/home`, including Downloads, Documents, settings and the project folder) and all Docker images and containers.

## Setup

All commands run on the Nano's own terminal (not inside the container) unless a step says otherwise.

### 1. Flash the OS and check system storage

Flash Yahboom's image and complete the first-boot setup. Then check how much space the system has:

```bash
df -h /
```

Note the **Size** and **Avail** columns. This storage only needs to hold the operating system, but keep at least 2–3 GB free. Check it again any time with `df -h /`.

### 2. Check the JetPack version

```bash
cat /etc/nv_tegra_release
```

The output should start with `R32` (JetPack 4).

### 3. Set up the docker-storage drive

#### 3a. Find the drive

Plug the drive into a USB port on the Nano and run:

```bash
lsblk
```

Look for a disk of about **930G**, usually `sda`, with a partition `sda1`. The commands below use `/dev/sda1`; change it if yours is different.

> Make sure you have the right disk. The next step erases it.

#### 3b. Format it for Linux (erases the drive)

New Seagate drives usually come formatted as exFAT or NTFS, which Docker can't store its data on. Copy anything you need off the drive first, then:

```bash
sudo umount /dev/sda1
sudo mkfs.ext4 -L docker-storage /dev/sda1
```

`umount` may say the drive isn't mounted; that's fine. `-L docker-storage` names the drive **docker-storage**. It appears at `/mnt/docker-storage` once mounted in the next step.

#### 3c. Mount it automatically at startup

Create the folder the drive will appear in, and get the drive's ID:

```bash
sudo mkdir -p /mnt/docker-storage
sudo blkid /dev/sda1
```

Copy the `UUID="..."` value (without the quotes). Open the startup mount list:

```bash
sudo nano /etc/fstab
```

Add this line at the bottom, with your UUID:

```
UUID=PASTE-UUID-HERE  /mnt/docker-storage  ext4  defaults,nofail,x-systemd.device-timeout=60s  0  0
```

Save with **Ctrl+O** and **Enter**, exit with **Ctrl+X**. Then mount it and let your user write to it:

```bash
sudo mount -a
sudo chown jetson:jetson /mnt/docker-storage
df -h /mnt/docker-storage
```

`df` should show about 916G. Reboot once (`sudo reboot`) and run `df -h /mnt/docker-storage` again to confirm the drive mounts by itself.

| Part of the fstab line | What it does |
|---|---|
| `UUID=...` | Identifies the drive, even if it's plugged into a different port |
| `/mnt/docker-storage` | Where the drive appears |
| `ext4` | The format from step 3b |
| `defaults,nofail` | `nofail` lets the Nano still boot if the drive is unplugged, instead of hanging |
| `x-systemd.device-timeout=60s` | Waits up to 60 seconds for the USB drive to appear at startup |
| `0 0` | Turns off the startup disk check. It must be `0 0`: see the note below |

> **Why `0 0` and not `0 2`:** if the drive was formatted on a newer Linux computer, the Nano's older disk checker doesn't recognize some of its features (the startup log shows `has unsupported feature(s): FEATURE_C12`). It then refuses to check the drive, and the Nano skips mounting it. Turning off the startup check avoids this. The drive itself is fine.

Check the file for typos (warnings about `/dev/root` are normal and can be ignored):

```bash
sudo findmnt --verify
```

You want **0 parse errors** and **0 errors**.

#### 3d. Move the home folder onto the drive

This puts `/home` (your Downloads, Documents, desktop settings and everything else in your home folder) on the docker-storage drive. Copy it over:

```bash
sudo mkdir -p /mnt/docker-storage/home
sudo rsync -aXS /home/ /mnt/docker-storage/home/
```

Then tell the system to use the drive's copy as `/home` at startup. Open the startup mount list again:

```bash
sudo nano /etc/fstab
```

Add this line **below** the docker-storage line from step 3c:

```
/mnt/docker-storage/home  /home  none  bind,nofail,x-systemd.requires-mounts-for=/mnt/docker-storage  0  0
```

Save, exit and reboot:

```bash
sudo reboot
```

After logging back in, check that `/home` is on the drive:

```bash
df -h /home
```

It should show about 916G. Your files and desktop should look the same as before.

| Part of the line | What it does |
|---|---|
| `/mnt/docker-storage/home  /home` | Shows the drive's home folder at `/home` |
| `bind` | Makes one folder appear at a second location |
| `nofail` | Lets the Nano still boot if the drive is missing |
| `x-systemd.requires-mounts-for=/mnt/docker-storage` | Waits for the docker-storage drive to mount first |

> If the drive is ever missing at startup, the Nano falls back to the old home folder on the system storage. You can still log in, but your files will look like they're gone. They aren't; plug the drive in and reboot.

#### 3e. Free up the old home folder (optional)

The old copy of `/home` is still on the system storage, hidden underneath the drive's copy. To free that space, view it through a second location and delete large folders you no longer need there, such as Downloads:

```bash
sudo mkdir -p /mnt/system
sudo mount --bind / /mnt/system
du -sh /mnt/system/home/jetson/*
```

`du` lists the size of each folder in the old copy. Delete only large folders, for example:

```bash
sudo rm -rf /mnt/system/home/jetson/Downloads/*
```

Leave the old home folder itself in place, so the Nano can still log in if the drive is ever missing. When finished:

```bash
sudo umount /mnt/system
df -h /
```

> Double-check every `rm -rf` path starts with `/mnt/system/home/`. Deleting anything else under `/mnt/system` deletes it from the operating system.

### 4. Set up Docker (GPU and storage on the docker-storage drive)

Docker comes with JetPack. It needs two changes: access to the GPU through the `nvidia` runtime, and storing its data on the docker-storage drive instead of the system storage.

Install NVIDIA's Docker add-on and stop Docker:

```bash
sudo apt update
sudo apt install -y nvidia-docker2
sudo systemctl stop docker
```

Open Docker's settings file:

```bash
sudo nano /etc/docker/daemon.json
```

Replace everything in it with:

```json
{
    "data-root": "/mnt/docker-storage/docker",
    "runtimes": {
        "nvidia": {
            "path": "nvidia-container-runtime",
            "runtimeArgs": []
        }
    }
}
```

`data-root` tells Docker to keep its images and containers on the docker-storage drive.

Next, make Docker wait for the drive. Without this, if the drive isn't mounted, Docker would write to the empty `/mnt/docker-storage` folder on the system storage and fill it up. Run:

```bash
sudo systemctl edit docker
```

This opens an empty file. Add these two lines, then save and exit:

```
[Unit]
RequiresMountsFor=/mnt/docker-storage
```

Start Docker and check both settings:

```bash
sudo systemctl daemon-reload
sudo systemctl start docker
sudo docker info | grep -i -E "runtime|root dir"
```

You should see `nvidia` in the runtimes list and `Docker Root Dir: /mnt/docker-storage/docker`.

### 5. Install Docker Compose

Docker Compose runs the project from two files in the project folder (`Dockerfile` and `docker-compose.yml`), instead of a long `docker run` command. The version in Ubuntu 18.04's package list is too old, so download the current one:

```bash
sudo wget -O /usr/local/bin/docker-compose https://github.com/docker/compose/releases/latest/download/docker-compose-linux-aarch64
sudo chmod +x /usr/local/bin/docker-compose
docker-compose version
```

The address must say `releases` (with an "s"); a typo gives `404 Not Found`.

### 6. Clone the project

```bash
cd ~
git clone https://github.com/tcsellersberg/yolo-project.git
cd ~/yolo-project
ls -a
df -h ~/yolo-project
```

`ls -a` should show `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `identify.py`, `identify_camera.py` and `README.md`. Because the home folder is on the docker-storage drive (step 3d), `df` should show `/dev/sda1` at about 916G.

### 7. Download the face model

Open the [yolo-face releases page](https://github.com/akanametov/yolo-face/releases), right-click `yolov11n-face.pt` under **Assets**, choose **Copy Link**, then:

```bash
cd ~/yolo-project
wget PASTE-LINK-HERE
ls -lh yolov11n-face.pt
```

The file should be about 5 MB. If it's only a few KB, you downloaded a web page; copy the link again from the **Assets** list.

Stick to the `yolov11` and older models: the JetPack 4 Docker image may not support the newer `yolo26` models.

### 8. Check the webcam

Plug in the webcam and run:

```bash
ls /dev/video*
```

You should see `/dev/video0`. If not, see [Troubleshooting](#troubleshooting).

### 9. Build the image (first time only)

```bash
cd ~/yolo-project
sudo docker-compose build
```

This downloads Ultralytics' JetPack 4 image (several GB, onto the docker-storage drive) and adds what the project needs, following the recipe in `Dockerfile`. The first build takes **an hour or more**, mostly compiling `dlib` for face_recognition. Leave the terminal open until it ends with `Image faceid-image Built`.

Later builds, for example after editing the `Dockerfile`, reuse the finished steps ("Using cache") and only take minutes.

What the project's Docker files do:

| File | Purpose |
|---|---|
| `Dockerfile` | The recipe for the `faceid-image` image: Ultralytics' Jetson image, plus face_recognition, display libraries, and the normal (non-"headless") OpenCV so the video window can open |
| `docker-compose.yml` | How to run it: GPU access, the webcam, the screen, the project folder (mounted as `/app`), and the command `python3 identify_camera.py` |
| `.dockerignore` | Keeps photos, model files and Git history out of the image |

> Inside this container, always use **`python3`**. Plain `python` is Python 2 and fails with errors such as `No module named pathlib`.

### 10. Add known people

Each person needs at least one clear, front-facing photo in `~/yolo-project/known_faces/`. The file name becomes the name shown on screen. The quickest way is to take the photo with the webcam (stop the program first, because only one program can use the camera at a time).

Have the person face the webcam in good light, then run as **one line**, replacing `alex` with their name:

```bash
sudo docker-compose run --rm faceid python3 -c "import cv2; c=cv2.VideoCapture(0); [c.read() for _ in range(15)]; ok,f=c.read(); print('captured' if ok else 'FAILED'); cv2.imwrite('known_faces/alex.jpg', f)"
```

It should print `captured`. The first 15 frames are skipped so the camera can adjust its brightness. Then fix the file's owner (the container creates it as the administrator) and check it:

```bash
sudo chown jetson:jetson known_faces/*
ls -l known_faces
```

Tips:

- Use one word, or an underscore, for names (`alex` or `alex_smith`).
- **Several photos per person improve accuracy.** Name extras `alex_2.jpg`, `alex_3.jpg`, and so on (different angles and lighting help). Everything before the `_2` is treated as the same person.
- To use a photo from another computer instead, copy it over from that computer's terminal: `scp "PATH-TO-PHOTO" jetson@NANO-IP-ADDRESS:~/yolo-project/known_faces/alex.jpg`
- Photos must be `.jpg`, `.jpeg` or `.png`.
- The program saves each person's face measurements in `known_faces/encodings_cache.npz` so later starts are faster. It updates automatically when photos are added or changed.

### 11. Run it

The video window opens on the **monitor connected to the Nano**. Someone must be logged in to the Nano's desktop.

```bash
cd ~/yolo-project
xhost +local:
sudo docker-compose up
```

If you're connected remotely (for example over SSH from a laptop), the terminal has no screen of its own, so point it at the Nano's screen. Note `DISPLAY` must be in capitals:

```bash
DISPLAY=:0 xhost +local:
```

To make this permanent for remote sessions, run once: `echo 'export DISPLAY=:0' >> ~/.bashrc`, then `source ~/.bashrc`.

When it starts, the terminal shows:

```
YOLO running on: GPU | model: yolov11n-face.engine
Known people: alex, kayla
Camera: 640x480 at 30 FPS (reported)
```

Startup takes about 30–60 seconds on the Nano (loading libraries and warming up the GPU).

### 12. Speed up detection with TensorRT (recommended)

TensorRT is NVIDIA's optimized model format for the Jetson. Converting the face model makes face detection much faster:

```bash
cd ~/yolo-project
sudo docker-compose run --rm faceid yolo export model=yolov11n-face.pt format=engine half=True imgsz=416 device=0
sudo chown jetson:jetson yolov11n-face.engine
ls -lh yolov11n-face.engine
```

The export takes about 5–15 minutes and creates `yolov11n-face.engine` (about 10 MB). A warning that `half` is deprecated is harmless. The script uses the `.engine` file automatically when it exists, and falls back to the `.pt` model otherwise.

- The `imgsz=416` must match `YOLO_IMG_SIZE` in `identify_camera.py`. If you change that setting, export again with the new size.
- The engine is built for this specific Nano and is not uploaded to GitHub (`*.engine` is in `.gitignore`). On a new Nano, run the export again.

### 13. Final check

Confirm the system storage still has plenty of free space, and the docker-storage drive is holding the data:

```bash
df -h / /home /mnt/docker-storage
```

`/` should be the small system storage; `/home` and `/mnt/docker-storage` should both show the docker-storage drive (about 916G).

## Usage

### Starting and stopping

```bash
cd ~/yolo-project
xhost +local:              # or DISPLAY=:0 xhost +local: when connected remotely
sudo docker-compose up
```

To stop, press **q** in the video window on the Nano's screen, or **Ctrl+C** in the terminal. The terminal then prints why it stopped (for example `Stopped: q pressed`). Afterwards you can run `sudo docker-compose down` to remove the stopped container.

Always run `docker-compose` from inside `~/yolo-project`, or it reports `no configuration file provided`. From anywhere else, use `sudo docker-compose -f ~/yolo-project/docker-compose.yml up`.

### What the video shows

| Box | Meaning |
|---|---|
| Yellow, "Checking..." | A face was found and is being identified |
| Green, with name | A known person |
| Red, "Unknown" | A face that doesn't match anyone in `known_faces` closely enough |

The top-left corner shows `Video XX | Detect YY FPS | ID ZZ ms`:

- **Video**: real frames per second from the webcam (at most 30)
- **Detect**: how many times per second faces are searched for
- **ID**: how long identifying a face takes, in milliseconds

### Single photo

Put the photo in `~/yolo-project`, then:

```bash
sudo docker-compose run --rm faceid python3 identify.py group_photo.jpg
```

The script prints who it found and saves the labeled image as `result.jpg`.

### Opening a shell inside the container

```bash
sudo docker-compose run --rm faceid bash
```

Type `exit` to leave.

### Full-power mode (after each reboot)

```bash
sudo nvpmodel -q          # should say MAXN (mode 0)
sudo nvpmodel -m 0        # switch to full power if not
sudo jetson_clocks        # lock clocks at top speed; resets on reboot
```

Full power needs the 5V 4A barrel-jack supply. Make sure the fan is running.

### Saving changes to GitHub

Run `git pull` before editing, and push straight after, so the Nano and GitHub don't drift apart:

```bash
git add FILE-NAME
git commit -m "Describe the change"
git push
```

## How the live script works

`identify_camera.py` splits the work so the video never waits:

1. **Camera thread:** reads the webcam in the background and keeps only the newest frame, so old frames can't pile up and add delay.
2. **Detection thread:** finds faces with YOLO on the GPU, up to `MAX_DETECT_FPS` times per second, and tracks each face so its name follows the person as they move.
3. **Identification process:** works out who each face is with face_recognition, in a separate process so it can't slow down detection. New faces are checked immediately; known ones are rechecked every `RECOGNIZE_EVERY_S` seconds. Only the face area is sent, not the whole picture.
4. **Main loop:** shows each new camera frame with the latest boxes and names.

## Tuning

These settings are at the top of `identify_camera.py`. After changing one, restart with `sudo docker-compose up`.

| Setting | Default | What it does |
|---|---|---|
| `TOLERANCE` | `0.45` | How close a face must be to a known person to match. Lower = stricter. Raise (up to `0.6`) if known people show as Unknown. |
| `MIN_MARGIN` | `0.06` | The closest person must beat the next-closest person by at least this much, otherwise the face shows as Unknown instead of guessing. Raise it if two people get mixed up. |
| `DEBUG_DISTANCES` | `False` | `True` prints each face's distance to every known person in the terminal, to help tune the two settings above. |
| `MAX_DETECT_FPS` | `25` | Cap on face detection speed. Lower it if the video stutters; raise it if boxes trail behind moving people. |
| `RECOGNIZE_EVERY_S` | `1.0` | How often known faces are re-identified, in seconds. New faces are always checked at once. |
| `YOLO_IMG_SIZE` | `416` | YOLO's internal image size. `320` is faster but misses smaller or farther faces. Must match the TensorRT export size. |
| `FRAME_WIDTH` / `FRAME_HEIGHT` | `640` / `480` | Webcam resolution. Smaller is faster. |
| `CAMERA` | `0` | Webcam device number. Change to `1` if the wrong camera opens. |
| `SHOW_STATS` | `True` | Show the speed readout in the corner. |

## Adding the Arducam ToF camera (planned)

> **Status: planned, not yet tested.** This section is a working plan. Update it with the exact commands and results as each step is completed.

### Goal

The webcam keeps doing identification. The Arducam ToF (Time of Flight) camera adds depth: it measures how far away each point in front of it is, using its own 940 nm infrared light. It does **not** identify people. Its color-free 240×180 images are too small and too different from normal photos for face recognition.

It will be used for three things:

| Feature | How it works | Result |
|---|---|---|
| **Ignore the background** | Read the ToF distance at each face the webcam finds | Faces farther than a set distance (e.g. 1.5 m) are skipped |
| **Spoof check** | A real face has depth (the nose is closer than the cheeks); a photo or phone screen is flat | Flat faces get an orange "Possible spoof" box and are never shown as a match |
| **Detect people in the dark** | The ToF has its own light, so it still sees a person-sized object in range when the webcam can't | Reports "Person detected, can't identify" |

Planned box colors:

| Situation | Box |
|---|---|
| Known face, real, in range | Green, with name |
| Unknown face, real, in range | Red, "Unknown" |
| Flat face (photo/screen) | Orange, "Possible spoof" |
| Beyond the distance limit | No box |
| Dark, person in range | Message on screen: "Person detected, can't identify" |

Limits to expect: the spoof check only works within about 1–1.5 m because of the low resolution, and it stops simple photo or screen tricks, not masks.

### T1. Check the JetPack version

Arducam's Jetson software needs **JetPack 4.6.1 or later**. Check:

```bash
cat /etc/nv_tegra_release
```

The first line should read `R32 (release), REVISION: 7.1` or higher (R32.7.1 = JetPack 4.6.1). If it's lower, the Yahboom image may need updating first. Arducam also recommends a fresh install, so expect possible conflicts on a system that already has other camera drivers.

**Result:** R32.7.3 (JetPack 4.6.3) — meets the requirement. Arducam's install script downloads a driver for the exact system version; if it reports that R32.7.3 is unsupported, stop and investigate before continuing.

### T2. Connect the camera

1. Stop the program (`sudo docker-compose down`), run `sudo shutdown now`, then **unplug the Nano's power** before connecting anything.
2. Lift the plastic catch on the Nano's MIPI CSI camera connector, insert the ribbon cable fully, and push the catch back down to lock it.
3. Connect the camera's 2-pin power cable to the Nano's 40-pin header: **red to 5V** (pin 2 or 4) and **black to GND** (pin 6). Check the Yahboom pinout diagram before connecting.
4. Mount the ToF camera **right next to the webcam, pointing the same direction**, as close together as possible.

Power: the Nano now powers the webcam, the hard drive and the ToF camera. Use the 5V 4A barrel-jack supply.

### T3. Install Arducam's driver and SDK (on the Nano, not in the container)

Before installing, note the current camera devices:

```bash
ls /dev/video*
```

Then:

```bash
cd ~
git clone https://github.com/ArduCAM/Arducam_tof_camera.git
cd Arducam_tof_camera
./Install_dependencies_jetson.sh
```

Answer `y` when it asks to reboot. After rebooting:

```bash
cd ~/Arducam_tof_camera
./compile.sh
```

### T4. Test the ToF camera

Run Arducam's example from the **Quick start** section of the [Arducam_tof_camera repository](https://github.com/ArduCAM/Arducam_tof_camera). A live depth preview should appear.

Then check the camera devices again:

```bash
ls /dev/video*
```

Record which device is the ToF camera and which is the webcam. The ToF camera may take `/dev/video0` and move the webcam to `/dev/video1`.

*Record here: exact example command used, and the device numbers.*

### T5. Give the container both cameras

Open `docker-compose.yml` and add the ToF camera under `devices:`, using the device numbers from T4. For example, if the ToF camera took `/dev/video0` and the webcam moved to `/dev/video1`:

```yaml
    devices:
      - /dev/video0:/dev/video0    # ToF camera
      - /dev/video1:/dev/video1    # webcam
```

If the webcam moved to a different device number, change `CAMERA` at the top of `identify_camera.py` to match (for example `CAMERA = 1`). The next `sudo docker-compose up` picks up the change automatically; nothing needs reinstalling.

### T6. Install the ToF Python SDK inside the container

First test the Python instructions from the [Arducam_tof_camera repository](https://github.com/ArduCAM/Arducam_tof_camera) in a temporary shell (`sudo docker-compose run --rm faceid bash`), and confirm Arducam's Python example works there. Changes made in that shell are lost when it closes, so once the commands work, add them to the `Dockerfile` (above `WORKDIR /app`) and run `sudo docker-compose build`.

*Record here: exact install commands that worked inside the container.*

### T7. Calibrate the two cameras

The two cameras see the scene from slightly different positions and with different fields of view (the ToF camera's is 62.8° × 37.9°, probably narrower than the webcam's). Calibration teaches the program which ToF pixel matches which webcam pixel, by pointing both cameras at a few marked points.

Faces near the edges of the webcam image may be outside the ToF camera's view. Those faces will have no depth reading.

*To do: calibration script.*

### T8. Code changes (to do)

New settings planned for the top of `identify_camera.py`:

| Setting | Purpose | Starting value |
|---|---|---|
| `MAX_DISTANCE_M` | Ignore faces farther than this | `1.5` |
| `MIN_FACE_DEPTH_CM` | Minimum depth variation across a face to count as real | `2` (to be tuned) |
| `DARK_THRESHOLD` | Webcam brightness below which dark mode turns on | to be tuned |
| `TOF_CAMERA` | ToF device | from T4 |

Order to build and test:

1. Read ToF depth alongside webcam frames
2. Distance limit (`MAX_DISTANCE_M`)
3. Spoof check (`MIN_FACE_DEPTH_CM`)
4. Dark detection (`DARK_THRESHOLD`)

### Progress checklist

- [x] T1. JetPack version checked (R32.7.3 / JetPack 4.6.3)
- [ ] T2. Camera connected and mounted
- [ ] T3. Driver and SDK installed on the Nano
- [ ] T4. Arducam example works; device numbers recorded
- [ ] T5. Both cameras added to `docker-compose.yml`
- [ ] T6. ToF Python SDK works inside the container
- [ ] T7. Cameras calibrated
- [ ] T8. Distance limit, spoof check and dark detection added and tuned

## Moving an existing setup onto the drive

If Docker and the project are already installed on the system storage, move them instead of starting over:

1. Set up the drive and move the home folder (steps [3a–3d](#3-set-up-the-docker-storage-drive)). The project folder in `~/yolo-project` moves along with the home folder.
2. Move Docker's data:

```bash
sudo systemctl stop docker
sudo rsync -aP /var/lib/docker/ /mnt/docker-storage/docker/
```

3. Edit `/etc/docker/daemon.json` and run `sudo systemctl edit docker` as in [step 4](#4-set-up-docker-gpu-and-storage-on-the-docker-storage-drive), then:

```bash
sudo systemctl daemon-reload
sudo systemctl start docker
sudo docker info | grep -i "root dir"
```

Images move along with Docker's data, so nothing needs rebuilding. Test with `cd ~/yolo-project` and `sudo docker-compose up`. Once everything works, free up the system storage (and optionally the old home folder, [step 3e](#3e-free-up-the-old-home-folder-optional)):

```bash
sudo rm -rf /var/lib/docker
df -h /
```

## Troubleshooting

**Docker won't start, or `docker start` says it can't connect**

The docker-storage drive probably isn't mounted, and Docker is waiting for it (by design, so it doesn't fill the system storage). Check with `df -h /mnt/docker-storage`. If it shows the system storage instead of about 916G, plug the drive in and run `sudo mount -a`, then `sudo systemctl start docker`.

**My files, desktop or project folder seem to be missing**

The docker-storage drive didn't mount at startup, so the Nano is using the old home folder on the system storage. Nothing is lost. Check with `df -h /home`: if it doesn't show about 916G, plug the drive in and reboot.

**The drive or `/home` doesn't mount at startup, but `sudo mount -a` works**

Check the startup log:

```bash
journalctl -b | grep -i -E "sda|docker-storage|home.mount" | tail -30
```

- **`has unsupported feature(s): FEATURE_C12`** followed by `Dependency failed for /mnt/docker-storage`: the startup disk check is failing. Make sure the drive line in `/etc/fstab` ends in `0 0`, not `0 2` (see [step 3c](#3c-mount-it-automatically-at-startup)).
- Also check the options are spelled exactly `x-systemd.device-timeout=60s` (with the hyphen after `x`) and have no spaces between commas.

**`df -h /mnt/docker-storage` doesn't show the drive after a reboot**

Check the line added to `/etc/fstab` in [step 3c](#3c-mount-it-automatically-at-startup): the UUID must match `sudo blkid /dev/sda1` exactly. Test it with `sudo mount -a`; any error message points to the problem.

**The Nano or the drive disconnects under load**

Not enough power for the Nano, webcam and drive together. Use the 5V 4A barrel-jack power supply, or plug the drive into a powered USB hub.

**The Nano boot-loops after installing software**

Usually the system storage filled up. Re-flash the SD card and follow the setup from step 1. Check `df -h /` and `sudo docker info | grep -i "root dir"` to make sure Docker is using the docker-storage drive.

**`Unknown runtime specified nvidia`**

Docker isn't set up for the GPU. Follow [step 4](#4-set-up-docker-gpu-and-storage-on-the-docker-storage-drive).

**`failed to create endpoint ... operation not supported`**

The Nano's kernel doesn't support Docker's normal networking. `docker-compose.yml` already uses `network_mode: host` to avoid this. If it still appears, run `sudo reboot` and try again.

**`Conflict. The container name "/faceid" is already in use`**

An old container (for example from a `docker run` command) has the same name. Remove it with `sudo docker rm faceid`, then run `sudo docker-compose up` again.

**`no configuration file provided: not found`**

You're not in the project folder. Run `cd ~/yolo-project` first.

**`xhost: unable to open display ""`**

You're connected remotely, so the terminal has no screen. Use `DISPLAY=:0 xhost +local:` (`DISPLAY` must be in capitals). If it then says `unable to open display ":0"`, nobody is logged in to the Nano's desktop; log in on the Nano's own screen.

**`ImportError: No module named pathlib`**

The script was run with Python 2. Use `python3`, and check the last line of `docker-compose.yml` says `command: python3 identify_camera.py`.

**`The function is not implemented. Rebuild the library with Windows, GTK+ 2.x or Cocoa support`**

OpenCV inside the image is the "headless" version, which can't open windows. The `Dockerfile` replaces it with the normal version; make sure it contains the "Display libraries" and "Replace headless OpenCV" steps, then run `sudo docker-compose build`.

**The program starts, then stops straight away with `exited with code 0`**

Check the end of the output for a `Stopped:` line explaining why. Also check the script is complete: `wc -l identify_camera.py` should show over 300 lines. A shortened copy (for example a hand-typed one) can end early without an error.

**`the attribute 'version' is obsolete`**

Harmless warning from a newer Docker Compose. Delete the `version:` line from the top of `docker-compose.yml` to remove it.

**`git pull` says local changes would be overwritten**

A file was edited on the Nano and on GitHub. Check what changed with `git diff FILE-NAME`. To keep the Nano's version, commit and push it first (`git add`, `git commit`, `git push`), then pull. To discard the Nano's edit, run `git checkout -- FILE-NAME`, then pull.

**A known person shows as Unknown, or two people get mixed up**

Add more photos of each person (`name_2.jpg`, `name_3.jpg`) in good, even light, then tune `TOLERANCE` and `MIN_MARGIN` (see [Tuning](#tuning)). Setting `DEBUG_DISTANCES = True` shows the numbers behind each decision.

**A photo was saved but doesn't appear in `known_faces`**

When working remotely, files saved through the laptop's browser stay on the laptop. Copy them with `scp` (see [step 10](#10-add-known-people)), or capture the photo with the webcam command. Also check `Warning: no face found in ...` in the startup output: that photo needs to be clearer and more front-facing.

**`/dev/video0` doesn't exist**

1. Check that the camera is detected: `lsusb`
2. Load the webcam driver: `sudo modprobe uvcvideo`
3. Unplug and replug the webcam, then run `ls /dev/video*` again.
4. If it's still missing, check `sudo dmesg | grep -i -E "uvc|video|usb" | tail -20` for errors.

**"Could not open the webcam" inside the container**

The webcam isn't plugged in, another program is using it, or it's on a different device number. Check `ls /dev/video*` on the Nano. If the number changed, update the `devices:` line in `docker-compose.yml` and `CAMERA` in `identify_camera.py`. Only one program can use the camera at a time, so stop any other running copy first.

**The video window doesn't appear**

Run `xhost +local:` on the Nano (outside the container) before `sudo docker-compose up`. When connected remotely, use `DISPLAY=:0 xhost +local:`. The window appears on the Nano's own monitor, not the remote computer.

## Project structure

On the docker-storage drive (`/mnt/docker-storage`):

```
/mnt/docker-storage/
├── docker/                           # Docker images and the faceid container
└── home/                             # appears as /home
    └── jetson/                       # your home folder (~)
        └── yolo-project/             # the project (~/yolo-project)
            ├── identify.py           # identify people in a single photo
            ├── identify_camera.py    # identify people live from the webcam
            ├── Dockerfile            # recipe for the faceid-image Docker image
            ├── docker-compose.yml    # how to run it (GPU, webcam, screen, project folder)
            ├── .dockerignore         # keeps photos and models out of the image
            ├── requirements.txt      # Python packages from the original LattePanda setup (not used on the Jetson)
            ├── README.md
            ├── .gitignore
            ├── yolov11n-face.pt      # face model (download, not in Git)
            ├── yolov11n-face.engine  # TensorRT version, built on this Nano (not in Git)
            └── known_faces/          # photos of known people (not in Git)
                └── encodings_cache.npz   # saved face measurements, created automatically
```

`known_faces/`, `*.pt`, `*.engine` and `result.jpg` are listed in `.gitignore` so they aren't uploaded.

## Project history

1. **LattePanda (Debian):** first version, using a Python virtual environment. Live webcam recognition had too much latency.
2. **First Yahboom Jetson Nano:** moved for GPU acceleration, with Docker solving the Python version problem. The system was running from the module's built-in storage instead of the SD card; installing the Docker image filled it, and the Nano boot-looped on restart.
3. **Second Yahboom Jetson Nano:** still using Yahboom's OS.
4. **Seagate 1 TB external drive added:** the whole home folder (including the project) and all Docker data live on the external drive, so the system storage only holds the operating system.
5. **Docker Compose and performance tuning:** current setup. The long `docker run` command was replaced by `Dockerfile` and `docker-compose.yml`. The face model was converted to TensorRT, and the live script was restructured (background camera, detection and identification) to reduce lag. Matching was made stricter, with support for several photos per person.
6. **Arducam ToF camera (planned):** adding depth sensing alongside the webcam to ignore people in the background, catch photo or screen spoofs, and detect people in the dark.

## Privacy and licensing

- Only add people to `known_faces/` who have agreed to it. Some places, including Illinois, Texas and the EU, regulate collecting face data.
- The YOLO face models were trained on the WIDER FACE dataset, which is published for non-commercial research use. Check the licenses of Ultralytics, yolo-face and the dataset before using this commercially.
