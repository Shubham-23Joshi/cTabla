# cTabla (Camera based Tabla Player)

A virtual instrument that lets you play the Tabla with the power of computer vision via a simple camera. Make sounds by tapping on hand-drawn circles on a piece of paper. It uses your webcam, OpenCV for shape detection, and Google's MediaPipe for robust 3D finger tracking to trigger high-quality audio.

## Features
* **Dual Drum Support:** Independently tracks the Bayan (Left) and Dayan (Right) drums.
* **Smart Zone Detection:** Maps distinct sounds to the Kinar (edge), Maidan (middle ring), and Syahi (center) using perspective-agnostic ellipse detection.
* **Occlusion Handling:** Automatically pauses ring-scanning when hands enter the frame to prevent tracking glitches.
* **Simultaneous Playback:** Triggers mixed sounds (like playing a "Dha") with zero latency using Pygame's audio mixer.

## Prerequisites
You need Python 3.x installed. The project relies on a specific stable legacy build of MediaPipe to ensure compatibility with newer Python versions (like 3.12).

Install the required libraries:
```bash
pip install opencv-python numpy pygame mediapipe==0.10.14