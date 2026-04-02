#!/usr/bin/env bash
set -euo pipefail
echo ""
echo " +==========================================+"
echo " |       GestureCamera  v2.2                |"
echo " +==========================================+"
echo ""

if ! command -v python3 &>/dev/null; then
    echo "[ERROR] Python 3 not found. Install from https://python.org"; exit 1
fi

if [[ "${OSTYPE:-}" == "linux-gnu"* ]]; then
    echo "[INFO] Linux virtual camera setup (run once if needed):"
    echo "       sudo apt install v4l2loopback-dkms"
    echo "       sudo modprobe v4l2loopback devices=1 video_nr=10 card_label='VirtualCam' exclusive_caps=1"
    echo ""
fi

echo "[INFO] Checking dependencies..."
pip3 install -q opencv-python mediapipe numpy pyvirtualcam 2>/dev/null || true

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$DIR/images"

echo "[INFO] Starting GestureCamera..."
echo "       S = Settings   Q = Quit"
echo ""
python3 "$DIR/gesture_camera.py"
