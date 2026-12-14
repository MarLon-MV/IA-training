"""
Take photos with the OV7675 camera of the Arduino Tiny ML kit
(Nano 33 BLE Sense running the Edge Impulse firmware) for data collection.

Usage:
    python capture_photos.py            -> uses LABEL below
    python capture_photos.py fist       -> label from the command line

Photos are saved as  <OUTPUT_DIR>/<LABEL>/<LABEL>_001.png, _002.png, ...
Numbering continues where it left off, so nothing gets overwritten.

The window shows a live preview that refreshes about every 3 seconds
(that is the maximum speed of the Edge Impulse firmware).

Keys (click the window first):
    SPACE      save the frame that is on screen right now
    D          delete the last saved photo
    Q / ESC    quit

Requires:  pip install pyserial opencv-python numpy
No Arduino code changes needed: works with the Edge Impulse firmware.
Close the Edge Impulse daemon / Arduino Serial Monitor first (only one
program can use the port).
"""

import base64
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import serial
import serial.tools.list_ports

# ============ SETTINGS (change these) ============
LABEL = "fist"            # class name -> used in folder + file names
OUTPUT_DIR = "data"       # root folder for all photos
PORT = None               # e.g. "COM7"; None = auto-detect the Arduino
WIDTH, HEIGHT = 160, 120  # firmware supports 160x120 or 128x96
SCALE = 4                 # preview window enlargement (photos are saved at native size)
# =================================================

B64_LEN = WIDTH * HEIGHT * 3 * 4 // 3   # length of one base64-encoded RGB frame
WINDOW = "Arduino camera"


def find_port():
    for p in serial.tools.list_ports.comports():
        if p.vid == 0x2341:  # Arduino vendor ID
            return p.device
    sys.exit("No Arduino found. Plug it in or set PORT manually.")


def take_snapshot(ser, timeout=10):
    """Ask the Edge Impulse firmware for one photo, return it as a BGR image."""
    ser.reset_input_buffer()
    ser.write(f"AT+SNAPSHOT={WIDTH},{HEIGHT}\r\n".encode())
    end = time.time() + timeout
    buf = b""
    while time.time() < end:
        buf += ser.read(ser.in_waiting or 1)
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if len(line) == B64_LEN:
                rgb = np.frombuffer(base64.b64decode(line), np.uint8).reshape(HEIGHT, WIDTH, 3)
                ser.read_until(b">")  # wait for the prompt so the board is ready again
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    raise RuntimeError("No photo received. Is the Edge Impulse firmware on the board "
                       "and is the port not used by another program?")


class Preview(threading.Thread):
    """Keeps grabbing photos in the background so the window stays responsive."""

    def __init__(self, ser):
        super().__init__(daemon=True)
        self.ser = ser
        self.frame = None      # latest photo
        self.frame_id = 0      # increases with every new photo
        self.error = None
        self.running = True

    def run(self):
        while self.running:
            try:
                self.frame = take_snapshot(self.ser)
                self.frame_id += 1
            except Exception as e:
                self.error = e
                return


def next_path(folder, label):
    folder.mkdir(parents=True, exist_ok=True)
    i = 1
    while (folder / f"{label}_{i:03d}.png").exists():
        i += 1
    return folder / f"{label}_{i:03d}.png"


def count_photos(folder, label):
    return len(list(folder.glob(f"{label}_*.png")))


def show(img, lines):
    """Show an (enlarged) image with some text lines on top."""
    big = cv2.resize(img, (WIDTH * SCALE, HEIGHT * SCALE), interpolation=cv2.INTER_NEAREST)
    for i, text in enumerate(lines):
        y = 30 + i * 30
        cv2.putText(big, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(big, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imshow(WINDOW, big)


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else LABEL
    folder = Path(OUTPUT_DIR) / label

    port = PORT or find_port()
    print(f"Connecting to {port} ...")
    ser = serial.Serial(port, 115200, timeout=1)
    time.sleep(0.5)
    ser.write(b"b\r\n")  # stop a running snapshot stream + clear the command line
    time.sleep(0.5)
    ser.reset_input_buffer()

    print(f"Label: '{label}'  ->  {folder}/")
    print("SPACE = save photo,  D = delete last,  Q = quit")

    preview = Preview(ser)
    preview.start()
    black = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    last_path = None
    saved_id = 0
    status = "SPACE = save,  D = delete,  Q = quit"

    try:
        while True:
            if preview.error:
                raise preview.error

            if preview.frame is None:
                show(black, ["Starting camera..."])
            else:
                show(preview.frame, [f"{label}: {count_photos(folder, label)} photos", status])

            key = cv2.waitKey(30) & 0xFF

            if key == ord(" ") and preview.frame is not None:
                if preview.frame_id == saved_id:
                    status = "Already saved - wait for new frame"
                else:
                    saved_id = preview.frame_id
                    last_path = next_path(folder, label)
                    cv2.imwrite(str(last_path), preview.frame)
                    status = f"Saved {last_path.name}"
                    print(f"Saved {last_path}")

            elif key == ord("d") and last_path and last_path.exists():
                last_path.unlink()
                status = f"Deleted {last_path.name}"
                print(f"Deleted {last_path}")
                last_path = None

            elif key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        preview.running = False
        preview.join(timeout=5)
        ser.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
