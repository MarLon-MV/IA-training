"""Saves the photo the board is seeing, to compare it with the training photos.

Upload the camera program, close the serial monitor and run, from the project folder:
    uv run --with pyserial --with pillow python board/view_photo.py
"""
import serial
import serial.tools.list_ports
from PIL import Image

port = next((p.device for p in serial.tools.list_ports.comports() if p.vid == 0x2341), None)
if port is None:
    raise SystemExit("No Arduino found. Is it connected?")

with serial.Serial(port, 115200, timeout=15) as board:
    board.write(b"p")
    while True:
        line = board.readline()
        if not line:
            raise SystemExit("No answer. Is the camera program on the board?")
        if line.strip() == b"PHOTO":
            break
    pixels = board.read(160 * 120 * 3)

if len(pixels) != 160 * 120 * 3:
    raise SystemExit("The photo arrived incomplete. Try again.")
Image.frombytes("RGB", (160, 120), pixels).save("board_photo.png")
print("Saved board_photo.png")
