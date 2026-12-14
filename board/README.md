# Board: the gesture model on the Arduino

PlatformIO project for the Arduino Nano 33 BLE Sense. It runs `final_int8.tflite` with TensorFlow
Lite Micro. To use its buttons in VS Code, open this folder (`board/`).

**State:** both programs compile. **Neither has been tested on the board.**

| Path | What it is |
|---|---|
| `platformio.ini` | Configuration of the board and the two programs |
| `export_model.py` | Turns the model and three test photos into C++ headers |
| `src/common/preprocess.h` | Resizes the photo to 64×64 as the training notebook does |
| `src/common/classifier.h` | Runs the model |
| `src/static_test/main.cpp` | Classifies three stored test photos, without camera |
| `src/camera/main.cpp` | Takes photos with the OV7675 and classifies them |
| `src/camera/ov7675.h` | Camera reader taken from a third-party example (see its header) |
| `view_photo.py` | Saves on the computer the photo the board is seeing |

## 1. Export the model

Git does not store the model. After running the two notebooks, run from the **project folder**:

```bash
optimization/.venv/bin/python board/export_model.py
```

It creates `src/common/model_data.h` and `src/common/test_images.h`. Run it again if the model changes.

## 2. Compile

Inside the `board/` folder:

```bash
~/.platformio/penv/bin/pio run -e nano33ble_static
~/.platformio/penv/bin/pio run -e nano33ble_camera
```

`-e` chooses the program. The first time downloads the libraries and takes several minutes.
Compiling changes nothing on the board.

## 3. Upload and read the messages

Connect the board by USB and run, for the test without camera:

```bash
~/.platformio/penv/bin/pio run -e nano33ble_static -t upload
~/.platformio/penv/bin/pio device monitor
```

The program waits until you open the serial monitor. If the upload does not start, press the board's
reset button twice in a row and try again. Uploading a program replaces the one on the board.

What to watch:

- `Difference with the computer`: should be 0 or very small (int8 steps). A large value means the
  board is not computing the same as Python.
- `Arena used`: working memory the model needs.
- `Time`: resizing the photo and running the model.
- If a memory error appears, or the board restarts or stops answering, write down the last message.

## 4. OV7675 camera

With the shield of the TinyML kit, the camera plugs into it.
With wires, these are the connections given in the `Arduino_OV767X` examples.
**Connect them with the board unpowered and use 3.3 V.** Check the names printed on your module.

| Camera | Arduino | Camera | Arduino |
|---|---|---|---|
| 3.3V | 3.3V | D0 | 10 |
| GND | GND | D1 | 1 (RX/TX) |
| SIOC | A5 | D2 | 0 (RX/TX) |
| SIOD | A4 | D3 | 2 |
| VSYNC | 8 | D4 | 3 |
| HREF | A1 | D5 | 5 |
| PCLK | A0 | D6 | 6 |
| XCLK | 9 | D7 | 4 |

## 5. Camera program and colour check

Upload it with `-e nano33ble_camera -t upload`. Every few seconds it prints the gesture.

Before trusting it, compare what it sees with the training photos. Close the serial monitor and run,
from the project folder:

```bash
uv run --with pyserial --with pillow python board/view_photo.py
```

It saves `board_photo.png` (160×120). Colours, orientation and framing should look like the photos in
`optimization/data/`.

The model only knows three gestures: it always answers one of them, also without a hand.
