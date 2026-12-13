# Board: tests on the Arduino

PlatformIO project. To use its buttons in VS Code, open this folder (`board/`).
All paths and commands in this guide start here.

**State:** both programs compile. **Neither has been tested on the board.**

| Path | What it is |
|---|---|
| `platformio.ini` | Configuration of the board and the two programs |
| `src/static_test/main.cpp` | Classifies a stored image, without camera |
| `src/camera/main.cpp` | Takes photos with the OV7675 and classifies them |
| `lib/MarLon-project-1_inferencing/` | Edge Impulse library (not stored in Git) |

## 1. Place the library

Git does not store the library because it contains the model. If you clone the project, copy the
unzipped folder `MarLon-project-1_inferencing/` into `board/lib/`. It must look like this, without repeated folders:

```
lib/MarLon-project-1_inferencing/library.properties
lib/MarLon-project-1_inferencing/src/
```

## 2. Compile

In a terminal, inside the `board/` folder:

```bash
~/.platformio/penv/bin/pio run -e nano33ble_static
~/.platformio/penv/bin/pio run -e nano33ble_camera
```

`-e` chooses the program. Compiling changes nothing on the board.

- **RAM** shown by PlatformIO: variables that take space from start-up.
- **Flash**: size of the program, including the model.

The memory requested while running (model arena and photo) is not in that figure.
The **arena** is the working memory where the model keeps intermediate results.

## 3. Upload and read the messages

Connect the board by USB and run, for the test without camera:

```bash
~/.platformio/penv/bin/pio run -e nano33ble_static -t upload
~/.platformio/penv/bin/pio device monitor
```

The program waits until you open the serial monitor. If the upload does not start, press the board's
reset button twice in a row and try again. Uploading a program replaces the one on the board.

What to watch:

- `Largest free block`: an approximation in steps of 1,024 B. It is not all the free RAM, and in the
  test without camera it is measured before reserving the arena.
- If the predictions appear, inference worked.
- If a memory error appears, or the board restarts or stops answering, write down the last message.
  A blinking red LED usually means a system fault.

## 4. Use a real image in the test without camera

With the placeholder data, the predictions **mean nothing**. To use an image:

1. In Edge Impulse, open **Live classification** and load a sample that is already in the test set.
2. Copy its **Raw features** (there must be 9,216 numbers).
3. Create `src/static_test/raw_features.h` and paste **only the numbers**.
4. Compile again.

Compare the board's predictions with those of Edge Impulse for that sample, using the **int8**
version. A single image is not enough to measure accuracy. The file is not stored in Git.

## 5. OV7675 camera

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

## 6. How the camera program works

1. Waits 2 seconds and starts the camera.
2. Reserves memory for the photo.
3. Captures the image, resizes it to 128×96 and crops it to 96×96.
4. `run_classifier()` runs the model.
5. Shows the score of each class and frees the photo.

Send `b` through the serial monitor to stop it. The last part of the file controls the camera at low
level; you do not need to modify it. Changes from the original example are marked with `CHANGE`.

The build shows warnings about unused variables and a variable-length array in the code that comes
from the example. They do not prevent compiling.
