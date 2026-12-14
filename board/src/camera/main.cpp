// Takes photos with the OV7675 and classifies them.
// Send "p" from the computer to receive the last photo (see view_photo.py).
#include <Arduino.h>
#include <Wire.h> // the TensorFlow library needs it
#include "classifier.h"
#include "ov7675.h"

static OV7675 camera;
// The photo, 2 bytes per pixel (RGB565, high byte first)
alignas(4) static uint8_t frame[PHOTO_WIDTH * PHOTO_HEIGHT * 2];

static void readRow(int y, uint8_t *rgb) {
    const uint8_t *source = frame + y * PHOTO_WIDTH * 2;
    for (int x = 0; x < PHOTO_WIDTH; x++) {
        uint16_t pixel = (source[2 * x] << 8) | source[2 * x + 1];
        rgb[3 * x] = ((pixel >> 11) & 0x1f) << 3;
        rgb[3 * x + 1] = ((pixel >> 5) & 0x3f) << 2;
        rgb[3 * x + 2] = (pixel & 0x1f) << 3;
    }
}

static void sendPhoto() {
    uint8_t row[PHOTO_WIDTH * 3];
    Serial.println("PHOTO");
    for (int y = 0; y < PHOTO_HEIGHT; y++) {
        readRow(y, row);
        Serial.write(row, sizeof(row));
    }
    Serial.println();
}

void setup() {
    Serial.begin(115200);
    while (!Serial); // waits until you open the serial monitor
    Serial.println("Gesture classifier with camera");
    if (!setupModel()) {
        Serial.println("ERROR: the model does not fit in the arena");
        while (true);
    }
    if (!camera.begin(QQVGA, RGB565, 1)) {
        Serial.println("ERROR: the camera did not start");
        while (true);
    }
}

void loop() {
    if (!camera.readFrame(frame)) return;

    unsigned long start = micros();
    prepareInput(readRow);
    if (!runModel()) {
        Serial.println("ERROR: the model failed");
        return;
    }
    unsigned long done = micros();

    Serial.println();
    printPrediction();
    Serial.print("Time: ");
    Serial.print((done - start) / 1000.0, 1);
    Serial.println(" ms");

    // Wait 2 seconds, listening for the photo request
    unsigned long waiting = millis();
    while (millis() - waiting < 2000) {
        if (Serial.read() == 'p') sendPhoto();
    }
}
