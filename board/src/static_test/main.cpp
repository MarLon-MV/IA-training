// Test without camera: classifies three test photos stored in the program and
// compares the board's numbers with the ones computed on the computer.
#include <Arduino.h>
#include <Wire.h> // here so that PlatformIO adds it
#include "classifier.h"
#include "test_images.h"

static int current = 0; // photo being classified

static void readRow(int y, uint8_t *rgb) {
    memcpy(rgb, TEST_IMAGES[current] + y * PHOTO_WIDTH * 3, PHOTO_WIDTH * 3);
}

void setup() {
    Serial.begin(115200);
    while (!Serial); // waits until you open the serial monitor
    Serial.println("Inference test without camera");
    if (!setupModel()) {
        Serial.println("ERROR: the model does not fit in the arena");
        while (true);
    }
    Serial.print("Arena used: ");
    Serial.print(interpreter->arena_used_bytes());
    Serial.println(" bytes");
}

void loop() {
    Serial.println();
    Serial.print("Largest free block: ");
    Serial.print(largestFreeBlock());
    Serial.println(" bytes");

    for (current = 0; current < TEST_COUNT; current++) {
        unsigned long start = micros();
        prepareInput(readRow);
        unsigned long prepared = micros();
        if (!runModel()) {
            Serial.println("ERROR: the model failed");
            return;
        }
        unsigned long done = micros();

        Serial.print("\nPhoto ");
        Serial.print(TEST_NAMES[current]);
        Serial.print(" (true: ");
        Serial.print(CLASS_NAMES[TEST_LABELS[current]]);
        Serial.println(")");
        printPrediction();

        // Largest difference with the computer, in int8 steps
        int difference = 0;
        for (int i = 0; i < CLASS_COUNT; i++) {
            difference = max(difference, abs(interpreter->output(0)->data.int8[i] - TEST_EXPECTED[current][i]));
        }
        Serial.print("Difference with the computer: ");
        Serial.println(difference);
        Serial.print("Time: image ");
        Serial.print((prepared - start) / 1000.0, 1);
        Serial.print(" ms, model ");
        Serial.print((done - prepared) / 1000.0, 1);
        Serial.println(" ms");
    }
    delay(10000);
}
