// Test without camera: classifies an image stored in the program.
// Adapted from the "static_buffer" example of the Edge Impulse library
// (Copyright (c) 2022 EdgeImpulse Inc., Apache 2.0 license).

#include <Arduino.h>
#include <MarLon-project-1_inferencing.h>

// Data of ONE image: one number per pixel (96 x 96 = 9216 numbers).
// To use a real image, create the file "raw_features.h" in this folder
// and paste into it only the "Raw features" from Edge Impulse (see README.md).
#if __has_include("raw_features.h")
static const float features[] = {
#include "raw_features.h"
};
static const bool placeholderData = false;

static_assert(sizeof(features) / sizeof(features[0]) == EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE,
              "raw_features.h does not have the number of values the model expects");
#else
// Filled with zeros (black image). Useful to compile and to check that
// inference runs, but NOT to measure accuracy.
// It has the right size so the compiler includes the whole model.
static const float features[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE] = {0};
static const bool placeholderData = true;
#endif

// The library calls this function to ask for a piece of the image
int readData(size_t offset, size_t length, float *out_ptr) {
    memcpy(out_ptr, features + offset, length * sizeof(float));
    return 0;
}

// Returns the approximate size (in bytes) of the largest free RAM block.
// Tries to allocate smaller and smaller blocks until one fits.
size_t largestFreeBlock() {
    for (size_t bytes = 256 * 1024; bytes >= 1024; bytes -= 1024) {
        // "volatile" stops the compiler from removing the test allocation
        void *volatile block = malloc(bytes);
        if (block != NULL) {
            free(block);
            return bytes;
        }
    }
    return 0;
}

void setup() {
    Serial.begin(115200);
    while (!Serial); // waits until you open the serial monitor
    Serial.println("Inference test without camera");
}

void loop() {
    if (placeholderData) {
        ei_printf("\nWARNING: placeholder data. The predictions are meaningless.\n");
    }
    ei_printf("Largest free block before: %u bytes\n", (unsigned)largestFreeBlock());

    // Tell the library how much data there is and how to ask for it
    signal_t signal;
    signal.total_length = EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE;
    signal.get_data = &readData;

    // Runs the image processing and the neural network
    ei_impulse_result_t result = {0};
    EI_IMPULSE_ERROR error = run_classifier(&signal, &result, false);
    if (error != EI_IMPULSE_OK) {
        ei_printf("ERROR: run_classifier failed (%d)\n", error);
        delay(5000);
        return;
    }

    ei_printf("Time: image %d ms, classifier %d ms\n",
              result.timing.dsp, result.timing.classification);
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        ei_printf("  %s: %.5f\n", ei_classifier_inferencing_categories[i],
                  result.classification[i].value);
    }

    delay(5000);
}
