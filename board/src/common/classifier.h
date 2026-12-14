// Runs the int8 model with TensorFlow Lite Micro.
#pragma once
#include <Arduino.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "preprocess.h"

// The arena is the working memory where the model keeps intermediate results
const int ARENA_SIZE = 64 * 1024;
alignas(16) static uint8_t arena[ARENA_SIZE];

static tflite::MicroInterpreter *interpreter = nullptr;

static bool setupModel() {
    // Only the four operations this model uses, to save flash
    static tflite::MicroMutableOpResolver<4> operations;
    operations.AddConv2D();
    operations.AddMaxPool2D();
    operations.AddMean();
    operations.AddFullyConnected();

    static tflite::MicroInterpreter instance(tflite::GetModel(MODEL_DATA), operations, arena, ARENA_SIZE);
    if (instance.AllocateTensors() != kTfLiteOk) return false;
    interpreter = &instance;
    return true;
}

// Writes the photo into the model input: resize, then pixels 0 to 1, then int8
static void prepareInput(ReadRow readRow) {
    static uint8_t small[SIZE * SIZE * 3];
    resizePhoto(readRow, small);

    int8_t *input = interpreter->input(0)->data.int8;
    for (int i = 0; i < SIZE * SIZE * 3; i++) {
        long value = lrintf(small[i] / 255.0f / INPUT_SCALE + INPUT_ZERO);
        input[i] = (int8_t)constrain(value, -128, 127);
    }
}

// Runs the model; returns false if it fails
static bool runModel() {
    return interpreter->Invoke() == kTfLiteOk;
}

// Prints the probability of each class and returns the most likely one
static int printPrediction() {
    const int8_t *output = interpreter->output(0)->data.int8;
    float probability[CLASS_COUNT];
    float total = 0;
    int best = 0;
    for (int i = 0; i < CLASS_COUNT; i++) {
        if (output[i] > output[best]) best = i;
    }
    for (int i = 0; i < CLASS_COUNT; i++) {
        probability[i] = expf((output[i] - output[best]) * OUTPUT_SCALE);
        total += probability[i];
    }
    for (int i = 0; i < CLASS_COUNT; i++) {
        Serial.print("  ");
        Serial.print(CLASS_NAMES[i]);
        Serial.print(": ");
        Serial.print(100 * probability[i] / total, 1);
        Serial.print(" %  (raw ");
        Serial.print(output[i]);
        Serial.println(")");
    }
    Serial.print("Gesture: ");
    Serial.println(CLASS_NAMES[best]);
    return best;
}

// Approximate size (in bytes) of the largest free RAM block
static size_t largestFreeBlock() {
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
