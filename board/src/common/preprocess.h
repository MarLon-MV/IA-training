// Shrinks a 160x120 RGB photo to 64x64 exactly like the training notebook
// (PIL "bilinear": every new pixel averages all the pixels it covers).
#pragma once
#include <math.h>
#include <stdint.h>

const int PHOTO_WIDTH = 160;
const int PHOTO_HEIGHT = 120;
const int SIZE = 64;

// The function that gives one row of the photo as RGB (PHOTO_WIDTH * 3 bytes)
typedef void (*ReadRow)(int y, uint8_t *rgb);

// Which source pixels make output pixel "index", and their weights
struct Weights {
    int first;
    int count;
    int32_t value[8];
};

static Weights weightsFor(int index, int inSize) {
    double scale = (double)inSize / SIZE;
    double support = scale < 1 ? 1 : scale;
    double center = (index + 0.5) * scale;
    int first = (int)(center - support + 0.5);
    int last = (int)(center + support + 0.5);
    if (first < 0) first = 0;
    if (last > inSize) last = inSize;

    Weights w = {first, last - first, {0}};
    double raw[8];
    double total = 0;
    for (int i = 0; i < w.count; i++) {
        double distance = fabs((i + first - center + 0.5) / support);
        raw[i] = distance < 1 ? 1 - distance : 0;
        total += raw[i];
    }
    for (int i = 0; i < w.count; i++) {
        w.value[i] = (int32_t)(0.5 + raw[i] / total * (1 << 22));
    }
    return w;
}

static uint8_t toByte(int32_t sum) {
    int value = sum >> 22;
    return value > 255 ? 255 : value;
}

// "out" receives SIZE * SIZE * 3 bytes
static void resizePhoto(ReadRow readRow, uint8_t *out) {
    static uint8_t narrow[PHOTO_HEIGHT][SIZE * 3]; // after shrinking the width
    uint8_t row[PHOTO_WIDTH * 3];

    // The weights are the same for every photo, and computing them is slow on the board
    // (it has no hardware for "double"), so they are computed only the first time
    static Weights across[SIZE], down[SIZE];
    static bool ready = false;
    if (!ready) {
        for (int i = 0; i < SIZE; i++) {
            across[i] = weightsFor(i, PHOTO_WIDTH);
            down[i] = weightsFor(i, PHOTO_HEIGHT);
        }
        ready = true;
    }

    for (int y = 0; y < PHOTO_HEIGHT; y++) {
        readRow(y, row);
        for (int x = 0; x < SIZE; x++) {
            const Weights &w = across[x];
            for (int c = 0; c < 3; c++) {
                int32_t sum = 1 << 21;
                for (int i = 0; i < w.count; i++) sum += row[(w.first + i) * 3 + c] * w.value[i];
                narrow[y][x * 3 + c] = toByte(sum);
            }
        }
    }

    for (int y = 0; y < SIZE; y++) {
        const Weights &w = down[y];
        for (int x = 0; x < SIZE * 3; x++) {
            int32_t sum = 1 << 21;
            for (int i = 0; i < w.count; i++) sum += narrow[w.first + i][x] * w.value[i];
            out[y * SIZE * 3 + x] = toByte(sum);
        }
    }
}
