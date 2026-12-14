// camera_capture.h -- Captures a QQVGA (160x120) RGB565 frame from the OV7675,
// center-crops and resizes it to 96x96 RGB, and quantizes it to int8.
//
// Requires the Arduino_OV767X library (install via Arduino IDE Library Manager).

#pragma once
#include <Arduino_OV767X.h>
#include <math.h>
#include <stdint.h>
#include "model_data.h"

class CameraCapture {
 public:
  bool begin() {
    return Camera.begin(QQVGA, RGB565, 5);
  }

  // Captures one frame and fills `dst` (size 96*96*3) with quantized int8 pixels.
  void captureToInt8(int8_t* dst) {
    static uint16_t raw_frame[160 * 120];
    Camera.readFrame(raw_frame);

    const int crop_size = 120;
    const int x_offset = (160 - crop_size) / 2;

    for (int y = 0; y < MODEL_IMG_H; ++y) {
      const int sy = (y * crop_size) / MODEL_IMG_H;
      for (int x = 0; x < MODEL_IMG_W; ++x) {
        const int sx = x_offset + (x * crop_size) / MODEL_IMG_W;
        uint16_t px = raw_frame[sy * 160 + sx];
        px = (px >> 8) | (px << 8);  // OV767X RGB565 is big-endian

        const float r = ((px >> 11) & 0x1F) / 31.0f;
        const float g = ((px >> 5)  & 0x3F) / 63.0f;
        const float b = (px         & 0x1F) / 31.0f;

        int idx = (y * MODEL_IMG_W + x) * 3;
        dst[idx + 0] = quantize(r);
        dst[idx + 1] = quantize(g);
        dst[idx + 2] = quantize(b);
      }
    }
  }

 private:
  static inline int8_t quantize(float v) {
    int32_t q = (int32_t)roundf(v / kInputScale) + kInputZeroPoint;
    if (q < -128) return -128;
    if (q > 127)  return 127;
    return (int8_t)q;
  }
};
