// edge_cnn.h -- Plain C++ int8 CNN inference (no external ML libraries).
//
// Matches the node-pruned student architecture from code.py:
//   Conv2D(8, 3x3, same, ReLU) -> MaxPool(2x2)
//   Conv2D(16, 3x3, same, ReLU) -> MaxPool(2x2)
//   Flatten -> Dense(3)
//
// Static ping-pong buffers keep peak RAM around ~101 KB so it fits on the
// Arduino Nano 33 BLE Sense (256 KB RAM).

#pragma once
#include <math.h>
#include <stdint.h>
#include "model_data.h"

namespace edge_cnn {

static constexpr int kBufASize = MODEL_IMG_H * MODEL_IMG_W * CONV1_OUT_C;  // 73,728 B
static constexpr int kBufBSize = MODEL_IMG_H * MODEL_IMG_W * MODEL_IMG_C;  // 27,648 B

inline int8_t* input_buffer() {
  static int8_t buf_b[kBufBSize];
  return buf_b;
}

inline int8_t* scratch_buffer() {
  static int8_t buf_a[kBufASize];
  return buf_a;
}

inline void conv2d_3x3_same_relu_int8(
    const int8_t* in, int h, int w, int c_in,
    const int8_t* weights, const int32_t* biases, const float* mult,
    int32_t z_in, int32_t z_out,
    int8_t* out, int c_out) {
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      int8_t* out_px = out + (y * w + x) * c_out;
      for (int oc = 0; oc < c_out; ++oc) {
        const int8_t* w_oc = weights + oc * (9 * c_in);
        int32_t acc = biases[oc];

        for (int ky = -1; ky <= 1; ++ky) {
          const int iy = y + ky;
          if (iy < 0 || iy >= h) continue;
          for (int kx = -1; kx <= 1; ++kx) {
            const int ix = x + kx;
            if (ix < 0 || ix >= w) continue;

            const int8_t* in_px = in + (iy * w + ix) * c_in;
            const int8_t* w_k = w_oc + ((ky + 1) * 3 + (kx + 1)) * c_in;
            for (int ic = 0; ic < c_in; ++ic) {
              acc += (int32_t)w_k[ic] * ((int32_t)in_px[ic] - z_in);
            }
          }
        }

        int32_t q = (int32_t)roundf((float)acc * mult[oc]) + z_out;
        if (q < z_out) q = z_out;  // ReLU clamp at real 0.0
        if (q > 127) q = 127;
        out_px[oc] = (int8_t)q;
      }
    }
  }
}

inline void maxpool_2x2_int8(const int8_t* in, int h, int w, int c, int8_t* out) {
  const int out_h = h / 2;
  const int out_w = w / 2;
  for (int y = 0; y < out_h; ++y) {
    for (int x = 0; x < out_w; ++x) {
      const int8_t* p00 = in + ((2 * y) * w + (2 * x)) * c;
      const int8_t* p01 = p00 + c;
      const int8_t* p10 = p00 + w * c;
      const int8_t* p11 = p10 + c;
      int8_t* dst = out + (y * out_w + x) * c;
      for (int ch = 0; ch < c; ++ch) {
        int8_t m = p00[ch];
        if (p01[ch] > m) m = p01[ch];
        if (p10[ch] > m) m = p10[ch];
        if (p11[ch] > m) m = p11[ch];
        dst[ch] = m;
      }
    }
  }
}

inline void dense_int8(
    const int8_t* in, int n_in,
    const int8_t* weights, const int32_t* biases, const float* mult,
    int32_t z_in, float* logits, int n_out) {
  for (int j = 0; j < n_out; ++j) {
    const int8_t* row = weights + j * n_in;
    int32_t acc = biases[j];
    for (int i = 0; i < n_in; ++i) {
      acc += (int32_t)row[i] * ((int32_t)in[i] - z_in);
    }
    logits[j] = (float)acc * mult[j];
  }
}

// Runs the full int8 CNN on an int8 input image [96x96x3] and writes float logits[3].
inline void forward_int8(const int8_t* input_img, float* logits) {
  int8_t* buf_a = scratch_buffer();
  int8_t* buf_b = input_buffer();

  // 1. Conv2D(8) + ReLU: input_img -> buf_a (96x96x8 = 73,728 B)
  conv2d_3x3_same_relu_int8(
      input_img, MODEL_IMG_H, MODEL_IMG_W, MODEL_IMG_C,
      kConv1W, kConv1B, kConv1M, kConv1InZP, kConv1OutZP,
      buf_a, CONV1_OUT_C);

  // 2. MaxPool(2x2): buf_a -> buf_b (48x48x8 = 18,432 B)
  maxpool_2x2_int8(buf_a, MODEL_IMG_H, MODEL_IMG_W, CONV1_OUT_C, buf_b);

  // 3. Conv2D(16) + ReLU: buf_b -> buf_a (48x48x16 = 36,864 B)
  conv2d_3x3_same_relu_int8(
      buf_b, POOL1_H, POOL1_W, CONV1_OUT_C,
      kConv2W, kConv2B, kConv2M, kConv2InZP, kConv2OutZP,
      buf_a, CONV2_OUT_C);

  // 4. MaxPool(2x2): buf_a -> buf_b (24x24x16 = 9,216 B)
  maxpool_2x2_int8(buf_a, POOL1_H, POOL1_W, CONV2_OUT_C, buf_b);

  // 5. Dense(3): buf_b -> logits[3]
  dense_int8(buf_b, DENSE_IN_SIZE, kDenseW, kDenseB, kDenseM,
             kDenseInZP, logits, MODEL_N_CLASSES);
}

inline void softmax(const float* logits, float* probs, int n) {
  float mx = logits[0];
  for (int j = 1; j < n; ++j) mx = logits[j] > mx ? logits[j] : mx;
  float sum = 0.0f;
  for (int j = 0; j < n; ++j) {
    probs[j] = expf(logits[j] - mx);
    sum += probs[j];
  }
  for (int j = 0; j < n; ++j) probs[j] /= sum;
}

inline int argmax(const float* v, int n) {
  int best = 0;
  for (int j = 1; j < n; ++j) if (v[j] > v[best]) best = j;
  return best;
}

}  // namespace edge_cnn
