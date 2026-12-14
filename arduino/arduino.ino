// arduino.ino -- Hand gesture CNN on the Arduino Nano 33 BLE Sense.
//
// Mode selection:
//   #define USE_CAMERA 1  -> Live classification using the OV7675 camera.
//   #define USE_CAMERA 0  -> Loops through the 15 test images (test_dataset.h,
//                            generated from test_images/) in random order.
//
// RGB LED mapping:
//   OPEN_HAND  = green
//   PEACE_SIGN = blue
//   THUMBS_UP  = red
//   not sure   = off

#define USE_CAMERA 0
#define CONFIDENCE_THRESHOLD 0.6f

#include "model_data.h"
#include "edge_cnn.h"

#if USE_CAMERA
#include "camera_capture.h"
CameraCapture cam;
#else
#include "test_dataset.h"
static int test_order[TEST_DATASET_SIZE];
static int test_pos = 0;
static int test_correct = 0;

static void shuffleTestOrder() {
  for (int i = 0; i < TEST_DATASET_SIZE; ++i) {
    test_order[i] = i;
  }
  for (int i = TEST_DATASET_SIZE - 1; i > 0; --i) {
    int j = random(i + 1);
    int tmp = test_order[i];
    test_order[i] = test_order[j];
    test_order[j] = tmp;
  }
}
#endif

static void setLed(int gesture) {
  // RGB LED is active-low: LOW = on, HIGH = off
  //                            OPEN_HAND  PEACE_SIGN  THUMBS_UP
  static const bool red[]   = { false,     false,      true  };
  static const bool green[] = { true,      false,      false };
  static const bool blue[]  = { false,     true,       false };
  const bool on = gesture >= 0 && gesture < MODEL_N_CLASSES;
  digitalWrite(LEDR, on && red[gesture]   ? LOW : HIGH);
  digitalWrite(LEDG, on && green[gesture] ? LOW : HIGH);
  digitalWrite(LEDB, on && blue[gesture]  ? LOW : HIGH);
}

static void printLogits(const char* label, const float* v) {
  Serial.print(label);
  for (int j = 0; j < MODEL_N_CLASSES; ++j) {
    Serial.print(' ');
    Serial.print(v[j], 4);
  }
  Serial.println();
}

static void selfTest() {
  float logits[MODEL_N_CLASSES];
  const unsigned long t0 = millis();
  edge_cnn::forward_int8(kTestImage, logits);
  const unsigned long dt = millis() - t0;

  float max_diff = 0.0f;
  for (int j = 0; j < MODEL_N_CLASSES; ++j) {
    max_diff = fmaxf(max_diff, fabsf(logits[j] - kTestLogitsInt8[j]));
  }

  printLogits("# self-test logits (board): ", logits);
  printLogits("# self-test logits (Python):", kTestLogitsInt8);
  Serial.print("# self-test: true = ");
  Serial.print(kGestureNames[kTestLabel]);
  Serial.print(", predicted = ");
  Serial.print(kGestureNames[edge_cnn::argmax(logits, MODEL_N_CLASSES)]);
  Serial.print(", max diff = ");
  Serial.print(max_diff, 5);
  Serial.println(max_diff <= 1e-3f ? "  -> PASS" : "  -> CHECK model_data.h");
  Serial.print("# inference time: ");
  Serial.print(dt);
  Serial.println(" ms");
}

void setup() {
  Serial.begin(115200);
  const unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 4000) {}

  pinMode(LEDR, OUTPUT);
  pinMode(LEDG, OUTPUT);
  pinMode(LEDB, OUTPUT);
  pinMode(LED_BUILTIN, OUTPUT);
  setLed(-1);

#if USE_CAMERA
  if (!cam.begin()) {
    Serial.println("# ERROR: OV7675 camera not found!");
    while (true) {
      digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
      delay(200);
    }
  }
  Serial.println("# Mode: LIVE CAMERA (OV7675)");
#else
  randomSeed(analogRead(A0) ^ micros());
  shuffleTestOrder();
  Serial.print("# Mode: TEST IMAGES RANDOM ORDER (");
  Serial.print(TEST_DATASET_SIZE);
  Serial.println(" images)");
#endif

  Serial.println("# ready!");
}

void loop() {
  float logits[MODEL_N_CLASSES], probs[MODEL_N_CLASSES];

#if USE_CAMERA
  int8_t* img = edge_cnn::input_buffer();
  cam.captureToInt8(img);

  const unsigned long t0 = millis();
  edge_cnn::forward_int8(img, logits);
  const unsigned long dt = millis() - t0;

  edge_cnn::softmax(logits, probs, MODEL_N_CLASSES);
  const int best = edge_cnn::argmax(probs, MODEL_N_CLASSES);
  const bool sure = probs[best] >= CONFIDENCE_THRESHOLD;

  setLed(sure ? best : -1);
  Serial.print(sure ? kGestureNames[best] : "not sure");
  Serial.print(" (");
  Serial.print(100.0f * probs[best], 0);
  Serial.print("%) [");
  for (int j = 0; j < MODEL_N_CLASSES; ++j) {
    Serial.print(kGestureNames[j]);
    Serial.print('=');
    Serial.print(probs[j], 2);
    if (j + 1 < MODEL_N_CLASSES) Serial.print(' ');
  }
  Serial.print("] ");
  Serial.print(dt);
  Serial.println(" ms");
  delay(100);
#else
  const int idx = test_order[test_pos];
  const int8_t* img = kTestDatasetImages[idx];
  const int true_lbl = kTestDatasetLabels[idx];

  const unsigned long t0 = millis();
  edge_cnn::forward_int8(img, logits);
  const unsigned long dt = millis() - t0;

  edge_cnn::softmax(logits, probs, MODEL_N_CLASSES);
  const int best = edge_cnn::argmax(probs, MODEL_N_CLASSES);
  const bool ok = (best == true_lbl);
  if (ok) test_correct++;

  setLed(best);
  Serial.print("[");
  Serial.print(test_pos + 1);
  Serial.print("/");
  Serial.print(TEST_DATASET_SIZE);
  Serial.print("] ");
  Serial.print(kTestDatasetNames[idx]);
  Serial.print(" | true=");
  Serial.print(kGestureNames[true_lbl]);
  Serial.print(" | pred=");
  Serial.print(kGestureNames[best]);
  Serial.print(" (");
  Serial.print(100.0f * probs[best], 0);
  Serial.print("%) ");
  Serial.print(ok ? "OK" : "WRONG");
  Serial.print(" | ");
  Serial.print(dt);
  Serial.println(" ms");

  test_pos++;
  if (test_pos >= TEST_DATASET_SIZE) {
    Serial.print("--- Round done: ");
    Serial.print(test_correct);
    Serial.print("/");
    Serial.print(TEST_DATASET_SIZE);
    Serial.print(" (");
    Serial.print(100.0f * test_correct / TEST_DATASET_SIZE, 1);
    Serial.println("%) ---");
    test_pos = 0;
    test_correct = 0;
    shuffleTestOrder();
    delay(2000);
  } else {
    delay(1000);
  }
#endif
}
