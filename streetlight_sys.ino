#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <DHT.h>
#include <Adafruit_INA219.h>

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "streetlight_model.h"

const char* WIFI_SSID     = "Redmi 15 5G";
const char* WIFI_PASSWORD = "Pravi1702";
const char* THINGSPEAK_API_KEY = "YOUR_THINGSPEAK_WRITE_API_KEY";
const unsigned long THINGSPEAK_INTERVAL = 20000;

#define LDR_PIN   34
#define PIR_PIN   27
#define RAIN_PIN  35
#define DHT_PIN   4
#define LED_PIN   25
#define DHTTYPE   DHT11

DHT dht(DHT_PIN, DHTTYPE);
Adafruit_INA219 ina219;

#define PWM_FREQUENCY   5000
#define PWM_RESOLUTION  8

int darknessThreshold = 1800;
int rainThreshold     = 2500;

const float POOR_VISIBILITY     = 40.0;
const float MODERATE_VISIBILITY = 70.0;

const int MAX_BRIGHTNESS       = 255;
const int MIN_NIGHT_BRIGHTNESS = 75;
const int MIN_RAIN_BRIGHTNESS  = 150;
const int FALLBACK_BRIGHTNESS  = 120;

const unsigned long MOTION_HOLD_TIME = 15000;
const int RAIN_MOTION_CONFIRMATIONS  = 2;

unsigned long lastMotionTime = 0;
int motionHitCount = 0;

float expectedCurrent100 = 350.0;
float currentTolerance   = 0.50;

int ldrValue = 0, rainValue = 0, motion = LOW;
float temperature = 0, humidity = 0;
float current_mA = 0, voltage_V = 0, power_mW = 0;
float visibilityScore = 100;
int brightness = 0;
bool isNight = false, isRaining = false, movementActive = false;
bool maintenanceWarning = false, ina219Available = false, mlAvailable = false;

unsigned long lastThingSpeakUpload = 0, lastSensorRead = 0;
const unsigned long SENSOR_INTERVAL = 1000;

constexpr int TENSOR_ARENA_SIZE = 40 * 1024;
uint8_t tensorArena[TENSOR_ARENA_SIZE];

const tflite::Model* mlModel = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* inputTensor = nullptr;
TfLiteTensor* outputTensor = nullptr;
tflite::AllOpsResolver resolver;

void connectWiFi();
bool initializeMachineLearning();
void readSensors();
void determineConditions();
float calculateVisibility();
void updateMotionTimer();
int predictBrightnessML();
int applySafetyRules(int mlBrightness);
void controlStreetLight();
void checkMaintenance();
void printSystemStatus();
void uploadToThingSpeak();

void setup()
{
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n=== SMART STREET LIGHT (IoT + ML) ===");

  pinMode(PIR_PIN, INPUT);
  dht.begin();
  Wire.begin(21, 22);

  ina219Available = ina219.begin();
  Serial.println(ina219Available ? "INA219: OK"
                                 : "INA219: NOT DETECTED (power monitoring disabled)");

  ledcAttach(LED_PIN, PWM_FREQUENCY, PWM_RESOLUTION);
  ledcWrite(LED_PIN, 0);

  mlAvailable = initializeMachineLearning();
  if (!mlAvailable)
    Serial.println("WARNING: ML unavailable. Using rule-based fallback.");

  connectWiFi();
  Serial.println("=== SYSTEM READY ===");
}

void loop()
{
  if (millis() - lastSensorRead >= SENSOR_INTERVAL)
  {
    lastSensorRead = millis();

    readSensors();
    determineConditions();
    updateMotionTimer();
    controlStreetLight();
    checkMaintenance();
    printSystemStatus();

    if (millis() - lastThingSpeakUpload >= THINGSPEAK_INTERVAL)
      uploadToThingSpeak();
  }
}

void connectWiFi()
{
  if (WiFi.status() == WL_CONNECTED) return;

  Serial.print("Connecting to Wi-Fi");
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long startTime = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startTime < 20000)
  {
    delay(500);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED)
  {
    Serial.print("Wi-Fi connected. IP: ");
    Serial.println(WiFi.localIP());
  }
  else
    Serial.println("Wi-Fi connection failed.");
}

bool initializeMachineLearning()
{
  Serial.println("Initializing ML model...");

  mlModel = tflite::GetModel(streetlight_model_tflite);
  if (mlModel == nullptr)
  {
    Serial.println("ERROR: Model is NULL.");
    return false;
  }

  if (mlModel->version() != TFLITE_SCHEMA_VERSION)
  {
    Serial.println("ERROR: TFLite schema mismatch.");
    return false;
  }

  static tflite::MicroInterpreter staticInterpreter(
    mlModel, resolver, tensorArena, TENSOR_ARENA_SIZE);
  interpreter = &staticInterpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk)
  {
    Serial.println("ERROR: Tensor allocation failed (increase TENSOR_ARENA_SIZE).");
    return false;
  }

  inputTensor  = interpreter->input(0);
  outputTensor = interpreter->output(0);

  if (inputTensor == nullptr || outputTensor == nullptr)
  {
    Serial.println("ERROR: Invalid tensors.");
    return false;
  }

  Serial.println("ML model initialized.");
  return true;
}

void readSensors()
{
  ldrValue  = analogRead(LDR_PIN);
  rainValue = analogRead(RAIN_PIN);
  motion    = digitalRead(PIR_PIN);

  float t = dht.readTemperature();
  float h = dht.readHumidity();
  if (!isnan(t) && !isnan(h))
  {
    temperature = t;
    humidity = h;
  }
  else
    Serial.println("WARNING: DHT11 read failed.");

  if (ina219Available)
  {
    current_mA = ina219.getCurrent_mA();
    voltage_V  = ina219.getBusVoltage_V();
    power_mW   = ina219.getPower_mW();
  }
  else
  {
    current_mA = voltage_V = power_mW = 0;
  }
}

void determineConditions()
{
  isNight   = (ldrValue > darknessThreshold);
  isRaining = (rainValue < rainThreshold);
  visibilityScore = calculateVisibility();
}

float calculateVisibility()
{
  float score = 100.0;

  if (isRaining) score -= 30;

  if (rainValue < 1000)      score -= 25;
  else if (rainValue < 1800) score -= 15;

  if (humidity > 85)      score -= 25;
  else if (humidity > 75) score -= 18;
  else if (humidity > 65) score -= 8;

  return constrain(score, 0.0, 100.0);
}

void updateMotionTimer()
{
  if (motion == HIGH)
  {
    motionHitCount++;
    int needed = isRaining ? RAIN_MOTION_CONFIRMATIONS : 1;
    if (motionHitCount >= needed)
      lastMotionTime = millis();
  }
  else
  {
    motionHitCount = 0;
  }

  movementActive = (lastMotionTime != 0) &&
                   (millis() - lastMotionTime <= MOTION_HOLD_TIME);
}

int predictBrightnessML()
{
  if (!mlAvailable) return FALLBACK_BRIGHTNESS;

  inputTensor->data.f[0] = constrain((float)ldrValue / 4095.0, 0.0, 1.0);
  inputTensor->data.f[1] = constrain((float)rainValue / 4095.0, 0.0, 1.0);
  inputTensor->data.f[2] = constrain(humidity / 100.0, 0.0, 1.0);
  inputTensor->data.f[3] = movementActive ? 1.0 : 0.0;
  inputTensor->data.f[4] = constrain(visibilityScore / 100.0, 0.0, 1.0);

  if (interpreter->Invoke() != kTfLiteOk)
  {
    Serial.println("ERROR: ML inference failed.");
    return FALLBACK_BRIGHTNESS;
  }

  float out = constrain(outputTensor->data.f[0], 0.0, 1.0);
  return constrain((int)(out * 255.0), 0, 255);
}

int applySafetyRules(int mlBrightness)
{
  if (!isNight) return 0;

  int b = mlBrightness;

  if (visibilityScore < POOR_VISIBILITY) b = MAX_BRIGHTNESS;
  if (movementActive) b = MAX_BRIGHTNESS;
  if (isRaining && b < MIN_RAIN_BRIGHTNESS) b = MIN_RAIN_BRIGHTNESS;

  if (!movementActive && !isRaining && visibilityScore >= MODERATE_VISIBILITY)
    b = MIN_NIGHT_BRIGHTNESS;

  return constrain(b, 0, 255);
}

void controlStreetLight()
{
  if (!isNight)
    brightness = 0;
  else
    brightness = applySafetyRules(predictBrightnessML());

  ledcWrite(LED_PIN, brightness);
}

void checkMaintenance()
{
  maintenanceWarning = false;
  if (!ina219Available) return;

  if (brightness > 50)
  {
    float expected = expectedCurrent100 * ((float)brightness / 255.0);
    float minimum  = expected * (1.0 - currentTolerance);
    if (current_mA < minimum) maintenanceWarning = true;
  }

  if (maintenanceWarning)
    Serial.println("!!! MAINTENANCE WARNING: low LED current. Check LED, driver, wiring !!!");
}

void printSystemStatus()
{
  Serial.println("\n=========== STREET LIGHT STATUS ===========");
  Serial.printf("LDR: %d  (%s)\n", ldrValue, isNight ? "NIGHT" : "DAY");
  Serial.printf("Rain: %d  (%s)\n", rainValue, isRaining ? "RAIN" : "NO RAIN");
  Serial.printf("PIR raw: %s | Motion active: %s\n",
                motion == HIGH ? "DETECTED" : "NONE",
                movementActive ? "YES" : "NO");
  Serial.printf("Visibility: %.1f/100 (%s)\n", visibilityScore,
                visibilityScore < POOR_VISIBILITY ? "POOR" :
                visibilityScore < MODERATE_VISIBILITY ? "MODERATE" : "GOOD");
  Serial.printf("Temp: %.1f C | Humidity: %.1f %%\n", temperature, humidity);
  Serial.printf("LED: %d/255 = %.1f%%\n", brightness, brightness * 100.0 / 255.0);
  Serial.printf("ML: %s\n", mlAvailable ? "ACTIVE" : "FALLBACK");
  Serial.printf("Current: %.1f mA | Voltage: %.2f V | Power: %.1f mW\n",
                current_mA, voltage_V, power_mW);
  Serial.printf("Maintenance: %s\n", maintenanceWarning ? "WARNING" : "NORMAL");
  Serial.println("===========================================");
}

void uploadToThingSpeak()
{
  if (WiFi.status() != WL_CONNECTED)
  {
    Serial.println("Wi-Fi disconnected. Reconnecting...");
    connectWiFi();
    return;
  }

  HTTPClient http;

  String url = "http://api.thingspeak.com/update?api_key=";
  url += THINGSPEAK_API_KEY;
  url += "&field1=" + String(ldrValue);
  url += "&field2=" + String(movementActive ? 1 : 0);
  url += "&field3=" + String(rainValue);
  url += "&field4=" + String(temperature, 2);
  url += "&field5=" + String(humidity, 2);
  url += "&field6=" + String(current_mA, 2);
  url += "&field7=" + String(brightness);
  url += "&field8=" + String(visibilityScore, 2);
  url += "&status=V" + String(voltage_V, 2) + "_P" + String(power_mW, 1) +
         "_M" + String(maintenanceWarning ? 1 : 0);

  Serial.println("Uploading to ThingSpeak...");
  http.begin(url);
  int code = http.GET();
  Serial.printf("HTTP code: %d\n", code);
  if (code > 0)
    Serial.println("Entry ID: " + http.getString());
  else
    Serial.println("Upload failed.");
  http.end();

  lastThingSpeakUpload = millis();
}