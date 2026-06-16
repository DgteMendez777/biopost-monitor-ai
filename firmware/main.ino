
#include <Wire.h>
#include "MAX30105.h"

// --- Pines I2C ESP32 ---
const int I2C_SDA = 21;
const int I2C_SCL = 22;

// --- Pines Actuadores (Motores) ---
const int MOTOR_IZQ_PIN = 14;
const int MOTOR_DER_PIN = 12;

// --- Configuración MAX30102 ---
MAX30105 particleSensor;
const uint16_t SAMPLE_RATE = 50;
const uint8_t WINDOW_SECONDS = 6;
const uint16_t BUFFER_SIZE = SAMPLE_RATE * WINDOW_SECONDS; 

uint16_t irBuffer[BUFFER_SIZE];
uint16_t bufferIndex = 0;
bool bufferFull = false;

const uint16_t MIN_PEAK_DISTANCE_MS = 600;
const uint16_t FINGER_IR_THRESHOLD = 10000;

// --- Configuración MPU6050 ---
#define MPU_ADDR 0x68
unsigned long lastMpuRead = 0; 

// --- Variables Globales de Estado ---
float current_az_g = -1.0; 
float current_bpm = 0.0;
bool isFingerOn = false;

// Variables para el parpadeo de los motores
unsigned long lastMotorToggle = 0;
bool motorToggleState = false;

// Umbrales de Alerta (Ajustables)
const float UMBRAL_MALA_POSTURA = 0.10; // Si AZ es mayor a esto, está encorvado
const float UMBRAL_SEDENTARISMO = 60.0;  // BPM por debajo de esto detona alerta de movimiento

// Declaración de función matemática
float computeBPM(uint16_t *ir, uint16_t len);

void setup() {
  Serial.begin(115200);
  
  pinMode(MOTOR_IZQ_PIN, OUTPUT);
  pinMode(MOTOR_DER_PIN, OUTPUT);
  analogWrite(MOTOR_IZQ_PIN, 0);
  analogWrite(MOTOR_DER_PIN, 0);

  Wire.begin(I2C_SDA, I2C_SCL, 400000); 
  Serial.println("\n--- Iniciando BioPost-Monitor AI ---");

  // 1. Inicializar MPU6050
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B); 
  Wire.write(0);    
  Wire.endTransmission();
  Serial.println("MPU6050: OK");
  delay(50);

  // 2. Inicializar MAX30102
  if (!particleSensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("ERROR: MAX30102 no detectado.");
    while (1);
  }
  Serial.println("MAX30102: OK");

  particleSensor.setup();
  particleSensor.setLEDMode(2); // Modo 2: Enciende Rojo e IR para evitar el bug de la librería
  particleSensor.setADCRange(4096);
  particleSensor.setSampleRate(SAMPLE_RATE);
  particleSensor.setPulseWidth(411);
  particleSensor.setPulseAmplitudeRed(0x3F); // Reactivamos la potencia del LED Rojo
  particleSensor.setPulseAmplitudeIR(0x3F);  // Reactivamos la potencia del LED IR
  particleSensor.setPulseAmplitudeGreen(0);

  // Prueba háptica
  Serial.println("Test de actuadores...");
  analogWrite(MOTOR_IZQ_PIN, 180);
  analogWrite(MOTOR_DER_PIN, 180);
  delay(500);
  analogWrite(MOTOR_IZQ_PIN, 0);
  analogWrite(MOTOR_DER_PIN, 0);

  Serial.println("\nSistema Listo. Coloque el dedo sobre el sensor...");
  delay(1000);
}

void loop() {
  // ==========================================
  // 1. LECTURA DEL MPU6050 (Cada 500 ms)
  // ==========================================
  if (millis() - lastMpuRead >= 500) {
    lastMpuRead = millis();
    int16_t az;

    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x3F); // ACCEL_ZOUT_H
    Wire.endTransmission(false);
    Wire.requestFrom(MPU_ADDR, 2);

    if (Wire.available() >= 2) {
      az = (Wire.read() << 8) | Wire.read();
      current_az_g = az / 16384.0;
      
      // ---------- DEBUG EN TIEMPO REAL ----------
      Serial.print("[DEBUG] AZ: "); 
      Serial.print(current_az_g, 2);
      Serial.print(" | IR Actual: ");
      Serial.print(particleSensor.getIR());
      Serial.print(" | Dedo detectado: ");
      Serial.println(isFingerOn ? "SI" : "NO");
      // ------------------------------------------
    }
  }

  // ==========================================
  // 2. LECTURA DEL MAX30102 (A 50 Hz continuo)
  // ==========================================
  uint32_t ir = particleSensor.getIR();

  irBuffer[bufferIndex] = (uint16_t)min(ir, (uint32_t)65535);
  bufferIndex++;

  if (bufferIndex >= BUFFER_SIZE) {
    bufferIndex = 0;
    bufferFull = true;
  }

  isFingerOn = (ir > FINGER_IR_THRESHOLD);

  // ==========================================
  // 3. LÓGICA DE ACTUADORES FÍSICOS
  // ==========================================
  if (isFingerOn) {
    bool malaPostura = (current_az_g > UMBRAL_MALA_POSTURA);
    bool sedentarismo = (current_bpm > 0 && current_bpm < UMBRAL_SEDENTARISMO);

    if (malaPostura) {
      // Prioridad 1: Jorobación -> Vibran ambos simultáneamente al máximo
      analogWrite(MOTOR_IZQ_PIN, 200); 
      analogWrite(MOTOR_DER_PIN, 200);
    } 
    else if (sedentarismo) {
      // Prioridad 2: Sedentarismo -> Vibran intercalados cada 400ms
      if (millis() - lastMotorToggle > 400) {
        motorToggleState = !motorToggleState;
        lastMotorToggle = millis();
      }
      
      if (motorToggleState) {
        analogWrite(MOTOR_IZQ_PIN, 180);
        analogWrite(MOTOR_DER_PIN, 0);
      } else {
        analogWrite(MOTOR_IZQ_PIN, 0);
        analogWrite(MOTOR_DER_PIN, 180);
      }
    } 
    else {
      analogWrite(MOTOR_IZQ_PIN, 0);
      analogWrite(MOTOR_DER_PIN, 0);
    }
  } else {
    analogWrite(MOTOR_IZQ_PIN, 0);
    analogWrite(MOTOR_DER_PIN, 0);
  }

  delay(20);

  // ==========================================
  // 4. PROCESAMIENTO BPM (Cada 6 segundos)
  // ==========================================
  if (bufferFull) {
    bufferFull = false;

    if (!isFingerOn) {
      current_bpm = 0.0; // Reiniciar estado
      Serial.println("\n--- [ESPERANDO] Usuario ausente o mala lectura IR ---");
      return;
    }

    float bpm = computeBPM(irBuffer, BUFFER_SIZE);
    
    if (bpm > 0) {
      current_bpm = bpm;
    }

    Serial.print("\n=====================================\n[POSTURA] AZ: ");
    Serial.println(current_az_g, 2);
    Serial.print("[PULSO] BPM: ");
    if (bpm > 0) { Serial.println(bpm, 1); } else { Serial.println("Calculando..."); }
    Serial.println("=====================================\n");
  }
}

// -------------------- Procesamiento Matemático --------------------
float computeBPM(uint16_t *ir, uint16_t len) {
  unsigned long sum = 0;
  for (uint16_t i = 0; i < len; i++) { sum += ir[i]; }
  float mean = (float)sum / len;
  float maxCentered = 0;

  for (uint16_t i = 0; i < len; i++) {
    float centered = (float)ir[i] - mean;
    if (centered > maxCentered) { maxCentered = centered; }
  }

  if (maxCentered < 50) { return -1.0; }

  float threshold = maxCentered * 0.45;
  unsigned long lastPeakMs = 0;
  float rrSum = 0;
  uint16_t rrCount = 0;

  for (uint16_t i = 1; i < len - 1; i++) {
    float current = (float)ir[i] - mean;
    float previous = (float)ir[i - 1] - mean;
    float next = (float)ir[i + 1] - mean;

    if (current > threshold && current > previous && current > next) {
      unsigned long t = (unsigned long)i * (1000UL / SAMPLE_RATE);
      if (lastPeakMs == 0 || (t - lastPeakMs) > MIN_PEAK_DISTANCE_MS) {
        if (lastPeakMs != 0) {
          float rr = (t - lastPeakMs) / 1000.0;
          rrSum += rr;
          rrCount++;
        }
        lastPeakMs = t;
      }
    }
  }

  if (rrCount >= 2) {
    float rrAvg = rrSum / rrCount;
    float bpm = 60.0 / rrAvg;
    if (bpm >= 45 && bpm <= 130) { return bpm; }
  }
  return -1.0;
}