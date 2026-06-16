# BioPost-Monitor AI

Dispositivo vestible inteligente de bajo costo para el monitoreo 
biomecánico y fisiológico en tiempo real. Detecta mala postura y 
sedentarismo prolongado usando un ESP32, sensores IMU + pulso, y 
una CNN embebida con TensorFlow Lite.

**Integrantes:** Aparicio Casillas Jharif, Mendez Condori Alex, 
Vargas Paredes Jherson  
**Asignatura:** Robótica I (COM480) — USFX 2026

---

---

## Requisitos

### Firmware (ESP32)
- Arduino IDE 2.x o PlatformIO
- Librería: `SparkFun MAX3010x` (buscarla en el gestor de librerías)
- Librería: `Wire.h` (incluida por defecto en Arduino)
- Placa: ESP32 Dev Module

### Entrenamiento del modelo (Python)
- Python 3.10 o superior
- Instalar dependencias:

```bash
cd training
pip install -r requirements.txt
```

---

## Instalación y uso

### 1. Flashear el ESP32

1. Abre `firmware/main.cpp` en Arduino IDE
2. Selecciona la placa: `ESP32 Dev Module`
3. Selecciona el puerto COM correspondiente
4. Sube el código con el botón **Upload**

### 2. Conexiones de hardware

| Componente  | PIN ESP32 |
|-------------|-----------|
| MPU6050 SDA | GPIO 21   |
| MPU6050 SCL | GPIO 22   |
| MAX30102 SDA| GPIO 21   |
| MAX30102 SCL| GPIO 22   |
| Motor IZQ   | GPIO 14   |
| Motor DER   | GPIO 12   |

Ambos sensores comparten el bus I2C a 400 kHz.

### 3. Entrenar el modelo

1. Coloca tu archivo `dataset_posturas_sensores.csv` en `training/dataset/`
2. Asegúrate de que el CSV tenga las columnas: 
   `inclinacion_x, inclinacion_y, inclinacion_z, clase`
3. Ejecuta:

```bash
cd training
python train.py
```

4. Al terminar se genera `modelo_posturas_cnn1d.tflite` listo para 
   deployar en el ESP32.

---

## Clases del modelo

| ID | Clase              |
|----|--------------------|
| 0  | sentado_correcto   |
| 1  | sentado_encorvado  |
| 2  | parado_movimiento  |

---

## Umbrales configurables (firmware)

Dentro de `firmware/main.cpp` puedes ajustar:

```cpp
const float UMBRAL_MALA_POSTURA = 0.10; // AZ > 0.10g = encorvado
const float UMBRAL_SEDENTARISMO = 60.0; // BPM < 60 = alerta movimiento
```