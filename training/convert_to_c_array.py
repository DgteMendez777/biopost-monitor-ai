"""
BioPost-Monitor AI — Conversión de modelo TFLite a array C
===========================================================
Convierte el archivo .tflite generado por train.py en un header
de C++ (model.h) que puede ser incluido directamente en el firmware
del ESP32 con TensorFlow Lite for Microcontrollers.

Uso:
    Ejecutar DESPUÉS de train.py:
        python convert_to_c_array.py

Salida:
    ../firmware/model.h
"""

import os

MODEL_TFLITE = "modelo_posturas_cnn1d.tflite"
OUTPUT_HEADER = "../firmware/model.h"

print("=" * 50)
print("Convirtiendo modelo TFLite a array C...")

if not os.path.exists(MODEL_TFLITE):
    raise FileNotFoundError(
        f"No se encontró '{MODEL_TFLITE}'.\n"
        "Ejecuta primero: python train.py"
    )

with open(MODEL_TFLITE, "rb") as f:
    model_bytes = f.read()

# ─────────────────────────────────────────────
# Generar el contenido del header
# ─────────────────────────────────────────────
hex_values = ", ".join(f"0x{b:02x}" for b in model_bytes)
array_size = len(model_bytes)

header_content = f"""\
// model.h — Generado automáticamente por convert_to_c_array.py
// BioPost-Monitor AI | Robótica I (COM480) — USFX 2026
//
// Modelo CNN 1D cuantizado (int8) para clasificación de posturas.
// Clases: 0=sentado_correcto | 1=sentado_encorvado | 2=parado_movimiento
//
// Tamaño del modelo: {array_size / 1024:.2f} KB ({array_size} bytes)
// NO EDITAR manualmente — regenerar con convert_to_c_array.py

#ifndef MODEL_H
#define MODEL_H

#include <stdint.h>

// Alineación requerida por TensorFlow Lite for Microcontrollers
alignas(8) const unsigned char g_model[] = {{
    {hex_values}
}};

const unsigned int g_model_len = {array_size};

#endif  // MODEL_H
"""

os.makedirs(os.path.dirname(OUTPUT_HEADER), exist_ok=True)

with open(OUTPUT_HEADER, "w") as f:
    f.write(header_content)

print(f"   Bytes procesados : {array_size}")
print(f"   Tamaño del modelo: {array_size / 1024:.2f} KB")
print(f"   Header generado  : {OUTPUT_HEADER}")
print("\n✓ Listo. Incluye model.h en tu firmware con: #include \"model.h\"")