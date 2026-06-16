import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib

import tensorflow as tf
from tensorflow.keras import layers, models

# ─────────────────────────────────────────────
# CONFIGURACIÓN GENERAL
# ─────────────────────────────────────────────
DATASET_PATH  = "dataset/dataset_posturas_sensores.csv"
MODEL_KERAS   = "modelo_posturas_cnn1d.keras"
MODEL_TFLITE  = "modelo_posturas_cnn1d.tflite"
SCALER_PATH   = "scaler.pkl"

FEATURES      = ["inclinacion_x", "inclinacion_y", "inclinacion_z"]
TARGET        = "clase"
CLASS_NAMES   = ["sentado_correcto", "sentado_encorvado", "parado_movimiento"]
NUM_CLASSES   = len(CLASS_NAMES)

WINDOW_SIZE   = 30      # muestras por ventana (= 0.6 s a 50 Hz)
EPOCHS        = 40
BATCH_SIZE    = 16
LEARNING_RATE = 0.001


# ─────────────────────────────────────────────
# 1. CARGA Y EXPLORACIÓN DEL DATASET
# ─────────────────────────────────────────────
print("=" * 50)
print("1. Cargando dataset...")
df = pd.read_csv(DATASET_PATH)

print(f"   Forma del dataset: {df.shape}")
print(f"   Distribución de clases:\n{df[TARGET].value_counts()}")
print(f"   Valores nulos:\n{df.isnull().sum()}")

X_raw = df[FEATURES].values
y_raw = df[TARGET].values


# ─────────────────────────────────────────────
# 2. VENTANEO DESLIZANTE (Sliding Window)
# ─────────────────────────────────────────────
def crear_ventanas(X, y, window_size):
    """
    Segmenta las señales en ventanas de tiempo superpuestas.
    La etiqueta de cada ventana es la clase de su última muestra.
    """
    X_windows, y_windows = [], []
    for i in range(len(X) - window_size):
        X_windows.append(X[i : i + window_size])
        y_windows.append(y[i + window_size - 1])
    return np.array(X_windows), np.array(y_windows)

print("\n2. Creando ventanas deslizantes...")
X_seq, y_seq = crear_ventanas(X_raw, y_raw, WINDOW_SIZE)
print(f"   X: {X_seq.shape}  |  y: {y_seq.shape}")


# ─────────────────────────────────────────────
# 3. DIVISIÓN DEL DATASET (70 / 15 / 15)
# ─────────────────────────────────────────────
print("\n3. Dividiendo en entrenamiento / validación / prueba...")
X_train, X_temp, y_train, y_temp = train_test_split(
    X_seq, y_seq, test_size=0.30, random_state=42, stratify=y_seq
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)
print(f"   Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")


# ─────────────────────────────────────────────
# 4. NORMALIZACIÓN (StandardScaler)
# ─────────────────────────────────────────────
print("\n4. Normalizando señales...")
num_samples, timesteps, num_features = X_train.shape
scaler = StandardScaler()

# Se ajusta SOLO sobre entrenamiento para evitar data leakage
scaler.fit(X_train.reshape(-1, num_features))

X_train = scaler.transform(X_train.reshape(-1, num_features)).reshape(-1, timesteps, num_features)
X_val   = scaler.transform(X_val.reshape(-1, num_features)).reshape(-1, X_val.shape[1], num_features)
X_test  = scaler.transform(X_test.reshape(-1, num_features)).reshape(-1, X_test.shape[1], num_features)

# Guardar scaler para usarlo en inferencia futura
joblib.dump(scaler, SCALER_PATH)
print(f"   Scaler guardado en: {SCALER_PATH}")


# ─────────────────────────────────────────────
# 5. DEFINICIÓN DEL MODELO CNN 1D
# ─────────────────────────────────────────────
print("\n5. Definiendo arquitectura CNN 1D...")
model = models.Sequential([
    layers.Input(shape=(WINDOW_SIZE, num_features)),

    # Bloque convolucional 1: extracción de patrones locales
    layers.Conv1D(filters=16, kernel_size=3, activation="relu"),
    layers.MaxPooling1D(pool_size=2),

    # Bloque convolucional 2: representaciones de mayor nivel
    layers.Conv1D(filters=32, kernel_size=3, activation="relu"),
    layers.GlobalAveragePooling1D(),

    # Clasificador
    layers.Dense(16, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(NUM_CLASSES, activation="softmax"),
], name="BioPost_CNN1D")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()


# ─────────────────────────────────────────────
# 6. ENTRENAMIENTO
# ─────────────────────────────────────────────
print("\n6. Entrenando el modelo...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
)

# Guardar modelo Keras completo
model.save(MODEL_KERAS)
print(f"   Modelo Keras guardado en: {MODEL_KERAS}")


# ─────────────────────────────────────────────
# 7. CURVAS DE ENTRENAMIENTO
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history["accuracy"],     label="Entrenamiento")
axes[0].plot(history.history["val_accuracy"], label="Validación")
axes[0].set_title("Accuracy por época")
axes[0].set_xlabel("Épocas")
axes[0].set_ylabel("Accuracy")
axes[0].legend(); axes[0].grid()

axes[1].plot(history.history["loss"],     label="Entrenamiento")
axes[1].plot(history.history["val_loss"], label="Validación")
axes[1].set_title("Loss por época")
axes[1].set_xlabel("Épocas")
axes[1].set_ylabel("Loss")
axes[1].legend(); axes[1].grid()

plt.tight_layout()
plt.savefig("curvas_entrenamiento.png", dpi=150)
plt.show()
print("   Gráfica guardada en: curvas_entrenamiento.png")


# ─────────────────────────────────────────────
# 8. EVALUACIÓN EN CONJUNTO DE PRUEBA
# ─────────────────────────────────────────────
print("\n8. Evaluando en conjunto de prueba...")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"   Accuracy: {test_acc:.4f}  |  Loss: {test_loss:.4f}")

y_pred_probs   = model.predict(X_test)
y_pred_classes = np.argmax(y_pred_probs, axis=1)

print("\n   Reporte de clasificación:")
print(classification_report(y_test, y_pred_classes, target_names=CLASS_NAMES))

print("   Matriz de confusión:")
print(confusion_matrix(y_test, y_pred_classes))


# ─────────────────────────────────────────────
# 9. CONVERSIÓN A TENSORFLOW LITE (int8)
# ─────────────────────────────────────────────
print("\n9. Convirtiendo a TensorFlow Lite con cuantización int8...")

def representative_dataset():
    """Genera muestras representativas para la cuantización int8."""
    for i in range(min(200, len(X_train))):
        sample = X_train[i].reshape(1, WINDOW_SIZE, num_features).astype(np.float32)
        yield [sample]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type  = tf.float32   # el ESP32 recibe float32
converter.inference_output_type = tf.float32

tflite_model = converter.convert()

with open(MODEL_TFLITE, "wb") as f:
    f.write(tflite_model)

size_kb = os.path.getsize(MODEL_TFLITE) / 1024
print(f"   Modelo TFLite guardado en: {MODEL_TFLITE}")
print(f"   Tamaño: {size_kb:.2f} KB")
print("\n✓ Proceso completado. Ejecuta convert_to_c_array.py para generar model.h")