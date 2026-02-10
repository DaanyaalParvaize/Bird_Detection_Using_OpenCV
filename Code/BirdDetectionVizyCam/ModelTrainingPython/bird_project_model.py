"""
/**
 * @file bird_classification_mobilenetv2.py
 * @brief Bird species classification using transfer learning with MobileNetV2.
 *
 * This script trains a deep learning image classification model on a
 * 20-class bird dataset using TensorFlow and Keras. The training is
 * performed in two stages:
 *  - Stage 1: Feature extraction with a frozen MobileNetV2 base model
 *  - Stage 2: Fine-tuning the top layers of MobileNetV2
 *
 * The trained model is evaluated, visualized, and finally exported
 * as a TensorFlow Lite (.tflite) model for deployment.
 *
 * @author Daanyaal
 * @date 2026
 */
"""

# ============================================================
# Imports
# ============================================================

import os
import tensorflow as tf
import matplotlib.pyplot as plt

# ============================================================
# Dataset Extraction & Inspection (Colab/Jupyter commands)
# ============================================================

# !unzip -q Bird_Data_Set_20.zip
# !ls -la
# !ls Bird_Data_Set_20/
# !ls Bird_Data_Set_20/ | head -20

print("Number of class folders:",
      len(os.listdir("Bird_Data_Set_20")))

# ============================================================
# Configuration Parameters
# ============================================================

/**
 * @brief Path to dataset directory.
 */
DATA_DIR = "Bird_Data_Set_20"

/**
 * @brief Target image size for MobileNetV2.
 */
img_size = (224, 224)

/**
 * @brief Batch size used during training.
 */
batch_size = 16

# ============================================================
# Dataset Loading
# ============================================================

/**
 * @brief Load training dataset with 80% split.
 */
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

/**
 * @brief Load validation dataset with 20% split.
 */
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

/**
 * @brief Extract class labels and count classes.
 */
class_names = train_ds.class_names
num_classes = len(class_names)

/**
 * @brief Optimize dataset pipeline using prefetching.
 */
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# ============================================================
# Model Definition – Stage 1 (Frozen Base Model)
# ============================================================

print("=== STAGE 1: Frozen base model (epochs 1–30) ===")

/**
 * @brief Load pre-trained MobileNetV2 without top classification layer.
 */
base_model = tf.keras.applications.MobileNetV2(
    input_shape=img_size + (3,),
    include_top=False,
    weights="imagenet"
)

/**
 * @brief Freeze base model weights.
 */
base_model.trainable = False

/**
 * @brief Define model input.
 */
inputs = tf.keras.Input(shape=img_size + (3,))

/**
 * @brief Apply data augmentation layers.
 */
x = tf.keras.layers.RandomFlip("horizontal")(inputs)
x = tf.keras.layers.RandomRotation(0.1)(x)
x = tf.keras.layers.RandomZoom(0.1)(x)

/**
 * @brief Preprocess input for MobileNetV2.
 */
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

/**
 * @brief Feature extraction using frozen base model.
 */
x = base_model(x, training=False)

/**
 * @brief Global pooling and classification head.
 */
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(
    num_classes, activation="softmax")(x)

/**
 * @brief Construct final Keras model.
 */
model = tf.keras.Model(inputs, outputs)

/**
 * @brief Compile model for Stage 1 training.
 */
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

/**
 * @brief Train classifier head with frozen backbone.
 */
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True
        )
    ]
)

# ============================================================
# Model Definition – Stage 2 (Fine-Tuning)
# ============================================================

print("\n=== STAGE 2: Fine-tune top layers (epochs 31–200) ===")

/**
 * @brief Unfreeze base model for fine-tuning.
 */
base_model.trainable = True

/**
 * @brief Freeze lower layers to avoid catastrophic forgetting.
 */
for layer in base_model.layers[:-20]:
    layer.trainable = False

/**
 * @brief Recompile model with lower learning rate.
 */
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

/**
 * @brief Continue training with fine-tuning.
 */
history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=170,
    initial_epoch=30,
    callbacks=[
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=20,
            restore_best_weights=True
        )
    ]
)

# ============================================================
# Combine Training Histories
# ============================================================

/**
 * @brief Merge Stage 1 and Stage 2 training histories.
 */
history = type('History', (), {})()
history.history = {}

for key in history1.history:
    history.history[key] = (
        history1.history[key] + history2.history[key]
    )

# ============================================================
# Training Visualization
# ============================================================

/**
 * @brief Plot training & validation loss and accuracy.
 */
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('Loss (Long Training)')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title('Accuracy (Controlled Overfitting)')
plt.legend()

plt.show()

# ============================================================
# Model Evaluation
# ============================================================

/**
 * @brief Evaluate final model on validation dataset.
 */
loss, acc = model.evaluate(val_ds)
print(f"Final validation accuracy: {acc:.3f}")

# ============================================================
# TensorFlow Lite Export
# ============================================================

/**
 * @brief Convert trained model to TensorFlow Lite format.
 */
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

/**
 * @brief Save model and labels for deployment.
 */
os.makedirs("export_birds_13_long", exist_ok=True)

with open("export_birds_13_long/model.tflite", "wb") as f:
    f.write(tflite_model)

with open("export_birds_13_long/labels.txt", "w") as f:
    for name in class_names:
        f.write(name + "\n")

print("Saved: export_birds_13_long/")
# !ls -la export_birds_13_long/
