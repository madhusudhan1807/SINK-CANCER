# skin_cancer_classifier.py
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import cv2

# --------------------------
# Config
# --------------------------
IMG_SIZE = (224, 224)     # EfficientNetB0 default is 224
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE
SEED = 123
EPOCHS = 12
DATA_DIR = "data"         # root with train/val/test subfolders

# --------------------------
# Load dataset (directory structure)
# --------------------------
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATA_DIR, "train"),
    labels="inferred",
    label_mode="binary",
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATA_DIR, "val"),
    labels="inferred",
    label_mode="binary",
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=False,
    seed=SEED
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATA_DIR, "test"),
    labels="inferred",
    label_mode="binary",
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=False
)

# Prefetch for performance
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# --------------------------
# Data augmentation + preprocessing
# --------------------------
data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ],
    name="data_augmentation",
)

preprocess_input = tf.keras.applications.efficientnet.preprocess_input

# --------------------------
# Build model (transfer learning)
# --------------------------
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    weights="imagenet"
)
base_model.trainable = False  # freeze initially

inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = data_augmentation(inputs)
x = preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = keras.Model(inputs, outputs, name="skin_cancer_effnetb0")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy", keras.metrics.AUC(name="auc")]
)

model.summary()

# --------------------------
# Train (phase 1: top model)
# --------------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# --------------------------
# Fine-tune (unfreeze some layers)
# --------------------------
base_model.trainable = True
# Unfreeze from a certain layer to fine-tune (tune as needed)
fine_tune_at = 200  # layer index; experiment with this

for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy", keras.metrics.AUC(name="auc")]
)

fine_tune_epochs = 6
total_epochs = EPOCHS + fine_tune_epochs

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=total_epochs,
    initial_epoch=history.epoch[-1]
)

# --------------------------
# Evaluate on test set
# --------------------------
results = model.evaluate(test_ds)
print("Test results (loss, acc, auc):", results)

# --------------------------
# Save the model
# --------------------------
model.save("skin_cancer_effnetb0.h5")

# --------------------------
# Inference helper
# --------------------------
def load_and_prep_image(path, img_size=IMG_SIZE):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, img_size)
    img = tf.cast(img, tf.float32)
    img = preprocess_input(img)  # scale like ImageNet
    return img

def predict_image(path, model):
    img = load_and_prep_image(path)
    img_batch = tf.expand_dims(img, axis=0)
    pred = model.predict(img_batch)[0,0]
    return pred  # probability [0..1]

# Example:
# p = predict_image("some_image.jpg", model)
# print("malignant probability:", p)

# --------------------------
# Grad-CAM for explainability
# --------------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name="top_conv"):
    # img_array: preprocessed image batch shape (1, H, W, 3)
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]  # for binary sigmoid

    grads = tape.gradient(loss, conv_outputs)
    # mean intensity of the gradient over each feature map channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()
    heatmap = cv2.resize(heatmap, (IMG_SIZE[1], IMG_SIZE[0]))
    return heatmap

def overlay_heatmap_on_image(img_path, heatmap, alpha=0.4, cmap=cv2.COLORMAP_JET):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cmap)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)
    return overlay

# Example usage:
# img_path = "some_image.jpg"
# img_arr = tf.expand_dims(load_and_prep_image(img_path), 0)
# heatmap = make_gradcam_heatmap(img_arr, model, last_conv_layer_name="top_conv")
# overlay = overlay_heatmap_on_image(img_path, heatmap)
# plt.imshow(overlay); plt.axis('off'); plt.show()
