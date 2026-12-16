import tensorflow as tf
from tensorflow.keras import layers
import json

IMG_SIZE = (224, 224)

# Training dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    "data",
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=32
)

# Validation dataset
val_ds = tf.keras.utils.image_dataset_from_directory(
    "data",
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=32
)

# Save class names
class_names = train_ds.class_names

with open("classes.json", "w") as f:
    json.dump(class_names, f)

# Load pretrained model
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

num_classes = len(class_names)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(224, 224, 3)),
    layers.Rescaling(1./127.5, offset=-1),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)

loss, acc = model.evaluate(val_ds)

print(f"\nAccuracy: {acc:.2%}")

# Save trained model
model.save("flower_model.keras")

print("Model saved as flower_model.keras")
print("Classes saved as classes.json")