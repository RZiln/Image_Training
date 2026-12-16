import tensorflow as tf
import numpy as np
import json
import sys

IMG_SIZE = (224, 224)

# Load model
model = tf.keras.models.load_model("flower_model.keras")

# Load class names
with open("classes.json", "r") as f:
    class_names = json.load(f)

# Image filename supplied from command line
filename = sys.argv[1]

# Load image
img = tf.keras.utils.load_img(
    filename,
    target_size=IMG_SIZE
)

img_array = tf.keras.utils.img_to_array(img)

img_array = np.expand_dims(img_array, axis=0)

# Predict
predictions = model.predict(img_array, verbose=0)

best_index = np.argmax(predictions[0])

print("Prediction:", class_names[best_index])

print("\nProbabilities:")

for i, cls in enumerate(class_names):
    print(f"{cls:15} {predictions[0][i]*100:.2f}%")