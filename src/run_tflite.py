import tensorflow as tf
import numpy as np
import cv2
import json
import sys
import os
from tensorflow.keras.applications.resnet50 import preprocess_input

MODEL_PATH = "outputs/models/alz_model_from_saved.tflite"
LABELS_PATH = "outputs/models/labels.json"

# Load labels (class_name -> index), invert to index -> class_name
with open(LABELS_PATH, "r") as f:
    labels = json.load(f)
idx_to_label = {v: k for k, v in labels.items()}

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

H, W = 224, 224

def preprocess(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (W, H))
    img = img.astype("float32")
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img

def predict(path):
    img = preprocess(path)

    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])[0]

    pred_idx = int(np.argmax(output))
    class_name = idx_to_label.get(pred_idx, str(pred_idx))
    confidence = float(output[pred_idx])

    phrases = {
        "AD": "Alzheimer's is present",
        "MCI": "Alzheimer's is mild",
        "CN": "No Alzheimer's",
    }

    print("\n==========================")
    print(" IMAGE:", path)
    print("==========================")
    print(" Prediction:", class_name, "-", phrases.get(class_name, class_name))
    print(" Confidence:", round(confidence, 4))
    print("==========================\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        script = os.path.relpath(__file__)
        print(f"Usage: python {script} <image_path>")
        sys.exit(1)

    predict(sys.argv[1])
