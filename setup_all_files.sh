#!/bin/bash
set -e

echo "Creating project files..."

mkdir -p src
mkdir -p outputs/models outputs/plots outputs/heatmaps outputs/explanations

# preprocess.py
cat > src/preprocess.py <<'PY'
import cv2
import numpy as np

def preprocess_image(path, size=(224,224), equalize=True, denoise=True):
    """
    Read grayscale MRI, resize, denoise, histogram equalize, normalize to [0,1],
    and return 3-channel float32 array shape (H,W,3).
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    if denoise:
        img = cv2.medianBlur(img, 3)
    if equalize:
        img = cv2.equalizeHist(img)
    img = img.astype("float32") / 255.0
    img = np.stack([img, img, img], axis=-1)
    return img
PY

# train.py (small-dataset friendly, 3-class setup)
cat > src/train.py <<'PY'
#!/usr/bin/env python3
import os, sys, json, traceback
print(">>> train.py starting", flush=True)
try:
    import numpy as np
    import matplotlib.pyplot as plt
    import tensorflow as tf
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
    from tensorflow.keras.models import Model
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.optimizers import Adam
    from sklearn.metrics import classification_report, confusion_matrix
    import seaborn as sns
except Exception as e:
    print("IMPORT ERROR:", e)
    traceback.print_exc()
    sys.exit(1)

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
IMG_SIZE = (224,224)
BATCH = 2      # small for few images
EPOCHS = 3     # quick test; increase later
LR = 1e-4

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

if not os.path.exists(DATA_DIR):
    print("ERROR: data/ directory not found. Create data/<class>/ and add images.")
    sys.exit(1)

subdirs = [d for d in sorted(os.listdir(DATA_DIR)) if os.path.isdir(os.path.join(DATA_DIR,d))]
print("Detected class folders:", subdirs)
total = 0
for s in subdirs:
    files = [f for f in os.listdir(os.path.join(DATA_DIR,s)) if f.lower().endswith(('.jpg','.png','.jpeg'))]
    print(f" - {s}: {len(files)} images")
    total += len(files)
print("Total images found:", total)
if total == 0:
    print("No images found. Add images to data/<class>/ and rerun.")
    sys.exit(1)

datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

try:
    train_gen = datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH, class_mode='categorical', subset='training', shuffle=True)
    val_gen = datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH, class_mode='categorical', subset='validation', shuffle=False)
    print("Train batches:", len(train_gen), "Val batches:", len(val_gen))
except Exception as e:
    print("Error creating generators:", e)
    traceback.print_exc()
    sys.exit(1)

def build_model(num_classes):
    base = ResNet50(weights="imagenet", include_top=False, input_shape=(*IMG_SIZE,3))
    base.trainable = False
    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(0.3)(x)
    out = Dense(num_classes, activation='softmax')(x)
    return Model(inputs=base.input, outputs=out)

try:
    num_classes = len(train_gen.class_indices)
    print("Class indices:", train_gen.class_indices)
    model = build_model(num_classes=num_classes)
    model.compile(optimizer=Adam(LR), loss='categorical_crossentropy', metrics=['accuracy'])
    print("Model compiled; starting training...")
    hist = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, verbose=1)
    model_path = os.path.join(MODEL_DIR, "alz_model.h5")
    model.save(model_path)
    print("Saved model to:", model_path)
    labels_path = os.path.join(MODEL_DIR, "labels.json")
    with open(labels_path, "w") as f:
        json.dump(train_gen.class_indices, f)
    print("Saved labels mapping to:", labels_path)

    # save plots
    plt.figure(); plt.plot(hist.history.get('loss',[]), label='train_loss'); plt.plot(hist.history.get('val_loss',[]), label='val_loss'); plt.legend(); plt.savefig(os.path.join(PLOTS_DIR,'loss.png')); plt.close()
    plt.figure(); plt.plot(hist.history.get('accuracy',[]), label='train_acc'); plt.plot(hist.history.get('val_accuracy',[]), label='val_acc'); plt.legend(); plt.savefig(os.path.join(PLOTS_DIR,'accuracy.png')); plt.close()
    print("Saved training plots in", PLOTS_DIR)

    # evaluation (small)
    try:
        val_gen.reset()
        preds = model.predict(val_gen, verbose=0)
        y_pred = preds.argmax(axis=1)
        y_true = val_gen.classes
        labels = list(val_gen.class_indices.keys())
        report = classification_report(y_true, y_pred, target_names=labels, digits=4)
        with open(os.path.join(OUTPUT_DIR,'report.txt'), 'w') as f:
            f.write(report)
        print("Saved classification report to outputs/report.txt")
    except Exception as ee:
        print("Evaluation step failed:", ee)
        traceback.print_exc()

except Exception as e:
    print("TRAINING ERROR:", e)
    traceback.print_exc()
    sys.exit(1)

print(">>> train.py finished successfully")
PY

# gradcam.py
cat > src/gradcam.py <<'PY'
import tensorflow as tf
import numpy as np
import cv2
import os

def find_last_conv_layer(model):
    for l in reversed(model.layers):
        if 'conv' in l.name:
            return l.name
    for l in reversed(model.layers):
        try:
            if len(l.output_shape) == 4:
                return l.name
        except Exception:
            continue
    raise RuntimeError("No conv layer found")

def make_gradcam(model, img_array, layer_name=None):
    if layer_name is None:
        layer_name = find_last_conv_layer(model)
    grad_model = tf.keras.models.Model([model.inputs], [model.get_layer(layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_array)
        pred_index = tf.argmax(preds[0])
        loss = preds[:, pred_index]
    grads = tape.gradient(loss, conv_outputs)[0]
    weights = tf.reduce_mean(grads, axis=(0,1))
    cam = np.zeros(conv_outputs.shape[1:3], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * conv_outputs[0, :, :, i]
    cam = np.maximum(cam, 0)
    cam = cam / (np.max(cam) + 1e-8)
    cam = cv2.resize(cam.numpy(), (img_array.shape[2], img_array.shape[1]))
    return cam

def save_gradcam_overlay(original_img_path, cam, out_path):
    orig = cv2.imread(original_img_path)
    if orig is None:
        from PIL import Image
        orig = cv2.cvtColor(np.array(Image.open(original_img_path)), cv2.COLOR_RGB2BGR)
    orig = cv2.resize(orig, (cam.shape[1], cam.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap, 0.5, orig, 0.5, 0)
    cv2.imwrite(out_path, overlay)
PY

# demo.py
cat > src/demo.py <<'PY'
import os, json, argparse, numpy as np
from tensorflow.keras.models import load_model
from src.preprocess import preprocess_image
from src.gradcam import make_gradcam, save_gradcam_overlay

MODEL_DIR = os.path.join("outputs","models")
MODEL_PATH = os.path.join(MODEL_DIR, "alz_model.h5")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.json")
HEAT_DIR = os.path.join("outputs","heatmaps")
EXPL_DIR = os.path.join("outputs","explanations")
os.makedirs(HEAT_DIR, exist_ok=True)
os.makedirs(EXPL_DIR, exist_ok=True)

def load_labels(labels_path=LABELS_PATH):
    if os.path.exists(labels_path):
        with open(labels_path, "r") as f:
            class_indices = json.load(f)
        labels = [None]*len(class_indices)
        for name, idx in class_indices.items():
            labels[int(idx)] = name
        return labels
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default=MODEL_PATH)
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError("Model not found. Run train.py first.")

    labels = load_labels()
    model = load_model(args.model)

    img = preprocess_image(args.image)
    x = np.expand_dims(img, axis=0)
    pred = model.predict(x)[0]
    idx = int(pred.argmax())
    conf = float(pred[idx])
    label = labels[idx] if labels else str(idx)

    print(f"Prediction: {label}  Confidence: {conf:.4f}")

    basename = os.path.basename(args.image)
    expl_path = os.path.join(EXPL_DIR, basename + ".txt")
    with open(expl_path, "w") as f:
        f.write(f"Prediction: {label}\nConfidence: {conf:.4f}\n")
        f.write("Note: Use rag_explain.py to generate detailed evidence-backed explanations.\n")
    print("Saved explanation to:", expl_path)

    try:
        cam = make_gradcam(model, x)
        heatpath = os.path.join(HEAT_DIR, basename + "_gradcam.jpg")
        save_gradcam_overlay(args.image, cam, heatpath)
        print("Saved Grad-CAM to:", heatpath)
    except Exception as e:
        print("Grad-CAM failed:", e)

if __name__ == "__main__":
    main()
PY

# convert_tflite.py
cat > src/convert_tflite.py <<'PY'
import os
import tensorflow as tf
MODEL_PATH = os.path.join("outputs","models","alz_model.h5")
OUT_PATH = os.path.join("outputs","models","alz_model.tflite")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Run train.py first to create the .h5 model")
model = tf.keras.models.load_model(MODEL_PATH)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open(OUT_PATH, "wb") as f:
    f.write(tflite_model)
print("Saved TFLite model to", OUT_PATH)
PY

# pi_infer.py placeholder
cat > src/pi_infer.py <<'PY'
# Placeholder for Raspberry Pi inference (use after convert_tflite.py)
print("pi_infer.py placeholder. Convert model to TFLite and copy to Raspberry Pi to use this.")
PY

# requirements.txt
cat > requirements.txt <<'PY'
tensorflow
numpy
opencv-python
matplotlib
seaborn
scikit-learn
pillow
PY

# README.md
cat > README.md <<'PY'
# Alzheimer MRI CNN - Project (3-class, ECE-oriented)

## Quick start (small test)
1. Create virtualenv:
   python3 -m venv venv
   source venv/bin/activate

2. Install (may take a few minutes for tensorflow):
   pip install -r requirements.txt

3. Put sample images in:
   data/CN/        (NonDemented)
   data/MCI/       (VeryMildDemented)
   data/AD/        (MildDemented + ModerateDemented)

4. Run quick train (small dataset friendly):
   python3 src/train.py

5. Run demo on one image:
   python3 src/demo.py --image data/CN/nonDem_001.jpg

6. Convert to TFLite (optional):
   python3 src/convert_tflite.py

## Notes
- This project is setup for a quick local test on a laptop. For real training use more images per class and increase EPOCHS and BATCH.
- No frontend required — outputs (heatmaps, explanations, model files) are saved to the outputs/ folder.
PY

echo "Setup script finished. Files created under src/ and outputs/."
