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
