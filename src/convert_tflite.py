import tensorflow as tf
import os

MODEL_PATH = "outputs/models/alz_model.h5"
OUTPUT_DIR = "outputs/models"
SAVED_DIR = os.path.join(OUTPUT_DIR, "saved_model_for_tflite")

os.makedirs(OUTPUT_DIR, exist_ok=True)

def convert_model():
    print("Clearing Keras session and loading model...")
    tf.keras.backend.clear_session()
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    # Export SavedModel using Keras 3 API (works well with converter)
    print("Exporting SavedModel to:", SAVED_DIR)
    model.export(SAVED_DIR)

    # Convert to TFLite (float) from SavedModel with SELECT_TF_OPS for local TF runtime
    print("Converting SavedModel to TFLite (float, SELECT_TF_OPS)...")
    converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_DIR)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS
    ]
    tflite_model = converter.convert()
    tflite_path = os.path.join(OUTPUT_DIR, "alz_model.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print("Saved:", tflite_path)

    # Convert quantized version (dynamic range)
    print("Converting quantized TFLite (dynamic range, SELECT_TF_OPS)...")
    converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_DIR)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS
    ]
    tflite_quant = converter.convert()
    quant_path = os.path.join(OUTPUT_DIR, "alz_model_quant.tflite")
    with open(quant_path, "wb") as f:
        f.write(tflite_quant)
    print("Saved:", quant_path)

if __name__ == "__main__":
    convert_model()
