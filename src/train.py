#!/usr/bin/env python3
import os, sys, json, traceback
print(">>> train.py starting", flush=True)
try:
    import numpy as np
    import matplotlib.pyplot as plt
    import tensorflow as tf
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.applications.resnet50 import preprocess_input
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
BATCH = 1      # safe for tiny dataset
EPOCHS = 3     # quick test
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

# dynamic validation split: disable for very small datasets
AUTO_VALIDATION_SPLIT = 0.2
val_split = 0.0 if total < 20 else AUTO_VALIDATION_SPLIT

datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=val_split
)

try:
    train_gen = datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH, class_mode='categorical', subset='training', shuffle=True)
    val_gen = None
    if val_split > 0:
        val_gen = datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH, class_mode='categorical', subset='validation', shuffle=False)
        if val_gen.n == 0:
            print("Warning: validation generator produced 0 images. Disabling validation for this run.")
            val_gen = None
    print("Train batches:", len(train_gen), "Val batches:", (len(val_gen) if val_gen is not None else 0))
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
    if val_gen is not None:
        hist = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, verbose=1)
    else:
        print("Running training WITHOUT validation (dataset too small).")
        hist = model.fit(train_gen, epochs=EPOCHS, verbose=1)
    try:
        for layer in model.layers[-40:]:
            layer.trainable = True
        model.compile(optimizer=Adam(1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
        from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
        ckpt_path = os.path.join(MODEL_DIR, "best.h5")
        callbacks = [EarlyStopping(patience=5, restore_best_weights=True), ModelCheckpoint(ckpt_path, monitor='val_accuracy', save_best_only=True)]
        if val_gen is not None:
            hist_ft = model.fit(train_gen, validation_data=val_gen, epochs=15, callbacks=callbacks, verbose=1)
        else:
            hist_ft = model.fit(train_gen, epochs=10, callbacks=callbacks, verbose=1)
    except Exception as _fine:
        print("Fine-tuning skipped:", _fine)

    model_path = os.path.join(MODEL_DIR, "alz_model.h5")
    model.save(model_path)
    print("Saved model to:", model_path)
    labels_path = os.path.join(MODEL_DIR, "labels.json")
    with open(labels_path, "w") as f:
        json.dump(train_gen.class_indices, f)
    print("Saved labels mapping to:", labels_path)

    # save plots
    plt.figure(); plt.plot(hist.history.get('loss',[]), label='train_loss'); plt.plot(hist.history.get('val_loss',[]), label='val_loss' if 'val_loss' in hist.history else ''); plt.legend(); plt.savefig(os.path.join(PLOTS_DIR,'loss.png')); plt.close()
    plt.figure(); plt.plot(hist.history.get('accuracy',[]), label='train_acc'); plt.plot(hist.history.get('val_accuracy',[]), label='val_acc' if 'val_accuracy' in hist.history else ''); plt.legend(); plt.savefig(os.path.join(PLOTS_DIR,'accuracy.png')); plt.close()
    print("Saved training plots in", PLOTS_DIR)

    # evaluation (best-effort)
    try:
        if val_gen is not None:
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
