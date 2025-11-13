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
