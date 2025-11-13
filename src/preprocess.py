from PIL import Image, ImageFilter, ImageOps
import numpy as np

def preprocess_image(path, size=(224,224), equalize=True, denoise=True):
    """
    Read image (any format), convert to grayscale, resize, optional median denoise,
    optional histogram equalization, normalize to [0,1] and return shape (H,W,3).
    Uses Pillow so no opencv dependency required.
    """
    img = Image.open(path).convert("L")  # grayscale
    img = img.resize(size, Image.BILINEAR)

    if denoise:
        img = img.filter(ImageFilter.MedianFilter(size=3))

    if equalize:
        img = ImageOps.equalize(img)

    arr = np.array(img).astype("float32") / 255.0
    arr = np.stack([arr, arr, arr], axis=-1)  # 3-channel
    return arr
