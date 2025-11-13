import numpy as np
from PIL import Image
import matplotlib.cm as cm
import tensorflow as tf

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
    """
    img_array: numpy array shape (1,H,W,3) float32
    returns: cam as 2D float32 array scaled [0,1] sized (H,W)
    """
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
    cam = tf.image.resize(cam[..., np.newaxis], (img_array.shape[1], img_array.shape[2])).numpy().squeeze()
    return cam

def save_gradcam_overlay(original_img_path, cam, out_path, alpha=0.5):
    """
    overlay cam (2D [0,1]) on original image and save. Uses Pillow and matplotlib colormap.
    """
    orig = Image.open(original_img_path).convert("RGB")
    orig = orig.resize((cam.shape[1], cam.shape[0]), Image.BILINEAR)

    # Convert cam to RGB using a colormap
    cmap = cm.get_cmap('jet')
    cam_rgba = cmap(cam)  # H,W,4 (float 0..1)
    cam_rgb = (cam_rgba[..., :3] * 255).astype('uint8')
    cam_img = Image.fromarray(cam_rgb)

    # Blend
    overlay = Image.blend(orig, cam_img, alpha=alpha)
    overlay.save(out_path)
