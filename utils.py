import numpy as np
from PIL import Image, ImageOps, ImageFilter


def preprocess_canvas_to_mnist(
    canvas_rgba: np.ndarray,
    invert: bool = True,
    threshold: int = 60,
    blur_radius: float = 1.0
) -> np.ndarray:
    """
    Preprocessar canvas-ritning till MNIST-lik input.

    threshold: högre = tar bort fler små krokar (kan hjälpa 1 vs 2)
    blur_radius: lite blur kan minska "hack" i ritningen
    """

    img = Image.fromarray(canvas_rgba.astype(
        "uint8"), mode="RGBA").convert("L")
    img = ImageOps.autocontrast(img)

    if invert:
        img = ImageOps.invert(img)

    if blur_radius and blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))

    arr = np.array(img).astype(np.uint8)

    # Tröskling
    arr = np.where(arr > threshold, 255, 0).astype(np.uint8)

    if arr.max() == 0:
        return np.zeros((28, 28), dtype=np.float32)

    ys, xs = np.where(arr > 0)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()

    cropped = Image.fromarray(arr).crop((x0, y0, x1 + 1, y1 + 1))

    # Skala så att största sidan blir 20 pixlar
    w, h = cropped.size
    if w > h:
        new_w = 20
        new_h = max(1, int(round(h * (20 / w))))
    else:
        new_h = 20
        new_w = max(1, int(round(w * (20 / h))))

    cropped = cropped.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)

    # Lägg i mitten av 28x28
    canvas28 = Image.new("L", (28, 28), color=0)
    left = (28 - new_w) // 2
    top = (28 - new_h) // 2
    canvas28.paste(cropped, (left, top))

    out = np.array(canvas28).astype("float32") / 255.0
    return out


def to_ml_input(img_28x28: np.ndarray) -> np.ndarray:
    return img_28x28.reshape(1, -1)


def to_cnn_input(img_28x28: np.ndarray) -> np.ndarray:
    return img_28x28.reshape(1, 28, 28, 1)


def preview_28x28_uint8(img_28x28: np.ndarray) -> np.ndarray:
    return (img_28x28 * 255).astype(np.uint8)
