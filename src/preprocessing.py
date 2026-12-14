"""Turn uploaded bytes into the model's input, exactly as in training: RGB, /255, normalise with the exported stats."""
import io

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 40_000_000          # refuse decompression bombs
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "GIF", "TIFF", "MPO"}


class InvalidImage(ValueError):
    """Raised with a message that is safe to show to the user."""


def load_image(data: bytes) -> Image.Image:
    if not data:
        raise InvalidImage("The file is empty. Please choose an image.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Image.DecompressionBombError:
        raise InvalidImage("The image is too large to process.")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise InvalidImage("This file is not an image the app can read. Use a JPEG, PNG or WebP photo.")
    if img.format not in ALLOWED_FORMATS:
        raise InvalidImage(f"Unsupported image format ({img.format}). Use a JPEG, PNG or WebP photo.")
    img = ImageOps.exif_transpose(img)        # respect phone camera orientation
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)   # transparent areas become white, not black
    return img.convert("RGB")


def resize_to_input(img: Image.Image, size: int) -> Image.Image:
    """STL-10 images are already size x size and pass through unchanged (this keeps parity exact).
    Other photos: take the central square, then resize. This is an app-side choice for photos of other shapes."""
    w, h = img.size
    if (w, h) == (size, size):
        return img
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((size, size), Image.Resampling.BICUBIC)


def to_tensor(img: Image.Image, cfg) -> torch.Tensor:
    img = resize_to_input(img, cfg.input_size)
    x = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(cfg.mean).view(3, 1, 1)
    std = torch.tensor(cfg.std).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0)
