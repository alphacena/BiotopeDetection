"""Reads and writes image files.

Photos and channel images (rgb.png, nir.png, dem.png, ...) go through OpenCV,
which is faster. Label masks are palette PNGs (label ids as pixel values plus
a colour table, so they show in colour in any viewer); OpenCV can neither read
their raw ids nor write palettes, so masks go through Pillow.

All colour arrays are in RGB order; the OpenCV calls convert from and to its
BGR order.
"""

import io
import pathlib
import struct

import cv2
import numpy as np
from PIL import Image

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png_size(path):
    """Reads the size of a PNG from its header without decoding it.

    Args:
        path: PNG file.

    Returns:
        Tuple (height, width).

    Raises:
        ValueError: The file is no PNG.
    """
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] != PNG_SIGNATURE:
        raise ValueError(f"{path} is no PNG")
    w, h = struct.unpack(">II", head[16:24])
    return h, w


def read_image(path):
    """Reads a photo or channel image.

    Args:
        path: Image file.

    Returns:
        Array (H, W) for grey, (H, W, 3) RGB or (H, W, 4) RGBA images.

    Raises:
        OSError: The file is missing or cannot be decoded.
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise OSError(f"cannot read image {path}")
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return img


def to_bgr(arr):
    """Converts a grey, RGB or RGBA array to OpenCV channel order.

    Args:
        arr: Image array.

    Returns:
        Array in OpenCV order.
    """
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    return arr


def encode_png(arr, compress_level=6):
    """Encodes a photo or channel image as PNG.

    Args:
        arr: Grey, RGB or RGBA uint8 array.
        compress_level: zlib level 0 (fastest) to 9 (smallest).

    Returns:
        PNG bytes.
    """
    ok, buf = cv2.imencode(
        ".png", to_bgr(arr), [cv2.IMWRITE_PNG_COMPRESSION, compress_level]
    )
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()


def encode_jpeg(arr, quality=90):
    """Encodes a photo as JPEG.

    Args:
        arr: Grey or RGB uint8 array.
        quality: JPEG quality 0 to 100.

    Returns:
        JPEG bytes.
    """
    ok, buf = cv2.imencode(
        ".jpg", to_bgr(arr), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def write_image(path, arr, compress_level=6):
    """Writes a photo or channel image as PNG.

    The format does not depend on the file name, so temporary names like
    rgb.png.part work.

    Args:
        path: Target file.
        arr: Grey, RGB or RGBA uint8 array.
        compress_level: zlib level 0 (fastest) to 9 (smallest).
    """
    pathlib.Path(path).write_bytes(encode_png(arr, compress_level))


def halve(arr):
    """Halves an image by averaging 2 x 2 pixel blocks.

    An odd last row or column is averaged on its own (like Pillow's
    reduce(2)), so the result has ceil(H / 2) x ceil(W / 2) pixels.

    Args:
        arr: Image array (H, W) or (H, W, C).

    Returns:
        Halved array.
    """
    h, w = arr.shape[:2]
    if h % 2 or w % 2:
        arr = cv2.copyMakeBorder(arr, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
    return cv2.resize(
        arr, ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA
    )


def read_mask(path):
    """Reads the label ids of a palette mask.

    Args:
        path: Mask PNG.

    Returns:
        uint8 array (H, W) of label ids.
    """
    with Image.open(path) as im:
        return np.asarray(im)


def mask_image(mask, palette):
    """Builds a palette image from label ids.

    Args:
        mask: uint8 array (H, W) of label ids.
        palette: Flat list of 256 x RGB values.

    Returns:
        PIL image in "P" mode.
    """
    img = Image.fromarray(np.ascontiguousarray(mask), mode="P")
    img.putpalette(palette)
    return img


def encode_mask(mask, palette, transparency=None, compress_level=6):
    """Encodes label ids as palette PNG.

    Args:
        mask: uint8 array (H, W) of label ids.
        palette: Flat list of 256 x RGB values.
        transparency: Optional alpha per palette entry (bytes).
        compress_level: zlib level 0 (fastest) to 9 (smallest).

    Returns:
        PNG bytes.
    """
    kw = {} if transparency is None else {"transparency": transparency}
    buf = io.BytesIO()
    mask_image(mask, palette).save(
        buf, format="PNG", compress_level=compress_level, **kw
    )
    return buf.getvalue()


def write_mask(path, mask, palette, compress_level=9):
    """Writes label ids as palette PNG.

    The format does not depend on the file name, so temporary names like
    mask.png.part work.

    Args:
        path: Target file.
        mask: uint8 array (H, W) of label ids.
        palette: Flat list of 256 x RGB values.
        compress_level: zlib level 0 (fastest) to 9 (smallest).
    """
    pathlib.Path(path).write_bytes(
        encode_mask(mask, palette, compress_level=compress_level)
    )
