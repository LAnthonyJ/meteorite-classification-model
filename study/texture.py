"""Descriptor shared with the competition trainer."""
import cv2
import numpy as np
from PIL import Image


def compute_texture_features(image):
    """Extract 21-dim handcrafted texture features from PIL RGB image."""
    image = image.resize((256, 256), Image.LANCZOS)
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY).astype(np.float64)
    feats = []

    # Multi-scale local variance (15 dims): 3 windows x 5 statistics
    for ws in [7, 15, 31]:
        mean = cv2.blur(gray, (ws, ws))
        mean_sq = cv2.blur(gray ** 2, (ws, ws))
        std = np.sqrt(np.maximum(mean_sq - mean ** 2, 0))
        feats.extend([float(np.mean(std)), float(np.std(std)),
                      float(np.percentile(std, 90)), float(np.percentile(std, 50)),
                      float(np.max(std))])

    # Global contrast (2 dims)
    feats.append(float(np.std(gray)))
    feats.append(float(np.max(gray) - np.min(gray)))

    # Gradient energy (2 dims)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gm = np.sqrt(gx ** 2 + gy ** 2)
    feats.extend([float(np.mean(gm)), float(np.std(gm))])

    # FFT high-frequency energy ratio (1 dim)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    h, w = mag.shape
    ch, cw = h // 2, w // 2
    r = min(h, w) // 4
    y, x = np.ogrid[:h, :w]
    mask = (y - ch) ** 2 + (x - cw) ** 2 > r ** 2
    feats.append(float((mag[mask] ** 2).sum() / ((mag ** 2).sum() + 1e-8)))

    # Histogram entropy (1 dim)
    hist, _ = np.histogram(gray, bins=32, range=(0, 256), density=True)
    hist = hist[hist > 0]
    feats.append(float(-np.sum(hist * np.log2(hist))))

    return np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
