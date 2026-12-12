"""Build the small pictures that web/test/watermark.test.mjs decodes.

Every picture is synthetic (gradients, blurred noise, shapes) and the whole
set is deterministic, so rerunning this file reproduces the committed bytes.

The watermarked ones follow the open "dwtDct" encoder (invisible-watermark,
imwatermark/maxDct.py) exactly, including how each pipeline calls it:
  sd1   uint8 BGR in, the 136 bits of b'StableDiffusionV1'
  sdxl  float32 BGR in 0..255 (OpenCV centres chroma at 0.5, not 128), 48 bits
  flux  the same with 46 bits

Needs numpy, opencv and PyWavelets.  Run: python ml/tests/make_web_fixtures.py
"""

from pathlib import Path

import cv2
import numpy as np
import pywt

OUT = Path(__file__).resolve().parents[2] / 'web' / 'test' / 'fixtures'
SIZE = 320
SCALE = 36
BLOCK = 4

SD1_BITS = [int(b) for ch in b'StableDiffusionV1' for b in f'{ch:08b}']
SDXL_BITS = [int(b) for b in '101100111110110010010000011110111011000110011110']
FLUX_BITS = [int(b) for b in '1010101111111010000111100111001111010100101110']


def embed(bgr, bits):
    """EmbedMaxDct.encode with scales [0, 36, 36]: only the U channel is used."""
    rows, cols = bgr.shape[0] // 4 * 4, bgr.shape[1] // 4 * 4
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)
    ca, (h, v, d) = pywt.dwt2(yuv[:rows, :cols, 1], 'haar')
    n = 0
    for i in range(ca.shape[0] // BLOCK):
        for j in range(ca.shape[1] // BLOCK):
            block = ca[i * BLOCK:(i + 1) * BLOCK, j * BLOCK:(j + 1) * BLOCK]
            pos = np.argmax(abs(block.flatten()[1:])) + 1
            r, c = pos // BLOCK, pos % BLOCK
            level = (abs(block[r][c]) // SCALE + 0.25 + 0.5 * bits[n % len(bits)]) * SCALE
            block[r][c] = level if block[r][c] >= 0 else -level
            n += 1
    # Upstream passes the detail bands swapped; kept so the pixels match.
    yuv[:rows, :cols, 1] = pywt.idwt2((ca, (v, h, d)), 'haar')
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def to_u8(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def noise(rng, sigma, shape=(SIZE, SIZE)):
    """Blurred noise rescaled to 0..1."""
    n = cv2.GaussianBlur(rng.random(shape).astype(np.float32), (0, 0), sigma)
    return (n - n.min()) / (n.max() - n.min())


def hills(seed):
    """Sky gradient, three layers of hills and a sun, BGR float32 0..255."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, SIZE, dtype=np.float32)[:, None, None]
    img = (1 - y) * np.float32([235, 190, 120]) + y * np.float32([200, 220, 245])
    img = np.broadcast_to(img, (SIZE, SIZE, 3)).copy()
    cv2.circle(img, (int(SIZE * 0.7), int(SIZE * 0.25)), 28, (170, 230, 250), -1, cv2.LINE_AA)
    x = np.arange(SIZE)
    for k, color in enumerate([(150, 140, 120), (90, 130, 100), (50, 110, 70)]):
        ridge = SIZE * (0.45 + 0.15 * k) + 22 * np.sin(x / (40 - 7 * k) + seed + k) + 30 * (noise(rng, 20, (1, SIZE))[0] - 0.5)
        mask = (np.arange(SIZE)[:, None] > ridge[None, :])[..., None]
        img = np.where(mask, np.float32(color) * (0.85 + 0.3 * noise(rng, 6)[..., None]), img)
    return cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 1.5, img.shape).astype(np.float32)


def blobs(seed):
    """Smooth colour field with a few anti-aliased shapes."""
    rng = np.random.default_rng(seed)
    img = np.stack([60 + 140 * noise(rng, s) for s in (30, 22, 40)], axis=-1)
    for _ in range(6):
        center = tuple(int(v) for v in rng.integers(40, SIZE - 40, 2))
        color = tuple(int(v) for v in rng.integers(40, 215, 3))
        if rng.random() < 0.5:
            cv2.circle(img, center, int(rng.integers(15, 60)), color, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, center, (center[0] + int(rng.integers(20, 90)), center[1] + int(rng.integers(20, 90))), color, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(img, (0, 0), 1.0) + rng.normal(0, 1.0, img.shape).astype(np.float32)


def marble(seed):
    """Veined texture, a stand-in for a close-up of stone or fabric."""
    rng = np.random.default_rng(seed)
    xs = np.arange(SIZE, dtype=np.float32)[None, :]
    veins = 0.5 + 0.5 * np.sin(xs / 9 + 14 * noise(rng, 18))
    img = veins[..., None] * np.float32([150, 175, 205]) + (1 - veins[..., None]) * np.float32([70, 90, 120])
    return cv2.GaussianBlur(img, (0, 0), 0.7) + rng.normal(0, 2, img.shape).astype(np.float32)


def stripes():
    """Strong repetition with a period of exactly one block: a hard case."""
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    img[:] = (130, 150, 110)
    img[:, ::4] = (60, 190, 140)
    img[::8, :] = (200, 90, 90)
    return img


def saturated():
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)]
    for i in range(SIZE // 16):
        for j in range(SIZE // 16):
            img[i * 16:(i + 1) * 16, j * 16:(j + 1) * 16] = colors[(i + 2 * j) % len(colors)]
    return img


def save_png(name, bgr):
    cv2.imwrite(str(OUT / name), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 9])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sd1 = embed(to_u8(hills(1)), SD1_BITS)
    save_png('sd1.png', sd1)
    save_png('sdxl.png', to_u8(embed(hills(2).astype(np.float32), SDXL_BITS)))
    save_png('flux.png', to_u8(embed(hills(3).astype(np.float32), FLUX_BITS)))
    cv2.imwrite(str(OUT / 'sd1-q90.jpg'), sd1, [cv2.IMWRITE_JPEG_QUALITY, 90])
    # Node has no JPEG decoder, so keep what a browser would decode from it.
    save_png('sd1-q90.png', cv2.imread(str(OUT / 'sd1-q90.jpg')))

    # Same kind of picture, a payload nobody knows.
    other = np.random.default_rng(9).integers(0, 2, 48).tolist()
    save_png('other-payload.png', to_u8(embed(blobs(4).astype(np.float32), other)))

    save_png('plain-hills.png', to_u8(hills(5)))
    save_png('plain-blobs.png', to_u8(blobs(6)))
    save_png('plain-marble.png', to_u8(marble(7)))
    save_png('flat.png', np.full((SIZE, SIZE, 3), (90, 140, 200), np.uint8))
    save_png('stripes.png', to_u8(stripes()))
    save_png('saturated.png', to_u8(saturated()))
    grey = cv2.cvtColor(to_u8(hills(8)), cv2.COLOR_BGR2GRAY)
    save_png('grey.png', cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))


if __name__ == '__main__':
    main()
