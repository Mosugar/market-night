"""A real Christmas market photo, from dusk to night, one lamp at a time."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_engine"))
import cv2                                                    # noqa: E402
import numpy as np                                            # noqa: E402
from PIL import Image, ImageDraw, ImageFont                   # noqa: E402
from studio import FONTS, H, VIEW_H, W, Glyphs, ease, glow, run  # noqa: E402

SECONDS = 16
G = Glyphs(" .:-=+*#%@/\\|_'`", cw=7, ch=9, size=11, height=H)
COLS, ROWS = G.cols, G.rows
RAMP = " .:-=+*#%@"
rng = np.random.default_rng(24)

# ---------- reading the photo ----------
PHOTO = cv2.imread(str(HERE / "source/market.png"))[:, :, ::-1]
PHOTO = PHOTO.astype(np.float32) / 255
PH, PW = PHOTO.shape[:2]
LUMA = PHOTO.mean(-1)


def find_lamps():
    """Every small bright dot is a bulb."""
    sharp = LUMA - cv2.GaussianBlur(LUMA, (0, 0), 4)
    dots = ((LUMA > 0.55) & (sharp > 0.08)).astype(np.uint8)
    n, label = cv2.connectedComponents(dots, connectivity=8)
    grow = cv2.dilate(dots, np.ones((5, 5), np.uint8))
    return n - 1, label, grow


def find_sky():
    dark = (LUMA < 0.1).astype(np.uint8)
    dark[int(PH * 0.6):] = 0
    _, part = cv2.connectedComponents(dark)
    top = np.unique(part[:4])
    sky = np.isin(part, top[top > 0]).astype(np.float32)
    return cv2.GaussianBlur(sky, (0, 0), 6)


LAMPS, LABEL, AROUND = find_lamps()
SKY = find_sky()[..., None]
UNLIT = cv2.inpaint((PHOTO * 255).astype(np.uint8), AROUND, 4,
                    cv2.INPAINT_TELEA).astype(np.float32) / 255
GLOW = np.clip(PHOTO - UNLIT, 0, 1)          # what each bulb adds
DUSK = UNLIT * 0.4 * np.array([0.6, 0.75, 1.3], np.float32)

# when does each lamp switch on? a wave from left to right, with chance
ys, xs = np.nonzero(LABEL)
centre = np.zeros(LAMPS + 1)
np.add.at(centre, LABEL[ys, xs], xs / PW)
size = np.bincount(LABEL[ys, xs], minlength=LAMPS + 1)
centre /= np.maximum(size, 1)
ON = 2.5 + 9.5 * (0.55 * centre + 0.45 * rng.random(LAMPS + 1)) ** 1.3
ON[0] = 99
FLICKER = rng.uniform(0, 6.28, LAMPS + 1)


# ---------- light at time t ----------
def sky_color(t):
    dusk = np.array([0.10, 0.13, 0.30]), np.array([0.32, 0.22, 0.38])
    night = np.array([0.01, 0.015, 0.04]), np.array([0.03, 0.035, 0.08])
    k = float(ease(t, 2.0, 10.0))
    top = dusk[0] + (night[0] - dusk[0]) * k
    low = dusk[1] + (night[1] - dusk[1]) * k
    g = np.linspace(0, 1, PH)[:, None, None] ** 0.8
    return top + (low - top) * g


def scene(t):
    since = t - ON
    lit = np.clip(since / 0.15, 0, 1)
    lit = lit * (1 + 2.5 * np.exp(-np.maximum(since, 0) * 5))   # ignition
    lit *= 0.85 + 0.15 * np.sin(FLICKER + t * 9)
    lit[0] = 0
    share = (since > 0).sum() / LAMPS
    base = DUSK + (UNLIT - DUSK) * share ** 0.7
    sky = SKY * (1 - ease(t, 8.0, 12.0))           # night: the real sky
    base = base * (1 - sky) + sky_color(t) * sky
    return base + GLOW * lit[LABEL][..., None], int((since > 0).sum())


def away(t):
    """0: photo on top, code below. 1: full screen, the code slides away."""
    return float(ease(t, 4.0, 5.4) - ease(t, 12.4, 13.8))


def view(t):
    """Flat at first, then turned 90° so the wide photo fills the phone."""
    k = away(t)
    flat = max(W / PW, VIEW_H / PH)               # fills the top area
    tall = max(H / PW, W / PH) * 1.01
    scale = (flat + (tall - flat) * k) * (1 + 0.06 * ease(t, 5.4, 12.4) * k)
    centre = VIEW_H / 2 + (H / 2 - VIEW_H / 2) * k
    M = cv2.getRotationMatrix2D((PW / 2, PH / 2), 90 * k, scale / 2)
    M[:, 2] += (W / 4 - PW / 2, centre / 2 - PH / 2)
    return M


def appear(t):
    """Characters fade in at the start and scatter away at the end."""
    x = np.arange(COLS)[None, :] / COLS
    chance = np.random.default_rng(3).random((ROWS, COLS))
    start = ease(t, 0, 1.3) * 1.5 - (1 - x) * 0.5
    end = 1 - ease(t, 14.9, 16)
    return ((chance < start) & (chance < end)).astype(np.float32)


# ---------- drawing it in characters ----------
EDGES = np.array([G.ids(c)[0] for c in "-\\|/"])


def characters(cells):
    luma = cells.mean(-1).astype(np.float32)
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1)
    idx = G.ramp(np.clip(luma * 1.6, 0, 1), RAMP)
    strong = np.hypot(gx, gy) > 0.75
    angle = ((np.arctan2(gy, gx) + np.pi / 8) % np.pi) // (np.pi / 4)
    idx[strong] = EDGES[(angle[strong].astype(int) + 2) % 4]
    return idx


def snow(t, idx, col):
    n = int(900 * ease(t, 6, 11))
    if n == 0:
        return
    r = np.random.default_rng(5)
    x0, y0, speed, phase = r.random((4, 900))[:, :n]
    y = (y0 + t * (0.05 + 0.08 * speed)) % 1
    x = (x0 + 0.03 * np.sin(t * 1.3 + phase * 6) + 0.02 * t) % 1
    cx, cy = (x * COLS).astype(int), (y * ROWS).astype(int)
    idx[cy, cx] = G.ids("*")[0]
    col[cy, cx] = np.maximum(col[cy, cx], 0.9)


HUD = ImageFont.truetype(FONTS / "JetBrainsMono-Regular.ttf", 24)


def hud(img, t, lamps, bottom):
    layer = Image.new("L", (W, H))
    pen = ImageDraw.Draw(layer)
    clock = 16 * 60 + 40 + t * 9                     # 16:40 -> 19:04
    pen.text((W - 40, 44), f"t {t:05.2f}s", 230, HUD, anchor="rm")
    pen.ellipse((W - 205, 38, W - 193, 50), fill=230)
    pen.text((40, bottom - 120), "@mosugar.dev", 230, HUD)
    pen.text((40, bottom - 84),
             f"lamps on {lamps:>5,}    {int(clock // 60):02d}:"
             f"{int(clock % 60):02d}    -2°C", 200, HUD)
    m = np.asarray(layer, np.float32)[..., None] / 255
    return np.clip(img * (1 - m * 0.6) + 255 * m, 0, 255)


def frame(t):
    pic, lamps = scene(t)
    pic = pic.astype(np.float32)
    half = cv2.warpAffine(pic, view(t), (W // 2, H // 2),
                          flags=cv2.INTER_AREA)
    cells = cv2.resize(half, (COLS, ROWS), interpolation=cv2.INTER_AREA)
    cells *= appear(t)[..., None]
    idx = characters(cells)
    col = np.clip(cells * 1.9, 0, 1)
    snow(t, idx, col)
    text = G.render(idx, col).astype(np.float32)
    tiles = cv2.resize(cells, (COLS * G.cw, ROWS * G.ch),
                       interpolation=cv2.INTER_NEAREST) * 0.35 * 255
    img = np.zeros((H, W, 3), np.float32)
    img[:tiles.shape[0], :tiles.shape[1]] = tiles
    img = np.clip(img + text, 0, 255).astype(np.uint8)
    img = glow(glow(img, 0.35, 3), 0.45, 12).astype(np.float32)
    bottom = min(VIEW_H + away(t) * (H - VIEW_H + 10), H)
    rows = np.arange(H)[:, None, None]
    img *= np.clip((bottom - rows) / 130, 0, 1) if bottom < H else 1
    return hud(img, t, lamps, int(min(bottom, H - 20))).astype(np.uint8)


if __name__ == "__main__":
    run(frame, SECONDS, __file__, first="# ---------- reading", away=away)
