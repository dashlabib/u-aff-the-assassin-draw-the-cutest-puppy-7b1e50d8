"""Draw the Cutest Puppy -- an original puppy portrait.

Draws a close-up portrait of a golden puppy entirely with the Python
standard library (no network, no clock, no randomness). Run with:

    MAKEFUN_OUTPUT_DIR=./output python3 main.py

which writes ./output/entry.png, byte-identical on every run.

The puppy is called Biscuit. Warm peachy morning light with soft
sunbeams and bokeh, a big golden face filling the frame, long floppy
ears, huge glossy brown eyes, a pink-brown nose, a happy open smile
with a little pink tongue, blush cheeks, a red collar with a gold tag,
and two little paws tucked at the bottom edge.

Technique: everything is drawn at 2x supersampling into an RGB buffer
with hand-rolled scanline primitives (circles, ellipses, polygons,
rotated ellipses, Bezier curves, alpha-blended soft blobs), then
downsampled to 1024x1024 and written out as a PNG by hand
(struct + zlib, no image libraries).
"""

import math
import os
import stat
import struct
import zlib

W = 1024
H = 1024
SS = 2  # supersampling factor

# ---------------------------------------------------------------- palette
SKY_TOP = (255, 198, 152)
SKY_BOT = (255, 234, 202)
BEAM = (255, 252, 238)
BOKEH_A = (255, 232, 196)
BOKEH_B = (255, 214, 168)
BOKEH_C = (255, 240, 210)
FUR = (232, 170, 96)        # golden coat
FUR_DK = (196, 128, 58)     # darker golden
FUR_LT = (250, 205, 140)    # light golden highlight
EAR_DK = (178, 110, 52)     # floppy ear, deeper caramel
EAR_LT = (214, 152, 88)     # ear inner shading
CREAM = (255, 236, 200)     # muzzle / chest cream
CREAM_DK = (240, 205, 160)
BLUSH = (248, 168, 150)
NOSE = (146, 74, 66)        # warm brown-pink nose
NOSE_DK = (110, 50, 46)
NOSE_HI = (214, 140, 130)
TONGUE = (244, 140, 150)
TONGUE_DK = (228, 108, 122)
MOUTH_DK = (96, 52, 44)
EYE_BROWN = (104, 62, 32)
EYE_BROWN_LT = (158, 104, 56)
PUPIL = (24, 16, 12)
WHITE = (255, 255, 255)
COLLAR = (214, 72, 66)
COLLAR_DK = (178, 52, 50)
GOLD = (240, 196, 96)
HEART = (244, 150, 160)


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def blend(c1, c2, a):
    """Alpha-blend c2 over c1, a in [0, 1]."""
    return tuple(int(c1[i] + (c2[i] - c1[i]) * a) for i in range(3))


class Canvas:
    """RGB buffer drawn at SSx resolution, downsampled on write."""

    def __init__(self, w, h, bg):
        self.w = w * SS
        self.h = h * SS
        self.buf = bytearray(bg) * (self.w * self.h)

    def _s(self, v):
        return int(v * SS)

    def px(self, x, y, c):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.buf[i:i + 3] = bytes(c)

    def rect(self, x, y, w, h, c):
        x0 = max(0, self._s(x))
        y0 = max(0, self._s(y))
        x1 = min(self.w, self._s(x + w))
        y1 = min(self.h, self._s(y + h))
        if x1 <= x0 or y1 <= y0:
            return
        row = bytes(c) * (x1 - x0)
        for yy in range(y0, y1):
            i = (yy * self.w + x0) * 3
            self.buf[i:i + len(row)] = row

    def hline(self, x, y, w, c):
        self.rect(x, y, w, 1, c)

    def line(self, x0, y0, x1, y1, c, t=1):
        """Bresenham line with a square brush of thickness t (1024-space)."""
        x0, y0, x1, y1 = self._s(x0), self._s(y0), self._s(x1), self._s(y1)
        t = max(1, self._s(t))
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        half = t // 2
        while True:
            rx0 = max(0, x0 - half)
            ry0 = max(0, y0 - half)
            rx1 = min(self.w, x0 - half + t)
            ry1 = min(self.h, y0 - half + t)
            if rx1 > rx0 and ry1 > ry0:
                row = bytes(c) * (rx1 - rx0)
                for yy in range(ry0, ry1):
                    i = (yy * self.w + rx0) * 3
                    self.buf[i:i + len(row)] = row
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    def circle(self, cx, cy, r, c):
        cx, cy, r = self._s(cx), self._s(cy), self._s(r)
        for dy in range(-r, r + 1):
            dx = math.isqrt(r * r - dy * dy)
            x0 = max(0, cx - dx)
            x1 = min(self.w, cx + dx + 1)
            y = cy + dy
            if 0 <= y < self.h and x1 > x0:
                row = bytes(c) * (x1 - x0)
                i = (y * self.w + x0) * 3
                self.buf[i:i + len(row)] = row

    def ellipse(self, cx, cy, rx, ry, c):
        cx, cy, rx, ry = self._s(cx), self._s(cy), self._s(rx), self._s(ry)
        for dy in range(-ry, ry + 1):
            dx = rx * math.isqrt(ry * ry - dy * dy) // ry
            x0 = max(0, cx - dx)
            x1 = min(self.w, cx + dx + 1)
            y = cy + dy
            if 0 <= y < self.h and x1 > x0:
                row = bytes(c) * (x1 - x0)
                i = (y * self.w + x0) * 3
                self.buf[i:i + len(row)] = row

    def soft_ellipse(self, cx, cy, rx, ry, c, a):
        """Soft alpha-blended ellipse: a is the peak alpha at the centre,
        fading to 0 at the edge."""
        cx, cy, rx, ry = self._s(cx), self._s(cy), self._s(rx), self._s(ry)
        for dy in range(-ry, ry + 1):
            t = dy / ry
            dx = int(rx * math.sqrt(max(0.0, 1.0 - t * t)))
            y = cy + dy
            if not (0 <= y < self.h):
                continue
            for x in range(max(0, cx - dx), min(self.w, cx + dx + 1)):
                u = (x - cx) / rx
                d = math.sqrt(u * u + t * t)
                alpha = a * max(0.0, 1.0 - d * d)
                if alpha <= 0.01:
                    continue
                i = (y * self.w + x) * 3
                old = (self.buf[i], self.buf[i + 1], self.buf[i + 2])
                self.buf[i:i + 3] = bytes(blend(old, c, alpha))

    def poly(self, pts, c):
        """Scanline polygon fill (even-odd rule), points in 1024-space."""
        pts = [(self._s(x), self._s(y)) for x, y in pts]
        ys = [p[1] for p in pts]
        y0, y1 = min(ys), max(ys)
        n = len(pts)
        for y in range(y0, y1 + 1):
            xs = []
            for i in range(n):
                x0, ya = pts[i]
                x1, yb = pts[(i + 1) % n]
                if ya == yb:
                    continue
                if (ya <= y < yb) or (yb <= y < ya):
                    xs.append(x0 + (y - ya) * (x1 - x0) / (yb - ya))
            xs.sort()
            for k in range(0, len(xs) - 1, 2):
                xa = max(0, int(math.ceil(xs[k])))
                xb = min(self.w - 1, int(math.floor(xs[k + 1])))
                if xb >= xa and 0 <= y < self.h:
                    row = bytes(c) * (xb - xa + 1)
                    i = (y * self.w + xa) * 3
                    self.buf[i:i + len(row)] = row

    def rot_ellipse(self, cx, cy, rx, ry, angle_deg, c):
        """Filled ellipse rotated by angle_deg (clockwise, degrees)."""
        a = math.radians(angle_deg)
        ca, sa = math.cos(a), math.sin(a)
        pts = []
        steps = 48
        for i in range(steps):
            t = 2 * math.pi * i / steps
            x = rx * math.cos(t)
            y = ry * math.sin(t)
            pts.append((cx + x * ca - y * sa, cy + x * sa + y * ca))
        self.poly(pts, c)

    def curve(self, x0, y0, xc, yc, x1, y1, c, t=2, steps=28):
        """Quadratic Bezier curve."""
        px, py = x0, y0
        for i in range(1, steps + 1):
            s = i / steps
            x = int((1 - s) * (1 - s) * x0 + 2 * (1 - s) * s * xc + s * s * x1)
            y = int((1 - s) * (1 - s) * y0 + 2 * (1 - s) * s * yc + s * s * y1)
            self.line(px, py, x, y, c, t)
            px, py = x, y

    def heart(self, cx, cy, s, c):
        """Small heart centred at (cx, cy), size s."""
        pts = []
        for i in range(64):
            t = 2 * math.pi * i / 64
            x = 16 * math.sin(t) ** 3
            y = (13 * math.cos(t) - 5 * math.cos(2 * t)
                 - 2 * math.cos(3 * t) - math.cos(4 * t))
            pts.append((cx + x * s / 16.0, cy - y * s / 16.0))
        self.poly(pts, c)

    def downsample(self):
        """Average each SSxSS block into one 1024x1024 RGB buffer."""
        out = bytearray(W * H * 3)
        buf = self.buf
        sw = self.w
        for y in range(H):
            for x in range(W):
                r = g = b = 0
                for dy in range(SS):
                    base = ((y * SS + dy) * sw + x * SS) * 3
                    for dx in range(SS):
                        i = base + dx * 3
                        r += buf[i]
                        g += buf[i + 1]
                        b += buf[i + 2]
                o = (y * W + x) * 3
                n = SS * SS
                out[o] = r // n
                out[o + 1] = g // n
                out[o + 2] = b // n
        return out


# ------------------------------------------------------------ PNG writer
def _chunk(tag, data):
    return (struct.pack(">I", len(data)) + tag + data +
            struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def write_png(path, rgb, w, h):
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw = bytearray()
    rowlen = w * 3
    for y in range(h):
        raw.append(0)
        raw += rgb[y * rowlen:(y + 1) * rowlen]
    idat = zlib.compress(bytes(raw), 9)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_chunk(b"IHDR", ihdr))
        f.write(_chunk(b"IDAT", idat))
        f.write(_chunk(b"IEND", b""))


# ---------------------------------------------------------------- scene
def draw_background(cv):
    # Warm vertical gradient, peach at top to cream at the bottom.
    for y in range(H):
        cv.rect(0, y, W, 1, lerp(SKY_TOP, SKY_BOT, y / (H - 1)))
    # Soft sunbeams fanning down from the top-left corner, drawn as
    # translucent soft blobs so they never harden into stripes.
    for (cx, cy, rx, ry) in (
            (180, 260, 150, 420), (330, 300, 130, 430),
            (90, 420, 110, 380)):
        cv.soft_ellipse(cx, cy, rx, ry, BEAM, 0.28)
    # Gentle bokeh circles, slightly transparent via soft blobs.
    for (cx, cy, r, c) in (
            (118, 150, 62, BOKEH_A), (884, 108, 50, BOKEH_B),
            (928, 330, 76, BOKEH_A), (84, 430, 44, BOKEH_C),
            (140, 852, 56, BOKEH_B), (898, 826, 64, BOKEH_A),
            (706, 88, 30, BOKEH_C), (306, 58, 26, BOKEH_B),
            (60, 664, 36, BOKEH_A), (962, 622, 40, BOKEH_C)):
        cv.soft_ellipse(cx, cy, r, r, c, 0.55)
    # A few tiny floating hearts.
    for (cx, cy, s) in ((150, 210, 13), (880, 210, 11), (940, 470, 9),
                        (90, 560, 10), (845, 760, 12)):
        cv.heart(cx, cy, s, HEART)


def draw_ear(cv, cx, cy, angle, flip):
    """One long floppy ear, hanging down the side of the head."""
    s = -1 if flip else 1
    # Outer ear: a long rotated ellipse, darker caramel.
    cv.rot_ellipse(cx, cy, 86, 232, angle, EAR_DK)
    # Inner ear shading, slightly smaller and offset toward the head.
    cv.rot_ellipse(cx + 26 * s, cy - 6, 58, 196, angle, EAR_LT)
    # A few soft fur strokes along the ear's lower edge.
    for (dx, dy) in ((-30, 170), (0, 196), (30, 172)):
        cv.line(cx + dx, cy + dy, cx + dx + 8 * s, cy + dy + 34,
                EAR_DK, 4)


def draw_eye(cv, cx, cy):
    """A huge glossy brown puppy eye."""
    # Soft shadow socket above the eye.
    cv.soft_ellipse(cx, cy - 8, 78, 74, FUR_DK, 0.35)
    # Eye outline and warm brown iris.
    cv.ellipse(cx, cy, 70, 74, MOUTH_DK)
    cv.ellipse(cx, cy, 64, 68, EYE_BROWN)
    cv.ellipse(cx, cy - 12, 50, 46, EYE_BROWN_LT)
    # Big round pupil.
    cv.ellipse(cx, cy + 2, 30, 34, PUPIL)
    # Glossy highlights: one big, one small, one tiny sparkle.
    cv.circle(cx - 24, cy - 28, 17, WHITE)
    cv.circle(cx + 22, cy + 26, 8, WHITE)
    cv.circle(cx - 6, cy - 40, 5, WHITE)
    # Upper eyelid: a soft cream arc hugging the top of the eye.
    cv.curve(cx - 62, cy - 34, cx, cy - 92, cx + 62, cy - 34,
             FUR_LT, 7)


def draw_puppy(cv):
    cx, cy = 512, 540
    # Floppy ears first (behind the head).
    draw_ear(cv, 238, 500, 24, flip=False)
    draw_ear(cv, 786, 500, -24, flip=True)
    # Head: big soft ellipse with a slightly darker rim.
    cv.ellipse(cx, cy, 336, 312, FUR_DK)
    cv.ellipse(cx, cy, 328, 304, FUR)
    # Light golden highlight on the forehead, softly blended.
    cv.soft_ellipse(cx, cy - 130, 200, 120, FUR_LT, 0.55)
    cv.soft_ellipse(cx, cy - 150, 130, 80, (252, 214, 158), 0.5)
    # Cheek / muzzle patches in cream.
    cv.ellipse(cx - 148, cy + 148, 148, 104, CREAM)
    cv.ellipse(cx + 148, cy + 148, 148, 104, CREAM)
    cv.ellipse(cx, cy + 172, 188, 122, CREAM)
    # Soft blush on both cheeks.
    cv.soft_ellipse(cx - 224, cy + 108, 46, 28, BLUSH, 0.75)
    cv.soft_ellipse(cx + 224, cy + 108, 46, 28, BLUSH, 0.75)
    # Eyes.
    draw_eye(cv, cx - 140, cy - 58)
    draw_eye(cv, cx + 140, cy - 58)
    # Little cream eyebrows, raised in a hopeful look.
    cv.curve(cx - 196, cy - 158, cx - 140, cy - 186, cx - 84, cy - 158,
             CREAM, 10)
    cv.curve(cx + 84, cy - 158, cx + 140, cy - 186, cx + 196, cy - 158,
             CREAM, 10)
    # Nose: a soft rounded triangle, warm brown-pink.
    cv.poly([(cx - 56, cy + 62), (cx + 56, cy + 62),
             (cx + 30, cy + 108), (cx, cy + 118), (cx - 30, cy + 108)],
            NOSE_DK)
    cv.poly([(cx - 50, cy + 64), (cx + 50, cy + 64),
             (cx + 26, cy + 102), (cx, cy + 110), (cx - 26, cy + 102)],
            NOSE)
    cv.ellipse(cx - 20, cy + 76, 18, 10, NOSE_HI)
    # Smile: two gentle curves from the nose down and out.
    cv.curve(cx, cy + 116, cx - 26, cy + 146, cx - 62, cy + 134,
             MOUTH_DK, 5)
    cv.curve(cx, cy + 116, cx + 26, cy + 146, cx + 62, cy + 134,
             MOUTH_DK, 5)
    # Little pink tongue peeking out below the smile.
    cv.poly([(cx - 34, cy + 138), (cx + 34, cy + 138),
             (cx + 34, cy + 176), (cx + 24, cy + 200),
             (cx, cy + 208), (cx - 24, cy + 200), (cx - 34, cy + 176)],
            TONGUE_DK)
    cv.poly([(cx - 28, cy + 140), (cx + 28, cy + 140),
             (cx + 28, cy + 172), (cx + 20, cy + 192),
             (cx, cy + 198), (cx - 20, cy + 192), (cx - 28, cy + 172)],
            TONGUE)
    cv.line(cx, cy + 146, cx, cy + 192, TONGUE_DK, 3)


def draw_collar_and_paws(cv):
    cx, cy = 512, 540  # same head centre as draw_puppy
    # Cream chest rising from the bottom edge.
    cv.ellipse(cx, 1010, 300, 190, CREAM_DK)
    cv.ellipse(cx, 1010, 288, 180, CREAM)
    # Red collar band hugging the curve of the lower head: a polygon
    # strip whose top edge follows the head outline, tapering to zero
    # width at the ends so it never pokes out past the cheeks.
    top, bot = [], []
    for i in range(25):
        th = math.radians(-46 + 92 * i / 24)
        f = math.cos((th / math.radians(46)) * math.pi / 2)
        sx, sy = math.sin(th), math.cos(th)
        top.append((cx + 328 * 0.99 * sx, cy + 304 * 0.99 * sy))
        bot.append((cx + 328 * (1.0 + 0.13 * f) * sx,
                    cy + 304 * (1.0 + 0.13 * f) * sy))
    cv.poly(top + bot[::-1], COLLAR_DK)
    top2, bot2 = [], []
    for i in range(25):
        th = math.radians(-44 + 88 * i / 24)
        f = math.cos((th / math.radians(44)) * math.pi / 2)
        sx, sy = math.sin(th), math.cos(th)
        top2.append((cx + 328 * 1.0 * sx, cy + 304 * 1.0 * sy))
        bot2.append((cx + 328 * (1.0 + 0.11 * f) * sx,
                     cy + 304 * (1.0 + 0.11 * f) * sy))
    cv.poly(top2 + bot2[::-1], COLLAR)
    # Gold tag hanging from the collar.
    cv.circle(cx, 912, 30, GOLD)
    cv.circle(cx, 912, 24, (250, 210, 120))
    cv.heart(cx, 914, 11, COLLAR_DK)
    # Two little paws at the bottom edge.
    for px in (cx - 168, cx + 168):
        cv.ellipse(px, 992, 96, 66, FUR_DK)
        cv.ellipse(px, 990, 90, 60, FUR)
        cv.ellipse(px, 984, 76, 48, CREAM)
        # Toe lines.
        for dx in (-32, 0, 32):
            cv.line(px + dx, 952, px + dx, 978, FUR_DK, 4)


def main():
    # When the grader sets MAKEFUN_OUTPUT_DIR, honour it exactly and
    # create it if needed; only fall back to a local output/ dir when
    # the variable is unset (a set-but-missing dir must not silently
    # redirect the entry elsewhere).
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if not out_dir:
        out_dir = "/output" if os.path.isdir("/output") else os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "output"
        )
    os.makedirs(out_dir, exist_ok=True)
    cv = Canvas(W, H, SKY_TOP)
    draw_background(cv)
    draw_puppy(cv)
    draw_collar_and_paws(cv)
    rgb = cv.downsample()
    path = os.path.join(out_dir, "entry.png")
    write_png(path, rgb, W, H)
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
    print(path)
    print(str(os.path.getsize(path)) + " bytes")


if __name__ == "__main__":
    main()
