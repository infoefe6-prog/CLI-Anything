#!/usr/bin/env python3
"""clipvid – TikTok-Lyricclips: große Wörter im Takt + animierte Bilder zum Text.

Jede Zeile: auf einer Seite erscheint der Text in kurzen Wortgruppen (große
Großbuchstaben, Schlüsselwörter farbig), auf der anderen Seite eine animierte
Illustration zum Inhalt (Auto, Uhr, Alien …). Die Seiten wechseln pro Zeile.

  python3 clipvid.py song.json -o clip.mp4            # rendern (mit Ton, falls angegeben)
  python3 clipvid.py song.json --preview 3.5 -o f.png  # Einzelbild
  python3 clipvid.py song.json --silent -o clip.mp4    # ohne Ton

Zeilen-Syntax: Wortgruppen mit | trennen, Schlüsselwörter mit *…* markieren:
  "ICH SEH|KEIN *ENDE*|MUSS NOCH|ZU *WEMPE*"
"""
import argparse
import json
import math
import os
import random
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lyricvid import font, mix, clamp, ease_out, ease_io, ease_back, with_alpha  # noqa: E402

F_BIG = "Anton-Regular.ttf"
F_UI = "Inter-Bold.otf"
F_UI2 = "Inter-SemiBold.otf"

YELLOW = (255, 210, 30)
RED = (255, 45, 45)
WHITE = (255, 255, 255)
GOLD = (222, 178, 64)
GOLD_D = (160, 118, 30)
GOLD_L = (250, 222, 140)


def paste(dst, src, x, y):
    x, y = int(round(x)), int(round(y))
    sx = max(0, -x)
    sy = max(0, -y)
    if sx or sy:
        src = src.crop((sx, sy, src.width, src.height))
        x, y = x + sx, y + sy
    if x >= dst.width or y >= dst.height or src.width <= 0 or src.height <= 0:
        return
    dst.alpha_composite(src, (x, y))


def syll(w):
    return max(1, len(re.findall(r"[aeiouyäöü]+", w.lower())))


# ---------------------------------------------------------------- background
class Backdrop:
    def __init__(self, W, H, pal):
        self.W, self.H = W, H
        top, mid = pal.get("sky_top", (14, 0, 2)), pal.get("sky_mid", (92, 6, 10))
        ring = pal.get("ring", (150, 12, 18))
        yy = np.linspace(0, 1, H)[:, None, None]
        k = np.clip(yy / 0.75, 0, 1) ** 1.6
        sky = np.array(top, np.float32) * (1 - k) + np.array(mid, np.float32) * k
        sky = np.repeat(sky, W, axis=1)
        self.sky = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
        rings = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(rings)
        cx, cy = W * 0.5, H * 1.02
        for i, r in enumerate([0.36, 0.56, 0.8, 1.08]):
            R = r * W
            d.ellipse((cx - R, cy - R, cx + R, cy + R), outline=ring + (150 - i * 25,), width=int(W * 0.022))
        rings = rings.filter(ImageFilter.GaussianBlur(3))
        self.sky.alpha_composite(rings)
        self.bright = Image.blend(self.sky, Image.new("RGBA", (W, H), mid + (255,)), 0.25)
        # skyline
        sw = W + 300
        sk = Image.new("RGBA", (sw, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(sk)
        r = random.Random(4)
        base = H * 0.86
        x = 0
        rim = pal.get("rim", (230, 30, 40))
        while x < sw:
            bw = r.randint(int(W * 0.035), int(W * 0.09))
            bh = r.uniform(0.12, 0.42) * H
            if r.random() < 0.1:
                bh = r.uniform(0.45, 0.58) * H
            top_y = base - bh
            d.rectangle((x, top_y, x + bw, H), fill=(6, 3, 4, 255))
            d.line((x, top_y, x + bw, top_y), fill=rim + (220,), width=2)
            if r.random() < 0.25:
                d.line((x + bw * 0.5, top_y, x + bw * 0.5, top_y - H * 0.05), fill=(30, 10, 10, 255), width=3)
                d.ellipse((x + bw * 0.5 - 3, top_y - H * 0.05 - 3, x + bw * 0.5 + 3, top_y - H * 0.05 + 3), fill=rim + (255,))
            for wy in np.arange(top_y + 10, base - 6, 13):
                for wx in np.arange(x + 6, x + bw - 6, 11):
                    q = r.random()
                    if q < 0.16:
                        c = (255, 196, 60, 255) if q < 0.11 else (255, 70, 50, 255)
                        d.rectangle((wx, wy, wx + 4, wy + 6), fill=c)
            x += bw + r.randint(0, 6)
        d.rectangle((0, base, sw, H), fill=(4, 2, 3, 255))
        self.sky_line = sk
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        gd.arc((-W * 0.3, base - 40, W * 1.3, base + H * 0.6), 180, 360, fill=rim + (255,), width=6)
        self.ground = glow.filter(ImageFilter.GaussianBlur(2))
        self.ground_glow = glow.filter(ImageFilter.GaussianBlur(14))

    def frame(self, t, pulse):
        fr = Image.blend(self.sky, self.bright, min(1, pulse)) if pulse > 0.03 else self.sky.copy()
        ox = int((t * 8) % 300)
        fr.alpha_composite(self.sky_line.crop((ox, 0, ox + self.W, self.H)))
        fr.alpha_composite(self.ground_glow)
        fr.alpha_composite(self.ground)
        return fr


# --------------------------------------------------------------- text chunks
class Chunks:
    def __init__(self, line, W, H, side, accent, reveal):
        self.side = side
        raw = [c.strip() for c in line["text"].split("|") if c.strip()]
        self.chunks = []
        colw = W * 0.42
        for c in raw:
            words, hl = [], False
            for tok in c.split():
                if tok.startswith("*"):
                    hl = True
                clean = tok.replace("*", "").upper()
                words.append((clean, hl, clean.startswith("(")))
                if tok.endswith("*") or tok.rstrip(",.!?").endswith("*"):
                    hl = False
            self.chunks.append(self._render(words, colw, H, accent))
        D = line["end"] - line["start"]
        win = D * (line.get("reveal") or reveal)
        wts = [sum(syll(w) for w in c.split()) for c in raw]
        cum = np.cumsum([0] + wts[:-1]) / max(1, sum(wts))
        self.times = [line["start"] + float(f) * win for f in cum]
        self.cx = W * (0.27 if side == "left" else 0.73)
        self.cy = H * 0.42

    def _render(self, words, colw, H, accent):
        size = int(H * 0.17)
        while True:
            f = font(F_BIG, size)
            lines, cur, cw = [], [], 0
            sp = f.getlength(" ")
            for w in words:
                wl = f.getlength(w[0])
                if cur and cw + sp + wl > colw:
                    lines.append(cur)
                    cur, cw = [], 0
                cw += (sp if cur else 0) + wl
                cur.append(w)
            if cur:
                lines.append(cur)
            widest = max(sum(f.getlength(w[0]) for w in ln) + sp * (len(ln) - 1) for ln in lines)
            if (widest <= colw and len(lines) <= 3) or size < H * 0.06:
                break
            size = int(size * 0.92)
        lh = size * 1.08
        pad = int(size * 0.25)
        w_img = int(widest) + 2 * pad
        h_img = int(lh * len(lines)) + 2 * pad
        im = Image.new("RGBA", (w_img, h_img), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        for li, ln in enumerate(lines):
            lw = sum(f.getlength(w[0]) for w in ln) + sp * (len(ln) - 1)
            x = pad + (widest - lw) / 2
            y = pad + li * lh
            for w, hl, ad in ln:
                col = accent if hl else WHITE
                if ad:
                    col = (200, 200, 200)
                d.text((x, y), w, font=f, fill=col + (255,), anchor="la",
                       stroke_width=max(2, size // 22), stroke_fill=(0, 0, 0, 255))
                x += f.getlength(w) + sp
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
        sh.putalpha(im.getchannel("A").point(lambda v: int(v * 0.6)))
        sh = sh.filter(ImageFilter.GaussianBlur(size * 0.08))
        out = Image.new("RGBA", (w_img + 8, h_img + 8), (0, 0, 0, 0))
        out.alpha_composite(sh, (6, 8))
        out.alpha_composite(im, (0, 0))
        return out

    def draw(self, fr, t, pulse):
        idx = -1
        for i, ts in enumerate(self.times):
            if t >= ts:
                idx = i
        if idx < 0:
            return
        im = self.chunks[idx]
        p = clamp((t - self.times[idx]) / 0.14)
        sc = 1.0 + (1 - ease_out(p)) * 0.28 + pulse * 0.025
        if abs(sc - 1) > 0.004:
            im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.BILINEAR)
        im = with_alpha(im, clamp(p * 2.5))
        paste(fr, im, self.cx - im.width / 2, self.cy - im.height / 2)


# ------------------------------------------------------------------- visuals
class Pen:
    """Zeichnet in 0..100 Einheiten auf eine supersampelte Fläche."""

    def __init__(self, size):
        self.N = size
        self.k = size / 100.0
        self.im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)

    def P(self, x, y):
        return (x * self.k, y * self.k)

    def pts(self, pts, ox=0, oy=0, sc=1.0, flip_y=None):
        out = []
        for x, y in pts:
            if flip_y is not None:
                y = flip_y - y
            out.append(((ox + x * sc) * self.k, (oy + y * sc) * self.k))
        return out

    def box(self, x0, y0, x1, y1):
        return (x0 * self.k, y0 * self.k, x1 * self.k, y1 * self.k)

    def w(self, v):
        return max(1, int(v * self.k))

    def text(self, x, y, s, size, col, fam=F_BIG, anchor="mm"):
        self.d.text(self.P(x, y), s, font=font(fam, size * self.k), fill=col if len(col) == 4 else col + (255,), anchor=anchor)

    def layer(self):
        return Pen(self.N)

    def glow(self, fn, blur=2.0, alpha=1.0):
        g = self.layer()
        fn(g)
        im = g.im.filter(ImageFilter.GaussianBlur(blur * self.k))
        if alpha < 1:
            im = with_alpha(im, alpha)
        self.im.alpha_composite(im)

    def merge(self, other):
        self.im.alpha_composite(other.im)


def ellipse_pts(cx, cy, rx, ry, rot=0.0, n=40):
    c, s = math.cos(rot), math.sin(rot)
    out = []
    for i in range(n):
        a = i / n * 2 * math.pi
        x, y = rx * math.cos(a), ry * math.sin(a)
        out.append((cx + x * c - y * s, cy + x * s + y * c))
    return out


def wheel(p, cx, cy, r, ang, rim=(205, 205, 212)):
    p.d.ellipse(p.box(cx - r, cy - r, cx + r, cy + r), fill=(12, 12, 14, 255))
    rr = r * 0.62
    p.d.ellipse(p.box(cx - rr, cy - rr, cx + rr, cy + rr), fill=rim + (255,))
    for i in range(5):
        a = ang + i * 2 * math.pi / 5
        p.d.line([p.P(cx, cy), p.P(cx + math.cos(a) * rr * 0.92, cy + math.sin(a) * rr * 0.92)],
                 fill=(90, 90, 98, 255), width=p.w(r * 0.16))
    p.d.ellipse(p.box(cx - r * 0.15, cy - r * 0.15, cx + r * 0.15, cy + r * 0.15), fill=(60, 60, 66, 255))


def V_road(p, lt, D, c, pulse):
    hz = 40
    p.glow(lambda g: g.d.ellipse(g.box(20, hz - 12, 80, hz + 10), fill=(255, 90, 60, 160)), 6)
    p.d.polygon(p.pts([(47, hz), (53, hz), (125, 100), (-25, 100)]), fill=(22, 20, 24, 255))
    for side in (-1, 1):
        p.d.line([p.P(50 + side * 3.2, hz), p.P(50 + side * 70, 100)], fill=YELLOW + (255,), width=p.w(0.9))
    for k in range(9):
        s = ((k / 9) + lt * 0.55) % 1.0
        s2 = min(1.0, s + 0.045)
        y1, y2 = hz + (100 - hz) * s ** 2, hz + (100 - hz) * s2 ** 2
        w1, w2 = 0.3 + 2.6 * s ** 2, 0.3 + 2.6 * s2 ** 2
        p.d.polygon(p.pts([(50 - w1 / 2, y1), (50 + w1 / 2, y1), (50 + w2 / 2, y2), (50 - w2 / 2, y2)]),
                    fill=(245, 245, 245, 255))
    g = clamp(lt / max(1.0, D))
    sc = 0.55 + 0.6 * ease_io(g)
    sx, sy = 62 + 20 * ease_io(g), 30 - 8 * ease_io(g)
    p.d.line([p.P(sx, sy), p.P(sx, sy + 26 * sc)], fill=(120, 120, 128, 255), width=p.w(1.2 * sc))
    bw, bh = 30 * sc, 13 * sc
    p.d.rounded_rectangle(p.box(sx - bw / 2, sy - bh, sx + bw / 2, sy), radius=p.w(1.5 * sc), fill=(18, 110, 60, 255),
                          outline=(240, 240, 240, 255), width=p.w(0.6 * sc))
    p.text(sx - 2 * sc, sy - bh / 2, c.get("sign", "WEMPE"), 6.5 * sc, WHITE)
    p.text(sx + bw / 2 - 4 * sc, sy - bh / 2, "→", 6 * sc, WHITE, F_UI)


CAR_BODY = [(3, 12), (2, 19), (4, 26), (13, 30.5), (26, 36), (37, 43), (47, 45.5), (55, 44), (63, 37.5), (76, 32),
            (90, 28.5), (96.5, 24), (97.5, 15), (95, 11)]
CAR_WIN = [(31, 37.5), (39, 42.3), (47, 44), (54, 42.6), (60.5, 37.6)]
SUV_BODY = [(3, 12), (2.5, 30), (6, 37), (24, 39), (30, 54), (64, 55), (72, 41), (93, 38), (98, 33), (98.5, 15), (96, 11)]
SUV_WIN = [(32, 41), (33, 52), (62, 52.5), (68, 41)]


def car_shape(p, ox, oy, sc, body, win, fill, shade, wheel_ang, wheels, glass=(30, 34, 42), wr=8.6):
    def arch(cx, a, b):
        return [(cx + math.cos(t) * (wr + 1.6), 12 - math.sin(t) * -(wr + 1.6) * -1) for t in np.linspace(a, b, 10)]
    outline = list(body)
    fx, rx = wheels
    bottom = [(fx + 11, 11)] + [(fx + math.cos(t) * (wr + 1.4), 12 + math.sin(t) * (wr + 1.4)) for t in np.linspace(0, math.pi, 14)] \
        + [(rx + 11, 11)] + [(rx + math.cos(t) * (wr + 1.4), 12 + math.sin(t) * (wr + 1.4)) for t in np.linspace(0, math.pi, 14)] \
        + [(rx - 11, 11)]
    full = outline + bottom
    pts = p.pts(full, ox, oy, sc, flip_y=0)
    p.d.polygon(pts, fill=fill + (255,))
    low = [(x, min(y, 17)) for x, y in full]
    p.d.polygon(p.pts(low, ox, oy, sc, flip_y=0), fill=shade + (255,))
    p.d.line(pts + [pts[0]], fill=(40, 40, 46, 255), width=p.w(0.5 * sc), joint="curve")
    w = p.pts(win, ox, oy, sc, flip_y=0)
    p.d.polygon(w, fill=glass + (255,))
    for cx in (fx, rx):
        X, Y = ox + cx * sc, oy - 12 * sc
        wheel(p, X, Y, wr * sc, wheel_ang)


def V_car(p, lt, D, c, pulse):
    col = tuple(c.get("color", (244, 244, 246)))
    shade = mix(col, (0, 0, 0), 0.18)
    e = ease_out(lt / 0.7)
    ox = -70 * (1 - e) + 4
    oy = 72 + (1 - e) * 0 - math.sin(clamp(lt / 0.9) * math.pi) * 1.2
    sc = 0.92
    # speed lines + road
    p.d.rectangle(p.box(-5, 74, 105, 78), fill=(28, 26, 30, 255))
    for k in range(6):
        x = 100 - ((lt * 160 + k * 37) % 140)
        p.d.line([p.P(x, 75.8), p.P(x + 9, 75.8)], fill=(240, 240, 240, 200), width=p.w(0.6))
    for k in range(5):
        y = 46 + k * 5
        x = (k * 23 - lt * 220) % 120 - 20
        p.d.line([p.P(x, y), p.P(x + 14, y)], fill=(255, 255, 255, 110), width=p.w(0.4))
    p.glow(lambda g: g.d.ellipse(g.box(ox + 2, oy - 2, ox + 92, oy + 4), fill=(0, 0, 0, 220)), 1.5)
    hx, hy = ox + 96 * sc, oy - 22 * sc
    p.glow(lambda g: g.d.polygon(g.pts([(hx, hy - 1), (hx + 30, hy - 6), (hx + 30, hy + 6), (hx, hy + 1)]),
                                 fill=(255, 245, 200, 160)), 2.5)
    car_shape(p, ox, oy, sc, CAR_BODY, CAR_WIN, col, shade, lt * 14, (78, 22))
    p.d.line(p.pts([(14, 26), (40, 33), (86, 27)], ox, oy, sc, flip_y=0), fill=mix(col, (255, 255, 255), 0.6) + (255,),
             width=p.w(0.5))
    p.d.ellipse(p.box(ox + 2 * sc, oy - 22 * sc, ox + 5 * sc, oy - 19 * sc), fill=(255, 40, 40, 255))
    p.text(ox + 46 * sc, oy - 24 * sc, c.get("badge", "GTS"), 3.6, (60, 60, 66))


def V_suv(p, lt, D, c, pulse):
    col = tuple(c.get("color", (24, 24, 30)))
    e = ease_out(lt / 0.6)
    ox = 106 - 100 * e
    sc = 0.9
    bounce = -pulse * 3.2
    oy = 74
    p.d.rectangle(p.box(-5, 74, 105, 78), fill=(28, 26, 30, 255))
    p.glow(lambda g: g.d.ellipse(g.box(ox + 2, oy - 2, ox + 90, oy + 4), fill=(0, 0, 0, 220)), 1.5)
    p.glow(lambda g: g.d.ellipse(g.box(ox - 2, oy - 3 + bounce, ox + 96, oy + 3 + bounce), fill=(160, 60, 255, 150)), 2)
    body = Pen(p.N)
    car_shape(body, ox, oy + bounce, sc, SUV_BODY, SUV_WIN, col, mix(col, (0, 0, 0), 0.3), 0, (78, 22), wr=10)
    p.merge(body)
    for cx in (78, 22):
        wheel(p, ox + cx * sc, oy - 12 * sc, 10 * sc, lt * 3, rim=(210, 210, 220))
    gx = ox + 96 * sc
    p.d.rectangle(p.box(gx - 3.5 * sc, oy - 34 * sc + bounce, gx + 0.5 * sc, oy - 20 * sc + bounce), fill=(220, 220, 230, 255))
    for k in range(5):
        yy = oy - 33 * sc + k * 3 * sc + bounce
        p.d.line([p.P(gx - 3.5 * sc, yy), p.P(gx + 0.5 * sc, yy)], fill=(120, 120, 130, 255), width=p.w(0.3))
    p.d.line(p.pts([(6, 30), (94, 31)], ox, oy + bounce, sc, flip_y=0), fill=(200, 200, 210, 255), width=p.w(0.4))
    p.text(ox + 49 * sc, oy - 25 * sc + bounce, c.get("badge", "RR"), 4.2, (210, 210, 220))
    if pulse > 0.3:
        for k in range(3):
            a = -0.5 + k * 0.5
            p.d.line([p.P(ox + 50 + math.cos(a - 1.57) * 30, oy - 58 + math.sin(a - 1.57) * 4),
                      p.P(ox + 50 + math.cos(a - 1.57) * 36, oy - 60 + math.sin(a - 1.57) * 4)],
                     fill=(255, 255, 255, int(255 * pulse)), width=p.w(0.6))


def V_store(p, lt, D, c, pulse):
    stone, dark = (42, 34, 32), (16, 12, 12)
    p.d.rectangle(p.box(8, 28, 92, 96), fill=stone + (255,))
    p.d.rectangle(p.box(8, 28, 92, 42), fill=dark + (255,))
    name = c.get("name", "WEMPE")
    p.glow(lambda g: g.text(50, 35, name, 9, GOLD_L), 1.4, 0.9)
    p.text(50, 35, name, 9, GOLD)
    for x0 in (13, 60):
        p.d.rectangle(p.box(x0, 50, x0 + 27, 82), fill=(255, 214, 150, 255))
        p.d.rectangle(p.box(x0, 50, x0 + 27, 82), outline=GOLD_D + (255,), width=p.w(0.8))
        for k in range(3):
            wx = x0 + 6 + k * 7.5
            p.d.ellipse(p.box(wx - 2.6, 63, wx + 2.6, 68.2), fill=GOLD + (255,), outline=GOLD_D + (255,), width=p.w(0.4))
            p.d.rectangle(p.box(wx - 1.2, 68, wx + 1.2, 72), fill=GOLD_D + (255,))
            tw = 0.5 + 0.5 * math.sin(lt * 7 + k * 2 + x0)
            if tw > 0.75:
                sparkle(p, wx + 2, 61, 2.2 * tw, WHITE)
    p.d.rectangle(p.box(44, 56, 56, 96), fill=(28, 20, 18, 255), outline=GOLD_D + (255,), width=p.w(0.6))
    p.d.ellipse(p.box(53, 75, 54.6, 76.6), fill=GOLD + (255,))
    e = ease_back((lt - 0.2) / 0.55)
    if lt > 0.2:
        y = 18 - (1 - e) * 25
        p.glow(lambda g: g.d.ellipse(g.box(44, 20, 56, 24), fill=(255, 40, 40, 160)), 1.5)
        p.d.ellipse(p.box(45, y - 9, 55, y + 1), fill=RED + (255,))
        p.d.polygon(p.pts([(46.2, y - 1.5), (53.8, y - 1.5), (50, y + 5)]), fill=RED + (255,))
        p.d.ellipse(p.box(48.2, y - 5.8, 51.8, y - 2.2), fill=WHITE + (255,))


def sparkle(p, x, y, r, col):
    p.d.polygon(p.pts([(x, y - r), (x + r * 0.25, y - r * 0.25), (x + r, y), (x + r * 0.25, y + r * 0.25), (x, y + r),
                       (x - r * 0.25, y + r * 0.25), (x - r, y), (x - r * 0.25, y - r * 0.25)]), fill=col + (255,))


def V_speedo(p, lt, D, c, pulse):
    cx, cy, R = 50, 56, 38
    p.d.ellipse(p.box(cx - R - 3, cy - R - 3, cx + R + 3, cy + R + 3), fill=(14, 12, 14, 255), outline=(70, 70, 76, 255),
                width=p.w(1))
    a0, a1 = 135, 405
    p.d.arc(p.box(cx - R + 2, cy - R + 2, cx + R - 2, cy + R - 2), 135 + 270 * 0.8, 405, fill=RED + (255,), width=p.w(2.2))
    vmax = 320
    for v in range(0, vmax + 1, 20):
        a = math.radians(a0 + (a1 - a0) * v / vmax)
        r1 = R - (7 if v % 40 == 0 else 4.5)
        p.d.line([p.P(cx + math.cos(a) * r1, cy + math.sin(a) * r1), p.P(cx + math.cos(a) * (R - 2.5), cy + math.sin(a) * (R - 2.5))],
                 fill=(235, 235, 235, 255), width=p.w(0.7 if v % 40 == 0 else 0.4))
        if v % 40 == 0:
            p.text(cx + math.cos(a) * (R - 12), cy + math.sin(a) * (R - 12), str(v), 3.4, (220, 220, 220), F_UI2)
    target = float(c.get("speed", 290))
    val = target * ease_io((lt - 0.15) / max(0.6, D * 0.6)) + pulse * 6
    a = math.radians(a0 + (a1 - a0) * val / vmax)
    p.glow(lambda g: g.d.line([g.P(cx, cy), g.P(cx + math.cos(a) * (R - 6), cy + math.sin(a) * (R - 6))],
                              fill=(255, 60, 60, 255), width=g.w(1.6)), 1.2)
    p.d.line([p.P(cx, cy), p.P(cx + math.cos(a) * (R - 6), cy + math.sin(a) * (R - 6))], fill=(255, 70, 60, 255),
             width=p.w(1.1))
    p.d.ellipse(p.box(cx - 3, cy - 3, cx + 3, cy + 3), fill=(200, 200, 205, 255))
    p.text(cx, cy + 16, str(int(val)), 9, WHITE)
    p.text(cx, cy + 24, "KM/H", 3.2, (170, 170, 175), F_UI2)
    mini = Pen(p.N)
    car_shape(mini, 64, 98, 0.32, CAR_BODY, CAR_WIN, (244, 244, 246), (205, 205, 210), lt * 14, (78, 22))
    p.merge(mini)
    p.text(60, 91, c.get("badge", "GTS"), 3.6, YELLOW, F_UI, "rm")


def V_watch(p, lt, D, c, pulse):
    cx, cy = 50, 50
    # bracelet (President: halbrunde 3er-Glieder)
    for top in (True, False):
        for k in range(5):
            y0 = (24 - k * 6.2) if top else (70 + k * 6.2)
            wdt = 15.5 - k * 0.5
            p.d.rounded_rectangle(p.box(cx - wdt, y0 - 2.6, cx + wdt, y0 + 2.6), radius=p.w(2.4), fill=GOLD + (255,),
                                  outline=GOLD_D + (255,), width=p.w(0.35))
            for sx in (-wdt / 3, wdt / 3):
                p.d.line([p.P(cx + sx, y0 - 2.4), p.P(cx + sx, y0 + 2.4)], fill=GOLD_D + (255,), width=p.w(0.35))
            p.d.line([p.P(cx - wdt + 2, y0 - 1.2), p.P(cx + wdt - 2, y0 - 1.2)], fill=GOLD_L + (255,), width=p.w(0.35))
    R = 25
    p.glow(lambda g: g.d.ellipse(g.box(cx - R - 3, cy - R - 3, cx + R + 3, cy + R + 3), fill=(255, 200, 80, 140)), 3, 0.8 + pulse * 0.2)
    p.d.ellipse(p.box(cx - R, cy - R, cx + R, cy + R), fill=GOLD + (255,))
    for i in range(60):
        a = i / 60 * 2 * math.pi
        col = GOLD_L if i % 2 else GOLD_D
        p.d.line([p.P(cx + math.cos(a) * (R - 3.6), cy + math.sin(a) * (R - 3.6)), p.P(cx + math.cos(a) * (R - 0.4), cy + math.sin(a) * (R - 0.4))],
                 fill=col + (255,), width=p.w(0.55))
    r2 = R - 4
    p.d.ellipse(p.box(cx - r2, cy - r2, cx + r2, cy + r2), fill=(236, 214, 160, 255), outline=GOLD_D + (255,), width=p.w(0.4))
    p.d.rounded_rectangle(p.box(cx + R - 1, cy - 2.5, cx + R + 3, cy + 2.5), radius=p.w(0.8), fill=GOLD + (255,))
    for h in range(12):
        a = h / 12 * 2 * math.pi - math.pi / 2
        if h in (0, 3):
            continue
        p.d.line([p.P(cx + math.cos(a) * (r2 - 5), cy + math.sin(a) * (r2 - 5)), p.P(cx + math.cos(a) * (r2 - 1.5), cy + math.sin(a) * (r2 - 1.5))],
                 fill=GOLD_D + (255,), width=p.w(1.1))
    p.d.rounded_rectangle(p.box(cx - 8.5, cy - r2 + 2, cx + 8.5, cy - r2 + 7), radius=p.w(0.6), fill=(250, 250, 248, 255),
                          outline=GOLD_D + (255,), width=p.w(0.3))
    p.text(cx, cy - r2 + 4.5, c.get("day", "SONNTAG"), 2.8, (20, 20, 20), F_UI)
    p.d.rectangle(p.box(cx + r2 - 7.5, cy - 2.4, cx + r2 - 1.8, cy + 2.4), fill=(250, 250, 248, 255), outline=GOLD_D + (255,), width=p.w(0.3))
    p.text(cx + r2 - 4.65, cy, c.get("date", "13"), 2.9, (20, 20, 20), F_UI)
    p.text(cx, cy + 8, "OYSTER PERPETUAL" if c.get("brandless") is False else "DAY-DATE", 2.0, GOLD_D, F_UI2)
    for ang, ln, wd in ((lt * 0.5 + 2.0, 11, 1.4), (lt * 1.6 + 0.5, 16, 0.9)):
        p.d.line([p.P(cx, cy), p.P(cx + math.cos(ang - 1.57) * ln, cy + math.sin(ang - 1.57) * ln)], fill=GOLD_D + (255,), width=p.w(wd))
    sa = lt * 2 * math.pi / 3 - 1.57
    p.d.line([p.P(cx - math.cos(sa) * 4, cy - math.sin(sa) * 4), p.P(cx + math.cos(sa) * 18, cy + math.sin(sa) * 18)], fill=(30, 30, 30, 255), width=p.w(0.35))
    p.d.ellipse(p.box(cx - 1.2, cy - 1.2, cx + 1.2, cy + 1.2), fill=GOLD_D + (255,))
    # shine sweep
    s = ((lt * 0.7) % 1.6) - 0.3
    sh = Pen(p.N)
    x = 20 + s * 60
    sh.d.polygon(sh.pts([(x, 20), (x + 6, 20), (x - 12, 80), (x - 18, 80)]), fill=(255, 255, 255, 110))
    m = Image.new("L", (p.N, p.N), 0)
    ImageDraw.Draw(m).ellipse(p.box(cx - R, cy - R, cx + R, cy + R), fill=255)
    sh.im.putalpha(Image.fromarray(np.minimum(np.array(sh.im.getchannel("A")), np.array(m))))
    p.merge(sh)
    for k, (x, y) in enumerate([(18, 30), (82, 36), (78, 74), (22, 70)]):
        tw = 0.5 + 0.5 * math.sin(lt * 6 + k * 1.7)
        if tw > 0.4:
            sparkle(p, x, y, 3.2 * tw, (255, 240, 200))


def V_boutique(p, lt, D, c, pulse):
    p.d.rectangle(p.box(10, 30, 90, 95), fill=(230, 222, 208, 255))
    p.d.rectangle(p.box(10, 22, 90, 30), fill=(20, 20, 22, 255))
    p.text(50, 26, c.get("name", "MILANO"), 5.5, (240, 240, 240))
    cols = [(0, 146, 70), (245, 245, 245), (206, 43, 55)]
    n = 9
    for i in range(n):
        x0 = 8 + i * 84 / n
        col = cols[i % 3]
        p.d.polygon(p.pts([(x0, 30), (x0 + 84 / n, 30), (x0 + 84 / n, 38), (x0, 38)]), fill=col + (255,))
        p.d.pieslice(p.box(x0, 35, x0 + 84 / n, 41.5), 0, 180, fill=col + (255,))
    p.d.rectangle(p.box(18, 46, 62, 86), fill=(255, 236, 205, 255), outline=(60, 50, 40, 255), width=p.w(0.7))
    sway = math.sin(lt * 2) * 0.6
    mx = 40 + sway
    p.d.ellipse(p.box(mx - 3, 50, mx + 3, 56), fill=(30, 30, 32, 255))
    p.d.polygon(p.pts([(mx - 4, 57), (mx + 4, 57), (mx + 9, 80), (mx - 9, 80)]), fill=(206, 43, 55, 255))
    p.d.line([p.P(mx, 80), p.P(mx, 86)], fill=(30, 30, 32, 255), width=p.w(0.8))
    p.d.rectangle(p.box(68, 50, 84, 95), fill=(40, 34, 30, 255))
    bags = [(26, (20, 20, 22), "D"), (50, (245, 245, 245), "G"), (74, (206, 43, 55), "P")]
    for k, (bx, col, lab) in enumerate(bags):
        e = ease_back((lt - 0.3 - k * 0.22) / 0.4)
        if lt < 0.3 + k * 0.22:
            continue
        by = 98 - 14 * e + (1 - e) * 20
        p.d.arc(p.box(bx - 4, by - 19, bx + 4, by - 11), 180, 360, fill=(90, 80, 70, 255), width=p.w(0.8))
        p.d.rectangle(p.box(bx - 7, by - 15, bx + 7, by), fill=col + (255,), outline=(60, 60, 60, 255), width=p.w(0.3))
        p.text(bx, by - 7, lab, 4, (206, 43, 55) if col != (206, 43, 55) else WHITE)


def V_alien(p, lt, D, c, pulse):
    bob = math.sin(lt * 3) * 2
    cx, cy = 50, 38 + bob
    green = (120, 235, 120)
    p.glow(lambda g: g.d.ellipse(g.box(cx - 30, cy - 30, cx + 30, cy + 34), fill=(120, 255, 120, 120)), 5, 0.7 + pulse * 0.3)
    pts = []
    for i in range(48):
        a = i / 48 * 2 * math.pi
        s = math.sin(a)
        x = cx + 22 * math.cos(a) * (1 - 0.5 * max(0, s))
        y = cy + (30 if s > 0 else 22) * s
        pts.append(p.P(x, y))
    p.d.rectangle(p.box(cx - 4, cy + 26, cx + 4, cy + 36), fill=(90, 200, 95, 255))
    p.d.polygon(p.pts([(cx - 18, cy + 50), (cx + 18, cy + 50), (cx + 9, cy + 34), (cx - 9, cy + 34)]), fill=(25, 25, 30, 255))
    p.d.polygon(pts, fill=green + (255,))
    shade = [(x, y) for (x, y) in pts]
    p.d.line(shade + [shade[0]], fill=(60, 160, 70, 255), width=p.w(0.6))
    blink = 1.0 if (lt % 2.4) > 0.12 else 0.15
    for sx, rot in ((-9, 0.45), (9, -0.45)):
        e = ellipse_pts(cx + sx, cy + 4, 8.5, 4.6 * blink, rot)
        p.d.polygon(p.pts(e), fill=(8, 8, 10, 255))
        if blink > 0.5:
            p.d.ellipse(p.box(cx + sx - 3.5, cy + 1.5, cx + sx - 1.5, cy + 3.5), fill=(255, 255, 255, 230))
    p.d.line([p.P(cx - 2.5, cy + 19), p.P(cx + 2.5, cy + 19)], fill=(40, 110, 50, 255), width=p.w(0.6))
    # Menge, die guckt
    for k, hx in enumerate([10, 26, 74, 90]):
        hy = 88
        p.d.ellipse(p.box(hx - 6, hy - 14, hx + 6, hy - 2), fill=(10, 8, 10, 255))
        p.d.pieslice(p.box(hx - 11, hy - 3, hx + 11, hy + 19), 180, 360, fill=(10, 8, 10, 255))
        for ex in (-2.4, 2.4):
            p.d.ellipse(p.box(hx + ex - 1.6, hy - 10, hx + ex + 1.6, hy - 6.8), fill=(255, 255, 255, 255))
            dx = 0.8 if hx < 50 else -0.8
            p.d.ellipse(p.box(hx + ex - 0.8 + dx, hy - 9.4 - 0.5, hx + ex + 0.8 + dx, hy - 7.6 - 0.5), fill=(0, 0, 0, 255))
        if (lt * 2 + k * 0.37) % 1.0 < 0.5 and lt > 0.4:
            p.text(hx + 6, hy - 20, "!", 6, YELLOW)


def V_bench(p, lt, D, c, pulse):
    p.glow(lambda g: g.d.ellipse(g.box(70, 8, 88, 26), fill=(220, 225, 255, 200)), 3)
    p.d.ellipse(p.box(72, 10, 86, 24), fill=(235, 238, 250, 255))
    p.d.ellipse(p.box(75, 12, 89, 24), fill=(0, 0, 0, 0))
    p.d.line([p.P(18, 92), p.P(18, 30)], fill=(60, 60, 66, 255), width=p.w(1.4))
    p.d.line([p.P(18, 30), p.P(26, 30)], fill=(60, 60, 66, 255), width=p.w(1.4))
    fl = 1.0 if (math.sin(lt * 23) + math.sin(lt * 7)) > -1.2 else 0.25
    p.glow(lambda g: g.d.polygon(g.pts([(24, 32), (28, 32), (44, 92), (8, 92)]), fill=(255, 220, 150, int(90 * fl))), 2)
    p.d.rectangle(p.box(23, 30, 29, 33), fill=(255, 230, 170, int(255 * fl)))
    wood = (92, 62, 40)
    for y in (62, 66):
        p.d.rectangle(p.box(34, y, 88, y + 2.4), fill=wood + (255,))
    p.d.rectangle(p.box(34, 74, 88, 77), fill=wood + (255,))
    for x in (38, 84):
        p.d.rectangle(p.box(x - 1, 77, x + 1, 90), fill=(40, 40, 44, 255))
    breathe = math.sin(lt * 2.2) * 0.5
    p.d.rounded_rectangle(p.box(40, 66.5 + breathe, 86, 74.5), radius=p.w(3), fill=(110, 110, 120, 255))
    p.d.ellipse(p.box(35, 67, 42, 74), fill=(25, 22, 22, 255))
    for k in range(3):
        ph = (lt * 0.6 + k / 3) % 1.0
        p.text(40 + ph * 8 + k, 62 - ph * 20, "Z", 3 + ph * 3, (230, 230, 240) + (int(255 * (1 - ph)),), F_BIG)
    r = random.Random(3)
    for _ in range(45):
        x0, sp = r.uniform(-10, 110), r.uniform(60, 90)
        y = (r.uniform(0, 100) + lt * sp) % 100
        x = x0 - y * 0.15
        p.d.line([p.P(x, y), p.P(x - 1, y + 4)], fill=(170, 190, 230, 150), width=p.w(0.25))
    p.d.rectangle(p.box(0, 90, 100, 92), fill=(40, 40, 46, 255))


def V_hotel(p, lt, D, c, pulse):
    r = random.Random(9)
    for _ in range(20):
        x, y = r.uniform(2, 98), r.uniform(2, 40)
        tw = 0.5 + 0.5 * math.sin(lt * 4 + x)
        p.d.ellipse(p.box(x - 0.4, y - 0.4, x + 0.4, y + 0.4), fill=(255, 255, 255, int(120 + 135 * tw)))
    p.d.ellipse(p.box(78, 8, 90, 20), fill=(240, 240, 250, 255))
    p.d.rectangle(p.box(26, 16, 74, 100), fill=(20, 18, 24, 255), outline=(60, 50, 60, 255), width=p.w(0.5))
    p.d.rectangle(p.box(30, 10, 70, 16), fill=(12, 10, 14, 255))
    name = c.get("name", "HOTEL")
    p.glow(lambda g: g.text(50, 13, name, 4.2, (255, 220, 150)), 1, 0.8)
    p.text(50, 13, name, 4.2, (255, 230, 170))
    cells = [(cx, cy) for cy in range(10) for cx in range(5)]
    lonely = (2, 5)
    rr = random.Random(5)
    offt = {cell: rr.uniform(0.1, 1.0) for cell in cells}
    prog = clamp(lt / max(0.8, D * 0.75))
    for cx, cy in cells:
        x0, y0 = 30 + cx * 8.4, 21 + cy * 7.5
        lit = (cx, cy) == lonely or (offt[(cx, cy)] > prog and offt[(cx, cy)] < 0.55)
        col = (255, 205, 110, 255) if lit else (38, 34, 44, 255)
        p.d.rectangle(p.box(x0, y0, x0 + 5, y0 + 4.5), fill=col)
    x0, y0 = 30 + lonely[0] * 8.4, 21 + lonely[1] * 7.5
    p.glow(lambda g: g.d.rectangle(g.box(x0 - 1, y0 - 1, x0 + 6, y0 + 5.5), fill=(255, 200, 100, 200)), 1.5)
    p.d.ellipse(p.box(x0 + 1.7, y0 + 0.8, x0 + 3.3, y0 + 2.4), fill=(20, 16, 16, 255))
    p.d.rectangle(p.box(x0 + 1.3, y0 + 2.4, x0 + 3.7, y0 + 4.5), fill=(20, 16, 16, 255))


VISUALS = dict(road=V_road, car=V_car, suv=V_suv, store=V_store, speedo=V_speedo, watch=V_watch,
               boutique=V_boutique, alien=V_alien, bench=V_bench, hotel=V_hotel)


class Visual:
    SS = 2

    def __init__(self, line, W, H, side):
        self.spec = line.get("visual", {"type": "road"})
        self.fn = VISUALS[self.spec["type"]]
        self.size = int(min(W * 0.46, H * 0.74))
        self.side = side
        self.cx = W * (0.27 if side == "left" else 0.73)
        self.cy = H * 0.5
        self.start, self.end = line["start"], line["end"]
        self.chip = line.get("chip")

    def draw(self, fr, t, pulse):
        lt = t - self.start
        D = self.end - self.start
        a = ease_out(lt / 0.3)
        out = clamp((self.end - t) / 0.12)
        p = Pen(self.size * self.SS)
        self.fn(p, lt, D, self.spec, pulse)
        im = p.im.resize((self.size, self.size), Image.LANCZOS)
        dx = (1 - a) * (60 if self.side == "right" else -60)
        paste(fr, with_alpha(im, a * out), self.cx - self.size / 2 + dx, self.cy - self.size / 2)
        if self.chip:
            self.draw_chip(fr, lt, a * out)

    def draw_chip(self, fr, lt, a):
        lab, val = self.chip
        H = fr.height
        f1, f2 = font(F_UI2, H * 0.019), font(F_UI, H * 0.029)
        w = int(max(f1.getlength(lab), f2.getlength(val)) + H * 0.05)
        h = int(H * 0.085)
        S = 2
        im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), radius=14 * S, fill=(22, 20, 24, 225), outline=(255, 255, 255, 40), width=S)
        d.text((H * 0.025 * S, h * S * 0.3), lab, font=font(F_UI2, H * 0.019 * S), fill=(170, 170, 175, 255), anchor="lm")
        d.text((H * 0.025 * S, h * S * 0.68), val, font=font(F_UI, H * 0.029 * S), fill=(255, 255, 255, 255), anchor="lm")
        im = im.resize((w, h), Image.LANCZOS)
        e = ease_back((lt - 0.25) / 0.4)
        if lt < 0.25:
            return
        x = self.cx - self.size / 2 + (0 if self.side == "left" else self.size - w)
        y = self.cy - self.size / 2 - h * 0.2 + (1 - e) * 14
        paste(fr, with_alpha(im, a * clamp(e)), x, y)


# --------------------------------------------------------------------- video
class Clip:
    def __init__(self, cfg):
        self.cfg = cfg
        self.W, self.H = int(cfg.get("width", 1280)), int(cfg.get("height", 960))
        self.fps = int(cfg.get("fps", 30))
        self.t0 = float(cfg.get("clip_start", 0))
        self.duration = float(cfg.get("duration", 30))
        self.bg = Backdrop(self.W, self.H, cfg.get("palette", {}))
        reveal = float(cfg.get("reveal", 0.85))
        lines = cfg["lines"]
        for i, l in enumerate(lines):
            if l.get("end") is None:
                l["end"] = lines[i + 1]["start"] if i + 1 < len(lines) else l["start"] + 4
        self.items = []
        for i, l in enumerate(lines):
            side = "left" if i % 2 == 0 else "right"
            acc = tuple(l.get("accent", YELLOW))
            self.items.append((l, Chunks(l, self.W, self.H, side, acc, reveal),
                               Visual(l, self.W, self.H, "right" if side == "left" else "left")))

    def pulse(self, song_t):
        bpm = self.cfg.get("bpm")
        if not bpm:
            return 0.0
        P = 60.0 / float(bpm)
        x = song_t - float(self.cfg.get("beat_offset", 0))
        n = int(x // P)
        return (0.9 if n % 4 == 0 else 0.5) * math.exp(-(x - n * P) * 7)

    def frame(self, t):
        st = t + self.t0
        pu = self.pulse(st)
        fr = self.bg.frame(t, pu * 0.6)
        cur = None
        for item in self.items:
            if item[0]["start"] <= st < item[0]["end"]:
                cur = item
        if cur is None:
            prev = [it for it in self.items if it[0]["start"] <= st]
            cur = prev[-1] if prev else None
        if cur:
            l, ch, vis = cur
            if st < l["end"]:
                vis.draw(fr, st, pu)
            ch.draw(fr, st, pu)
        return fr.convert("RGB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("-o", "--output")
    ap.add_argument("--preview", type=float)
    ap.add_argument("--silent", action="store_true")
    a = ap.parse_args()
    base = os.path.dirname(os.path.abspath(a.config))
    cfg = json.load(open(a.config, encoding="utf-8"))
    if "duration_override" in cfg:
        cfg["duration"] = cfg["duration_override"]
    v = Clip(cfg)
    if a.preview is not None:
        v.frame(a.preview).save(a.output or "preview.png")
        return
    out = a.output or os.path.splitext(a.config)[0] + ".mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{v.W}x{v.H}", "-r", str(v.fps), "-i", "-"]
    audio = cfg.get("audio")
    if audio and not a.silent:
        if not os.path.isabs(audio):
            audio = os.path.join(base, audio)
        cmd += ["-ss", str(cfg.get("audio_start", v.t0)), "-i", audio, "-map", "0:v", "-map", "1:a",
                "-c:a", "aac", "-b:a", "192k", "-af", "afade=t=out:st=%.2f:d=0.6" % (v.duration - 0.6)]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-t", f"{v.duration:.3f}", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = int(v.duration * v.fps)
    for k in range(total):
        p.stdin.write(v.frame(k / v.fps).tobytes())
        if k % 60 == 0:
            print(f"\r{k * 100 // total:3d}%", end="", file=sys.stderr, flush=True)
    p.stdin.close()
    p.wait()
    print(f"\rFertig: {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
