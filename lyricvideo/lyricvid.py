#!/usr/bin/env python3
"""lyricvid – Kinetic-Typography-Lyricvideos im "App-Karten"-Stil.

Jede Lyric-Zeile wird Wort für Wort eingeblendet (Schlüsselwörter farbig/kursiv
mit *Sternchen* markiert), rechts daneben animiert eine passende App-Karte
(Kontostand, Aktie, Standort, Route, Suche, Lieferung, Chat, Einstellungen).

Befehle:
  python3 lyricvid.py render song.json -o song.mp4          # Video rendern
  python3 lyricvid.py render song.json --preview 5.2 -o f.png # Einzelbild prüfen
  python3 lyricvid.py from-lrc song.lrc -o song.json --artist "X" --title "Y"
"""
import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# --------------------------------------------------------------------------- fonts
FONT_DIRS = ["/usr/share/fonts/opentype/inter/", os.path.join(os.path.dirname(__file__), "fonts/")]
_font_cache = {}


def font(name, size):
    key = (name, int(size))
    if key not in _font_cache:
        f = None
        for d in FONT_DIRS:
            p = os.path.join(d, name)
            if os.path.exists(p):
                f = ImageFont.truetype(p, int(size))
                break
        if f is None:
            fb = "DejaVuSans-Bold.ttf" if "Bold" in name else "DejaVuSans.ttf"
            f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/" + fb, int(size))
        _font_cache[key] = f
    return _font_cache[key]


F_HEAD = "InterDisplay-Bold.otf"
F_HEAD_IT = "InterDisplay-BoldItalic.otf"
F_BOLD = "Inter-Bold.otf"
F_SEMI = "Inter-SemiBold.otf"
F_MED = "Inter-Medium.otf"

# -------------------------------------------------------------------------- themes
THEMES = {
    "nacht-gold": dict(bg=(10, 9, 8), glow=(110, 78, 18), accent=(255, 190, 40), dark=True),
    "nacht-gruen": dict(bg=(7, 11, 9), glow=(18, 105, 48), accent=(70, 225, 120), dark=True),
    "nacht-rot": dict(bg=(12, 7, 10), glow=(120, 18, 48), accent=(255, 50, 95), dark=True),
    "nacht-blau": dict(bg=(7, 9, 16), glow=(25, 65, 155), accent=(80, 155, 255), dark=True),
    "nacht-lila": dict(bg=(10, 7, 16), glow=(85, 35, 145), accent=(185, 120, 255), dark=True),
    "hell-rosa": dict(bg=(241, 239, 241), glow=(252, 205, 210), accent=(228, 38, 52), dark=False),
    "hell-grau": dict(bg=(238, 238, 240), glow=(255, 228, 195), accent=(240, 155, 15), dark=False),
    "hell-blau": dict(bg=(238, 240, 244), glow=(200, 220, 255), accent=(30, 110, 240), dark=False),
}
THEME_CYCLE = ["nacht-gold", "hell-rosa", "nacht-rot", "hell-grau", "nacht-gruen", "nacht-lila", "hell-blau", "nacht-blau"]


def theme(name):
    t = dict(THEMES.get(name, THEMES["nacht-gold"]))
    if t["dark"]:
        t.update(text=(255, 255, 255), card=(27, 27, 31), card_fg=(245, 245, 247), on_accent=(10, 10, 10))
    else:
        t.update(text=(18, 18, 22), card=(255, 255, 255), card_fg=(20, 20, 24), on_accent=(255, 255, 255))
    t["muted"] = mix(t["card"], t["card_fg"], 0.5)
    t["name"] = name
    return t


def mix(a, b, k):
    return tuple(int(round(a[i] + (b[i] - a[i]) * k)) for i in range(3))


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_io(x):
    x = clamp(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_back(x):
    x = clamp(x)
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def de_num(v, dec=0):
    s = f"{v:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def with_alpha(im, a):
    if a >= 0.999:
        return im
    im = im.copy()
    im.putalpha(im.getchannel("A").point(lambda v: int(v * a)))
    return im


# ---------------------------------------------------------------------- background
class Background:
    PAD = 40

    def __init__(self, th, W, H, seed=1):
        P = self.PAD
        w, h = W + 2 * P, H + 2 * P
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        g1 = np.exp(-(((xx - 0.16 * w) / (0.42 * w)) ** 2 + ((yy - 0.12 * h) / (0.62 * h)) ** 2))
        g2 = 0.55 * np.exp(-(((xx - 0.92 * w) / (0.33 * w)) ** 2 + ((yy - 1.02 * h) / (0.45 * h)) ** 2))
        g = np.clip(g1 + g2, 0, 1)[..., None]
        base = np.array(th["bg"], np.float32)
        glow = np.array(th["glow"], np.float32)
        if th["dark"]:
            img = base + glow * g * 0.95
            r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
            img *= (1 - 0.32 * np.clip(r2, 0, 1.6))[..., None]
        else:
            img = base * (1 - g * 0.75) + glow * g * 0.75
        rng = np.random.default_rng(seed)
        img += rng.normal(0, 1.6, img.shape[:2])[..., None]
        self.img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
        if th["dark"]:
            br = img + glow * g * 0.55
        else:
            br = img * (1 - g * 0.3) + glow * g * 0.3
        self.bright = Image.fromarray(np.clip(br, 0, 255).astype(np.uint8), "RGB")
        self.W, self.H = W, H
        self.th = th
        r = random.Random(seed)
        self.parts = [(r.random(), r.random(), r.uniform(0.6, 1.8), r.uniform(0.004, 0.018), r.random() * 6.28)
                      for _ in range(70)]

    def frame(self, t, pulse=0.0):
        P = self.PAD
        ox = int(P + math.sin(t * 0.35) * P * 0.6)
        oy = int(P + math.cos(t * 0.27) * P * 0.6)
        im = self.img.crop((ox, oy, ox + self.W, oy + self.H))
        if pulse > 0.02:
            im = Image.blend(im, self.bright.crop((ox, oy, ox + self.W, oy + self.H)), min(1.0, pulse))
        d = ImageDraw.Draw(im)
        dot = (255, 255, 255) if self.th["dark"] else (0, 0, 0)
        for x, y, r, sp, ph in self.parts:
            px = x * self.W
            py = ((y - t * sp) % 1.0) * self.H
            a = (0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 1.7 + ph))) * (0.55 if self.th["dark"] else 0.12)
            c = mix(self.th["bg"], dot, a)
            d.ellipse((px - r, py - r, px + r, py + r), fill=c)
        return im


# --------------------------------------------------------------------- text block
class LyricText:
    def __init__(self, text, label, th, W, H, start, end, words_timing=None, reveal=None):
        self.th, self.W, self.H, self.start, self.end = th, W, H, start, end
        tokens, hl, ad = [], False, False
        self.adlib = []
        for raw in text.split():
            s = raw
            open_ = s.startswith("*")
            close = s.rstrip(",.!?:;").endswith("*")
            if open_:
                hl = True
            clean = s.replace("*", "")
            if clean.startswith("("):
                ad = True
            tokens.append((clean, hl))
            self.adlib.append(ad)
            if clean.rstrip(",.!?").endswith(")"):
                ad = False
            if close:
                hl = False
        self.tokens = tokens
        fs = int(H * 0.074)
        maxw = W * 0.47
        while True:
            lines = self._wrap(fs, maxw)
            if len(lines) <= 4 or fs < H * 0.04:
                break
            fs = int(fs * 0.9)
        self.fs = fs
        lh = fs * 1.13
        x0 = W * 0.075
        top = H / 2 - len(lines) * lh / 2 + H * 0.025
        pad = int(fs * 0.4)
        asc = font(F_HEAD, fs).getmetrics()[0]
        self.items = []
        for li, line in enumerate(lines):
            x = x0
            for (w, h) in line:
                f = font(F_HEAD_IT if h else F_HEAD, fs)
                col = th["accent"] if h else th["text"]
                if self.adlib[len(self.items)]:
                    col = mix(th["bg"], col, 0.5)
                wl = f.getlength(w)
                im = Image.new("RGBA", (int(wl) + 2 * pad, int(fs * 1.35) + 2 * pad), (0, 0, 0, 0))
                ImageDraw.Draw(im).text((pad, pad + asc), w, font=f, fill=col + (255,), anchor="ls")
                blur = im.filter(ImageFilter.GaussianBlur(fs * 0.13))
                self.items.append(dict(sharp=im, blur=blur, x=int(x - pad), y=int(top + li * lh - pad),
                                       wl=wl, hl=h, bx=x, by=top + li * lh))
                x += wl + f.getlength(" ")
        n = len(self.items)
        D = end - start
        window = D * reveal if reveal else min(D * 0.72, max(0.5, n * 0.3))
        wts = [max(1, len(re.findall(r"[aeiouyäöü]+", it_w.lower()))) for it_w in (t_[0] for t_ in tokens)]
        cum = np.cumsum([0] + wts[:-1]) / max(1, sum(wts))
        if words_timing and len(words_timing) == n:
            self.times = [float(v) for v in words_timing]
        else:
            self.times = [start + 0.02 + float(cum[i]) * window for i in range(n)]
        self.label = label
        self.label_pos = (x0, top - fs * 0.62)
        hls = [i for i, it in enumerate(self.items) if it["hl"]]
        self.ul = hls[-1] if hls else None

    def _wrap(self, fs, maxw):
        lines, cur, cw = [], [], 0
        for w, h in self.tokens:
            f = font(F_HEAD_IT if h else F_HEAD, fs)
            wl = f.getlength(w)
            sp = f.getlength(" ")
            if cur and cw + sp + wl > maxw:
                lines.append(cur)
                cur, cw = [], 0
            cw = cw + (sp if cur else 0) + wl
            cur.append((w, h))
        if cur:
            lines.append(cur)
        return lines

    def draw(self, fr, t):
        th = self.th
        if self.label:
            la = ease_out((t - self.start) / 0.4)
            d = ImageDraw.Draw(fr)
            col = mix(th["bg"], th["text"], 0.55 * la)
            d.text(self.label_pos, self.label, font=font(F_MED, self.H * 0.021), fill=col + (255,), anchor="lb")
        for i, it in enumerate(self.items):
            p = ease_out((t - self.times[i]) / 0.24)
            if p <= 0:
                fr.alpha_composite(with_alpha(it["blur"], 0.17), (it["x"], it["y"]))
            else:
                dy = int((1 - p) * self.fs * 0.18)
                if p < 1:
                    fr.alpha_composite(with_alpha(it["blur"], 0.17 + (1 - p) * 0.5), (it["x"], it["y"] + dy))
                fr.alpha_composite(with_alpha(it["sharp"], p), (it["x"], it["y"] + dy))
        if self.ul is not None:
            it = self.items[self.ul]
            p = ease_io((t - self.times[self.ul] - 0.2) / 0.4)
            if p > 0:
                self._squiggle(fr, it, p)

    def _squiggle(self, fr, it, p):
        S = 2
        w = int(it["wl"] + 10)
        h = int(self.fs * 0.35)
        im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        n = 40
        pts = []
        for k in range(int(n * p) + 1):
            x = k / n * (w - 6) + 3
            y = h / 2 + math.sin(k / n * math.pi * 5) * h * 0.18 + (k / n) * h * 0.12 - h * 0.1
            pts.append((x * S, y * S))
        if len(pts) > 1:
            d.line(pts, fill=self.th["accent"] + (255,), width=int(self.fs * 0.075 * S), joint="curve")
        im = im.resize((w, h), Image.LANCZOS)
        fr.alpha_composite(im, (int(it["bx"] - 3), int(it["by"] + self.fs * 1.02)))


# --------------------------------------------------------------------------- cards
CARD_H = dict(wallet=0.165, stock=0.20, location=0.25, route=0.23, search=0.23,
              toggles=0.165, info=0.155, delivery=0.175, message=0.23, compare=0.125)


class Card:
    S = 2

    def __init__(self, spec, th, W, H, start, end, seed):
        self.spec, self.th, self.W, self.H, self.start, self.end = spec, th, W, H, start, end
        self.type = spec.get("type", "wallet")
        self.cw = int(W * 0.30)
        self.ch = int(W * CARD_H.get(self.type, 0.2))
        self.x = int(W * 0.635)
        self.y = int(H / 2 - self.ch / 2 + H * 0.01)
        self.seed = seed
        sh = Image.new("RGBA", (self.cw + 120, self.ch + 120), (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle((60, 70, 60 + self.cw, 70 + self.ch), radius=22,
                                             fill=(0, 0, 0, 150 if th["dark"] else 45))
        self.shadow = sh.filter(ImageFilter.GaussianBlur(22))
        self.mask = Image.new("L", (self.cw * self.S, self.ch * self.S), 0)
        ImageDraw.Draw(self.mask).rounded_rectangle((0, 0, self.cw * self.S - 1, self.ch * self.S - 1),
                                                    radius=20 * self.S, fill=255)

    def draw(self, fr, t):
        a = ease_out((t - self.start - 0.05) / 0.45)
        if a <= 0:
            return
        lt = t - self.start
        D = self.end - self.start
        S = self.S
        im = Image.new("RGBA", (self.cw * S, self.ch * S), self.th["card"] + (255,))
        d = ImageDraw.Draw(im)
        u = self.cw / 400 * S
        getattr(self, "c_" + self.type, self.c_wallet)(im, d, u, lt, D, self.spec)
        th = self.th
        border = mix(th["card"], th["card_fg"], 0.1 if th["dark"] else 0.06)
        d.rounded_rectangle((0, 0, self.cw * S - 1, self.ch * S - 1), radius=20 * S, outline=border, width=S)
        im.putalpha(self.mask)
        im = im.resize((self.cw, self.ch), Image.LANCZOS)
        dy = int((1 - a) * 34)
        fr.alpha_composite(with_alpha(self.shadow, a), (self.x - 60, self.y - 60 + dy))
        fr.alpha_composite(with_alpha(im, a), (self.x, self.y + dy))

    # ---- helpers
    def P(self, u):
        return 22 * u

    def txt(self, d, xy, s, size, fam=F_SEMI, fill=None, anchor="la"):
        if size < 16 * self.cw / 400 * self.S:
            size *= 1.15
        d.text(xy, str(s), font=font(fam, size), fill=(fill or self.th["card_fg"]) + (255,), anchor=anchor)

    def header(self, d, u, title, right=None, right_col=None):
        P = self.P(u)
        self.txt(d, (P, P), title, 15 * u, F_BOLD)
        if right:
            self.txt(d, (self.cw * self.S - P, P + 2 * u), right, 11.5 * u, F_SEMI,
                     right_col or self.th["muted"], "ra")

    def mapimg(self, w, h, u):
        th = self.th
        base = mix(th["card"], th["card_fg"], 0.07 if th["dark"] else 0.045)
        street = mix(th["card"], th["card_fg"], 0.16 if th["dark"] else 0.11)
        block = mix(th["card"], th["card_fg"], 0.1 if th["dark"] else 0.075)
        im = Image.new("RGBA", (int(w), int(h)), base + (255,))
        d = ImageDraw.Draw(im)
        r = random.Random(self.seed)
        for _ in range(14):
            bx, by = r.uniform(0, w), r.uniform(0, h)
            d.rounded_rectangle((bx, by, bx + r.uniform(30, 70) * u, by + r.uniform(20, 45) * u),
                                radius=5 * u, fill=block)
        for _ in range(4):
            y = r.uniform(0.1, 0.9) * h
            d.line((0, y, w, y + r.uniform(-15, 15) * u), fill=street, width=int(r.choice([5, 8]) * u))
        for _ in range(4):
            x = r.uniform(0.1, 0.9) * w
            d.line((x, 0, x + r.uniform(-20, 20) * u, h), fill=street, width=int(r.choice([5, 8]) * u))
        d.line((0, h * 0.85, w, h * 0.15), fill=street, width=int(11 * u))
        return im

    def paste_round(self, im, src, xy, rad):
        m = Image.new("L", src.size, 0)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, src.size[0] - 1, src.size[1] - 1), radius=rad, fill=255)
        im.paste(src, (int(xy[0]), int(xy[1])), m)

    def pin(self, d, u, cx, cy, col):
        r = 11 * u
        d.polygon([(cx - r * 0.8, cy - r * 1.2), (cx + r * 0.8, cy - r * 1.2), (cx, cy + r * 0.2)], fill=col)
        d.ellipse((cx - r, cy - r * 2.6, cx + r, cy - r * 0.6), fill=col)
        d.ellipse((cx - r * 0.38, cy - r * 1.98, cx + r * 0.38, cy - r * 1.22), fill=(255, 255, 255))

    # ---- card types
    def c_wallet(self, im, d, u, lt, D, c):
        P = self.P(u)
        W2, H2 = im.size
        self.txt(d, (P, P), c.get("title", "Kontostand"), 12.5 * u, F_SEMI, self.th["muted"])
        e = ease_io((lt - 0.25) / max(0.4, D * 0.7))
        a, b = float(c.get("from", 0)), float(c.get("to", 10000))
        val = a + (b - a) * e
        self.txt(d, (P, P + 24 * u), de_num(val) + " " + c.get("currency", "€"), 40 * u, F_HEAD)
        self.txt(d, (P, H2 - P), c.get("left", "Alle"), 11.5 * u, F_SEMI, self.th["muted"], "ld")
        if e > 0.92 and c.get("note"):
            self.txt(d, (W2 - P, H2 - P), c["note"], 11.5 * u, F_BOLD, self.th["accent"], "rd")

    def c_stock(self, im, d, u, lt, D, c):
        P = self.P(u)
        W2, H2 = im.size
        e = ease_io((lt - 0.25) / max(0.4, D * 0.75))
        a, b = float(c.get("from", 1000)), float(c.get("to", 40000))
        val = a + (b - a) * e
        pct = (val / a - 1) * 100 if a else 0
        self.txt(d, (P, P), c.get("name", "PARA"), 14 * u, F_BOLD)
        self.txt(d, (W2 - P, P + 1 * u), f"+{de_num(pct, 1)}%", 12 * u, F_BOLD, self.th["accent"], "ra")
        self.txt(d, (P, P + 22 * u), de_num(val) + " " + c.get("currency", "€"), 30 * u, F_HEAD)
        r = random.Random(self.seed)
        n = 46
        v, ys = 0.0, []
        for i in range(n):
            v += r.gauss(0.35 + i / n * 0.9, 1.1)
            ys.append(v)
        lo, hi = min(ys), max(ys)
        x0, x1, y0, y1 = P, W2 - P, P + 72 * u, H2 - P
        pts = [(x0 + i / (n - 1) * (x1 - x0), y1 - (ys[i] - lo) / (hi - lo + 1e-6) * (y1 - y0)) for i in range(n)]
        k = max(2, int(e * n))
        seg = pts[:k]
        fillc = mix(self.th["card"], self.th["accent"], 0.14)
        d.polygon(seg + [(seg[-1][0], y1), (seg[0][0], y1)], fill=fillc)
        d.line(seg, fill=self.th["accent"], width=int(3 * u), joint="curve")
        hx, hy = seg[-1]
        d.ellipse((hx - 5 * u, hy - 5 * u, hx + 5 * u, hy + 5 * u), fill=self.th["accent"])

    def c_location(self, im, d, u, lt, D, c):
        P = self.P(u)
        W2, H2 = im.size
        live = 0.5 + 0.5 * math.sin(lt * 6)
        self.header(d, u, c.get("title", "Standort"), "●  " + c.get("status", "Live"),
                    mix(self.th["muted"], self.th["accent"], live))
        mx, my, mw, mh = P, P + 34 * u, W2 - 2 * P, H2 - 2 * P - 34 * u - 30 * u
        m = self.mapimg(mw, mh, u)
        md = ImageDraw.Draw(m)
        cx, cy = mw * 0.5, mh * 0.62
        for j in range(2):
            ph = ((lt * 0.7 + j * 0.5) % 1.0)
            if lt > 0.6:
                rr = (8 + ph * 46) * u
                col = mix(mix(self.th["card"], self.th["card_fg"], 0.07), self.th["accent"], (1 - ph) * 0.8)
                md.ellipse((cx - rr, cy - rr * 0.6, cx + rr, cy + rr * 0.6), outline=col, width=int(2.5 * u))
        pd = ease_back((lt - 0.25) / 0.5)
        if lt > 0.25:
            self.pin(md, u, cx, cy - (1 - pd) * 70 * u, self.th["accent"])
        self.paste_round(im, m, (mx, my), 12 * u)
        if lt > 0.7:
            self.txt(d, (P, H2 - P), c.get("place", "Unbekannt"), 13 * u, F_BOLD, anchor="ld")
            self.txt(d, (W2 - P, H2 - P), c.get("note", "Standort geteilt"), 11.5 * u, F_SEMI,
                     self.th["muted"], "rd")

    def c_route(self, im, d, u, lt, D, c):
        P = self.P(u)
        W2, H2 = im.size
        e = ease_io((lt - 0.2) / max(0.5, D * 0.72))
        self.header(d, u, c.get("title", "Route"), c.get("status", "Angekommen") if e >= 1 else c.get("eta", "Unterwegs"),
                    self.th["accent"] if e >= 1 else None)
        mx, my, mw, mh = P, P + 34 * u, W2 - 2 * P, H2 - 2 * P - 34 * u - 30 * u
        m = self.mapimg(mw, mh, u)
        md = ImageDraw.Draw(m)
        path = [(0.14, 0.24), (0.14, 0.62), (0.5, 0.62), (0.5, 0.82), (0.86, 0.82)]
        pts = [(x * mw, y * mh) for x, y in path]
        lens = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        tot = sum(lens)
        goal, acc, seg = e * tot, 0, [pts[0]]
        for i, L in enumerate(lens):
            if acc + L >= goal:
                k = (goal - acc) / L if L else 0
                seg.append((pts[i][0] + (pts[i + 1][0] - pts[i][0]) * k, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * k))
                break
            acc += L
            seg.append(pts[i + 1])
        ex, ey = pts[-1]
        md.ellipse((ex - 7 * u, ey - 7 * u, ex + 7 * u, ey + 7 * u), outline=self.th["accent"], width=int(3 * u))
        if len(seg) > 1:
            md.line(seg, fill=self.th["accent"], width=int(5 * u), joint="curve")
        hx, hy = pts[0]
        house = self.th["card_fg"]
        md.rectangle((hx - 8 * u, hy - 6 * u, hx + 8 * u, hy + 8 * u), fill=house)
        md.polygon([(hx - 11 * u, hy - 5 * u), (hx + 11 * u, hy - 5 * u), (hx, hy - 15 * u)], fill=self.th["accent"])
        cx, cy = seg[-1]
        md.ellipse((cx - 7 * u, cy - 7 * u, cx + 7 * u, cy + 7 * u), fill=(255, 255, 255), outline=self.th["accent"],
                   width=int(3 * u))
        self.paste_round(im, m, (mx, my), 12 * u)
        self.txt(d, (P, H2 - P), c.get("from", "Start"), 11.5 * u, F_SEMI, self.th["muted"], "ld")
        self.txt(d, (W2 - P, H2 - P), c.get("to", "Ziel"), 12 * u, F_BOLD, anchor="rd")

    def c_search(self, im, d, u, lt, D, c):
        P = self.P(u)
        W2, H2 = im.size
        q = c.get("query", "Suche")
        bar = mix(self.th["card"], self.th["card_fg"], 0.08)
        d.rounded_rectangle((P, P, W2 - P, P + 38 * u), radius=19 * u, fill=bar)
        gx, gy = P + 19 * u, P + 19 * u
        d.ellipse((gx - 6 * u, gy - 6 * u, gx + 5 * u, gy + 5 * u), outline=self.th["muted"], width=int(2 * u))
        d.line((gx + 4 * u, gy + 4 * u, gx + 9 * u, gy + 9 * u), fill=self.th["muted"], width=int(2 * u))
        tdur = min(1.2, D * 0.4)
        n = int(len(q) * clamp((lt - 0.15) / tdur))
        shown = q[:n]
        self.txt(d, (P + 36 * u, gy), shown, 13 * u, F_SEMI, anchor="lm")
        if int(lt * 2.5) % 2 == 0 or n < len(q):
            cx = P + 36 * u + font(F_SEMI, 13 * u).getlength(shown) + 2 * u
            d.line((cx, gy - 8 * u, cx, gy + 8 * u), fill=self.th["accent"], width=int(2 * u))
        done = 0.15 + tdur
        res = c.get("results", [q + " – Bedeutung", q + " Lyrics", q + " live"])
        for i, rtxt in enumerate(res[:3]):
            a = ease_out((lt - done - i * 0.2) / 0.3)
            if a <= 0:
                continue
            y = P + 56 * u + i * 22 * u + (1 - a) * 6 * u
            col = mix(self.th["card"], self.th["card_fg"], 0.8 * a)
            d.ellipse((P + 2 * u, y + 4 * u, P + 7 * u, y + 9 * u), fill=mix(self.th["card"], self.th["accent"], a))
            self.txt(d, (P + 16 * u, y), rtxt, 11.5 * u, F_MED, col)
        e = ease_io((lt - done) / max(0.4, D - done - 0.3))
        self.txt(d, (P, H2 - P), "Treffer", 11.5 * u, F_SEMI, self.th["muted"], "ld")
        self.txt(d, (W2 - P, H2 - P), de_num(float(c.get("count", 1200000)) * e), 12 * u, F_BOLD, self.th["accent"], "rd")

    def c_toggles(self, im, d, u, lt, D, c):
        P = self.P(u)
        W2, H2 = im.size
        self.txt(d, (P, P), c.get("title", "Fokus"), 15 * u, F_BOLD)
        items = c.get("items", [["Mitteilungen", False], ["Anrufe", False], ["Gerade", True], ["Drama", True]])
        ons = [i for i, it in enumerate(items) if it[1]]
        step = max(0.25, (D * 0.6) / max(1, len(ons)))
        for i, (lab, on) in enumerate(items):
            y = P + 40 * u + i * 29 * u
            self.txt(d, (P, y + 11 * u), lab, 12.5 * u, F_MED, anchor="lm")
            k = ease_io((lt - 0.4 - ons.index(i) * step) / 0.22) if on else 0
            x1 = W2 - P
            x0 = x1 - 40 * u
            off = mix(self.th["card"], self.th["card_fg"], 0.2)
            d.rounded_rectangle((x0, y, x1, y + 22 * u), radius=11 * u, fill=mix(off, self.th["accent"], k))
            kx = x0 + 11 * u + k * 18 * u
            d.ellipse((kx - 8.5 * u, y + 2.5 * u, kx + 8.5 * u, y + 19.5 * u), fill=(255, 255, 255))

    def c_delivery(self, im, d, u, lt, D, c):
        P = self.P(u)
        W2, H2 = im.size
        e = ease_io((lt - 0.3) / max(0.5, D * 0.7))
        st = c.get("status_to", "Zugestellt") if e >= 1 else c.get("status_from", "Unterwegs")
        self.header(d, u, c.get("title", "Lieferung"), st, self.th["accent"] if e >= 1 else None)
        y = P + 34 * u
        box = mix(self.th["card"], self.th["card_fg"], 0.08)
        d.rounded_rectangle((P, y, P + 36 * u, y + 36 * u), radius=9 * u, fill=box)
        bx, by = P + 18 * u, y + 18 * u
        d.rectangle((bx - 9 * u, by - 6 * u, bx + 9 * u, by + 9 * u), fill=mix(self.th["card"], self.th["accent"], 0.8))
        d.line((bx, by - 6 * u, bx, by + 9 * u), fill=self.th["card"], width=int(2 * u))
        self.txt(d, (P + 48 * u, y + 2 * u), c.get("item", "1x Paket"), 13 * u, F_BOLD)
        self.txt(d, (P + 48 * u, y + 20 * u), c.get("sub", "Express"), 11 * u, F_MED, self.th["muted"])
        py = H2 - P - 28 * u
        d.rounded_rectangle((P, py, W2 - P, py + 6 * u), radius=3 * u, fill=box)
        d.rounded_rectangle((P, py, P + max(6 * u, (W2 - 2 * P) * e), py + 6 * u), radius=3 * u, fill=self.th["accent"])
        self.txt(d, (P, H2 - P), c.get("left", "Gestartet"), 11 * u, F_SEMI, self.th["muted"], "ld")
        self.txt(d, (W2 - P, H2 - P), c.get("eta", "Heute"), 11.5 * u, F_BOLD, self.th["accent"], "rd")

    def c_message(self, im, d, u, lt, D, c):
        P = self.P(u)
        W2, H2 = im.size
        name = c.get("from", "Unbekannt")
        d.ellipse((P, P, P + 30 * u, P + 30 * u), fill=self.th["accent"])
        self.txt(d, (P + 15 * u, P + 15 * u), name[:1].upper(), 14 * u, F_BOLD, self.th["on_accent"], "mm")
        self.txt(d, (P + 40 * u, P), name, 13.5 * u, F_BOLD)
        self.txt(d, (P + 40 * u, P + 17 * u), "online", 10.5 * u, F_MED, self.th["accent"])
        msgs = c.get("messages", [["in", "Wo bist du?"], ["out", "Schick dir den Standort"]])
        gap = max(0.55, D * 0.65 / max(1, len(msgs)))
        y = P + 46 * u
        f = font(F_MED, 12 * u)
        for i, (side, text) in enumerate(msgs):
            t0 = 0.35 + i * gap
            if lt < t0 - 0.4:
                break
            tw = min(f.getlength(text), W2 * 0.62)
            bw, bh = tw + 22 * u, 28 * u
            inc = side == "in"
            x0 = P if inc else W2 - P - bw
            fill = mix(self.th["card"], self.th["card_fg"], 0.1) if inc else self.th["accent"]
            if lt < t0 and inc:
                d.rounded_rectangle((x0, y, x0 + 46 * u, y + bh), radius=14 * u, fill=fill)
                for k in range(3):
                    a = 0.5 + 0.5 * math.sin(lt * 9 - k)
                    cx = x0 + 13 * u + k * 10 * u
                    d.ellipse((cx - 3 * u, y + bh / 2 - 3 * u, cx + 3 * u, y + bh / 2 + 3 * u),
                              fill=mix(fill, self.th["card_fg"], 0.3 + 0.5 * a))
                break
            if lt < t0:
                break
            a = ease_out((lt - t0) / 0.25)
            yy = y + (1 - a) * 8 * u
            d.rounded_rectangle((x0, yy, x0 + bw, yy + bh), radius=14 * u, fill=mix(self.th["card"], fill, a))
            self.txt(d, (x0 + 11 * u, yy + bh / 2), text, 12 * u, F_MED,
                     mix(self.th["card"], self.th["card_fg"] if inc else self.th["on_accent"], a), "lm")
            y += bh + 8 * u

    def c_info(self, im, d, u, lt, D, c):
        P = self.P(u)
        W2, H2 = im.size
        self.header(d, u, c.get("title", "Info"), c.get("status"), self.th["accent"])
        a = ease_out((lt - 0.15) / 0.35)
        self.txt(d, (P, P + 28 * u + (1 - a) * 6 * u), c.get("big", ""), 28 * u, F_HEAD,
                 mix(self.th["card"], self.th["card_fg"], a))
        rows = c.get("rows", [])
        step = max(0.2, min(0.45, (D * 0.6) / max(1, len(rows))))
        for i, (k, v) in enumerate(rows[:3]):
            b = ease_out((lt - 0.4 - i * step) / 0.3)
            if b <= 0:
                continue
            y = P + 72 * u + i * 24 * u
            d.line((P, y - 5 * u, W2 - P, y - 5 * u), fill=mix(self.th["card"], self.th["card_fg"], 0.08), width=max(1, int(u)))
            self.txt(d, (P, y), k, 11.5 * u, F_SEMI, mix(self.th["card"], self.th["muted"], b))
            last = i == len(rows[:3]) - 1
            self.txt(d, (W2 - P, y), v, 12 * u, F_BOLD,
                     mix(self.th["card"], self.th["accent"] if last else self.th["card_fg"], b), "ra")

    def c_compare(self, im, d, u, lt, D, c):
        P = self.P(u)
        W2, H2 = im.size
        self.txt(d, (P, P), c.get("title", "Vergleich"), 15 * u, F_BOLD)
        rows = c.get("rows", [["Die anderen", 12], ["Wir", 96]])
        for i, (lab, val) in enumerate(rows[:3]):
            t0 = 0.3 + i * 0.45
            a = ease_out((lt - t0) / 0.35)
            if a <= 0:
                continue
            y = P + 38 * u + i * 34 * u
            best = i == len(rows) - 1
            box = mix(self.th["card"], self.th["card_fg"], 0.07)
            d.rounded_rectangle((P, y, W2 - P, y + 28 * u), radius=8 * u, fill=box)
            e = ease_io((lt - t0) / 0.8)
            col = self.th["accent"] if best else mix(self.th["card"], self.th["card_fg"], 0.35)
            d.rounded_rectangle((P, y, P + (W2 - 2 * P) * float(val) / 100 * e, y + 28 * u), radius=8 * u,
                                fill=mix(box, col, 0.35))
            self.txt(d, (P + 10 * u, y + 14 * u), lab, 12 * u, F_SEMI, anchor="lm")
            self.txt(d, (W2 - P - 10 * u, y + 14 * u), f"{int(float(val) * e)}%", 12 * u, F_BOLD,
                     self.th["accent"] if best else self.th["muted"], "rm")


# ------------------------------------------------------------------ auto selection
KEYWORDS = [
    ("location", ["standort", "wo bist", "gps", "viertel", "block", "kiez", "hood", "adresse", "pin"]),
    ("route", ["fahr", "auto", "wagen", "benz", "amg", "bmw", "route", "straße", "flucht", "weg ", "unterwegs"]),
    ("stock", ["aktie", "kurs", "steig", "hoch", "chart", "bitcoin", "krypto", "invest"]),
    ("wallet", ["geld", "€", "euro", "para", "cash", "batzen", "taschengeld", "konto", "scheine", "k "]),
    ("message", ["handy", "ruf", "schreib", "nachricht", "anruf", "call", "dm", "whatsapp", "insta"]),
    ("delivery", ["bestell", "liefer", "paket", "post"]),
    ("toggles", ["fokus", "modus", "egal", "aus", "stumm", "lautlos"]),
    ("search", ["wie ", "warum", "wer ", "was ", "google", "such", "frag"]),
]
CARD_ROTATION = ["wallet", "search", "stock", "message", "location", "toggles", "delivery", "route"]


def auto_card(text, idx):
    low = " " + text.lower().replace("*", "") + " "
    for typ, kws in KEYWORDS:
        if any(k in low for k in kws):
            break
    else:
        typ = CARD_ROTATION[idx % len(CARD_ROTATION)]
    hl = re.findall(r"\*([^*]+)\*", text)
    key = (hl[0] if hl else text.split()[0]).strip(" ,.!?")
    plain = text.replace("*", "")
    r = random.Random(text)
    base = dict(type=typ)
    if typ == "wallet":
        base.update(title="Kontostand", **{"from": r.randint(1, 9) * 1000, "to": r.randint(20, 99) * 1000}, note="Stark")
    elif typ == "stock":
        base.update(name=key.upper()[:10], **{"from": r.randint(500, 2000), "to": r.randint(20000, 60000)})
    elif typ == "location":
        base.update(place=key, note="Standort geteilt")
    elif typ == "route":
        base.update(**{"from": "Start", "to": key}, status="Angekommen")
    elif typ == "search":
        base.update(query=plain[:28], count=r.randint(100, 2000) * 1000)
    elif typ == "message":
        base.update(**{"from": "Unbekannt"}, messages=[["in", plain[:22] + ("…" if len(plain) > 22 else "")],
                                                         ["out", key]])
    elif typ == "delivery":
        base.update(item="1x " + key, sub="Express")
    elif typ == "toggles":
        base.update(title="Fokus: " + key, items=[["Mitteilungen", False], ["Anrufe", False], [key, True], ["Drama", False]])
    return base


# --------------------------------------------------------------------- composition
class Segment:
    def __init__(self, start, end, render):
        self.start, self.end, self.render = start, end, render
        self._first = None

    def first(self):
        if self._first is None:
            self._first = self.render(self.start + 0.001)
        return self._first


class Video:
    def __init__(self, cfg):
        self.cfg = cfg
        self.W, self.H = int(cfg.get("width", 1280)), int(cfg.get("height", 720))
        self.fps = int(cfg.get("fps", 30))
        self.handle = cfg.get("handle", "")
        self.bgs = {}
        scenes = cfg["scenes"]
        for i, s in enumerate(scenes):
            if "end" not in s or s["end"] is None:
                s["end"] = scenes[i + 1]["start"] if i + 1 < len(scenes) else s["start"] + 3.0
        self.segments = []
        first = scenes[0]["start"]
        if cfg.get("intro", True) and first >= 0.8:
            self.segments.append(Segment(0.0, first, self.intro_renderer()))
        for i, s in enumerate(scenes):
            self.segments.append(Segment(s["start"], s["end"], self.scene_renderer(s, i)))
        last = scenes[-1]["end"]
        od = float(cfg.get("outro_duration", 2.5))
        if od > 0:
            self.segments.append(Segment(last, last + od, self.outro_renderer()))
        self.duration = self.segments[-1].end

    def pulse(self, t):
        bpm = self.cfg.get("bpm")
        if not bpm or not self.cfg.get("beat_pulse", True):
            return 0.0
        P = 60.0 / float(bpm)
        x = t - float(self.cfg.get("beat_offset", 0.0))
        if x < 0:
            return 0.0
        n = int(x // P)
        dt = x - n * P
        amp = 0.9 if n % 4 == 0 else 0.45
        return amp * math.exp(-dt * 7.0)

    def bg(self, name):
        if name not in self.bgs:
            self.bgs[name] = Background(theme(name), self.W, self.H, seed=len(self.bgs) + 3)
        return self.bgs[name]

    def watermark(self, fr, th):
        if not self.handle:
            return
        d = ImageDraw.Draw(fr)
        col = mix(th["bg"], th["text"], 0.6)
        d.text((self.W - self.W * 0.03, self.H - self.H * 0.04), self.handle, font=font(F_SEMI, self.H * 0.02),
               fill=col + (255,), anchor="rd")

    def scene_renderer(self, s, i):
        th = theme(s.get("theme") or THEME_CYCLE[i % len(THEME_CYCLE)])
        text = LyricText(s["text"], s.get("label", ""), th, self.W, self.H, s["start"], s["end"], s.get("word_times"),
                         s.get("reveal", self.cfg.get("reveal")))
        spec = s.get("card") or auto_card(s["text"], i)
        card = Card(spec, th, self.W, self.H, s["start"], s["end"], seed=i + 11) if spec.get("type") != "none" else None
        bg = self.bg(th["name"])

        def render(t):
            fr = bg.frame(t, self.pulse(t)).convert("RGBA")
            text.draw(fr, t)
            if card:
                card.draw(fr, t)
            self.watermark(fr, th)
            return fr.convert("RGB")
        return render

    def _title_card(self, th, t, t0, small, big, sub):
        fr = self.bg(th["name"]).frame(t, self.pulse(t)).convert("RGBA")
        d = ImageDraw.Draw(fr)
        cx, cy = self.W / 2, self.H / 2
        a1, a2, a3 = (ease_out((t - t0 - k) / 0.5) for k in (0.0, 0.15, 0.35))
        d.text((cx, cy - self.H * 0.1), small, font=font(F_MED, self.H * 0.024),
               fill=mix(th["bg"], th["text"], 0.55 * a1) + (255,), anchor="mm")
        d.text((cx, cy - (1 - a2) * 14), big, font=font(F_HEAD, self.H * 0.1),
               fill=mix(th["bg"], th["text"], a2) + (255,), anchor="mm")
        d.text((cx, cy + self.H * 0.1), sub, font=font(F_HEAD_IT, self.H * 0.04),
               fill=mix(th["bg"], th["accent"], a3) + (255,), anchor="mm")
        self.watermark(fr, th)
        return fr.convert("RGB")

    def intro_renderer(self):
        th = theme(self.cfg.get("intro_theme", "nacht-blau"))
        c = self.cfg
        return lambda t: self._title_card(th, t, 0.0, c.get("intro_label", "Lyric Video"), c.get("title", ""),
                                          c.get("artist", ""))

    def outro_renderer(self):
        th = theme(self.cfg.get("outro_theme", "nacht-blau"))
        c = self.cfg
        t0 = self.cfg["scenes"][-1]["end"]
        return lambda t: self._title_card(th, t, t0, c.get("outro_label", self.handle or "Danke fürs Zuschauen"),
                                          c.get("title", ""), c.get("artist", ""))

    def frame(self, t):
        TR = 0.3
        for i, seg in enumerate(self.segments):
            if seg.start <= t < seg.end or i == len(self.segments) - 1:
                img = seg.render(t)
                if i + 1 < len(self.segments) and t > seg.end - TR:
                    k = ease_io((t - (seg.end - TR)) / TR)
                    img = Image.blend(img, self.segments[i + 1].first(), k)
                return img
        return self.segments[0].render(t)


# --------------------------------------------------------------------- demo beat
def demo_beat(path, duration, bpm=92, sr=44100):
    n = int(duration * sr)
    out = np.zeros(n, np.float32)
    beat = 60 / bpm
    rng = np.random.default_rng(7)

    def add(sig, t):
        i = int(t * sr)
        if i >= n:
            return
        j = min(n, i + len(sig))
        out[i:j] += sig[: j - i]

    tt = np.arange(int(0.5 * sr)) / sr
    kick = np.sin(2 * np.pi * (45 * tt + 75 / 18 * (1 - np.exp(-18 * tt)))) * np.exp(-6 * tt)
    snare = (rng.normal(0, 1, len(tt)) * np.exp(-18 * tt) * 0.5 + np.sin(2 * np.pi * 190 * tt) * np.exp(-25 * tt) * 0.4)
    hn = rng.normal(0, 1, int(0.06 * sr))
    hat = np.diff(hn, prepend=0) * np.exp(-60 * np.arange(len(hn)) / sr) * 0.12
    notes = [55.0, 55.0, 43.65, 49.0]  # A, A, F, G (808)
    chords = [[220, 261.6, 329.6], [220, 261.6, 329.6], [174.6, 220, 261.6], [196, 246.9, 293.7]]
    t, bar = 0.0, 0
    while t < duration:
        for b in range(4):
            bt = t + b * beat
            if b in (0, 2):
                add(kick * 0.9, bt)
            if b == 3 and bar % 2 == 1:
                add(kick * 0.6, bt + beat * 0.5)
            if b in (1, 3):
                add(snare * 0.55, bt)
            for h in range(4 if b == 3 and bar % 2 else 2):
                add(hat, bt + h * beat / (4 if b == 3 and bar % 2 else 2))
        bl = np.arange(int(4 * beat * sr)) / sr
        f = notes[bar % 4]
        add(np.tanh(2.2 * np.sin(2 * np.pi * f * bl)) * np.exp(-0.9 * bl) * 0.35, t)
        pad = sum(np.sin(2 * np.pi * fr * bl) + 0.3 * np.sin(4 * np.pi * fr * bl) for fr in chords[bar % 4])
        add(pad * 0.035 * np.minimum(1, bl * 4) * np.exp(-0.4 * bl), t)
        t += 4 * beat
        bar += 1
    fade = np.minimum(1, (duration - np.arange(n) / sr) / 1.5)
    out = np.tanh(out * 1.1) * 0.8 * fade
    pcm = (np.clip(out, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


# --------------------------------------------------------------------------- cli
def cmd_render(a):
    base = os.path.dirname(os.path.abspath(a.config))
    with open(a.config, encoding="utf-8") as fh:
        cfg = json.load(fh)
    v = Video(cfg)
    if a.preview is not None:
        out = a.output or "preview.png"
        v.frame(a.preview).save(out)
        print("Vorschau:", out)
        return
    out = a.output or os.path.splitext(a.config)[0] + ".mp4"
    audio = cfg.get("audio")
    if audio and not os.path.isabs(audio):
        audio = os.path.join(base, audio)
    tmpwav = None
    if not audio and (a.demo_beat or cfg.get("demo_beat")):
        tmpwav = out + ".beat.wav"
        demo_beat(tmpwav, v.duration, bpm=float(cfg.get("bpm", 92)))
        audio = tmpwav
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{v.W}x{v.H}",
           "-r", str(v.fps), "-i", "-"]
    if audio:
        cmd += ["-ss", str(cfg.get("audio_offset", 0)), "-i", audio, "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-t", f"{v.duration:.3f}", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = int(v.duration * v.fps)
    for k in range(total):
        p.stdin.write(v.frame(k / v.fps).tobytes())
        if k % (v.fps * 2) == 0:
            print(f"\r{k * 100 // total:3d}%  ({k}/{total} Frames)", end="", file=sys.stderr, flush=True)
    p.stdin.close()
    p.wait()
    if tmpwav:
        os.remove(tmpwav)
    print(f"\rFertig: {out}  ({v.duration:.1f}s)          ", file=sys.stderr)


def cmd_from_lrc(a):
    rx = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)")
    scenes = []
    with open(a.lrc, encoding="utf-8") as fh:
        for line in fh:
            m = rx.match(line.strip())
            if m and m.group(3).strip():
                scenes.append(dict(start=round(int(m.group(1)) * 60 + float(m.group(2)), 2), text=m.group(3).strip()))
    for i, s in enumerate(scenes):
        s["theme"] = THEME_CYCLE[i % len(THEME_CYCLE)]
        s["label"] = ""
        s["card"] = auto_card(s["text"], i)
    cfg = dict(title=a.title, artist=a.artist, handle=a.handle, audio=a.audio, width=1280, height=720, fps=30,
               scenes=scenes)
    out = a.output or os.path.splitext(a.lrc)[0] + ".json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
    print(f"{len(scenes)} Zeilen -> {out}  (Schlüsselwörter mit *Sternchen* markieren, Karten anpassen)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="Video aus JSON rendern")
    r.add_argument("config")
    r.add_argument("-o", "--output")
    r.add_argument("--preview", type=float, help="nur ein Einzelbild bei Sekunde X als PNG")
    r.add_argument("--demo-beat", action="store_true", help="ohne Audio: einfachen Demo-Beat erzeugen")
    r.set_defaults(fn=cmd_render)
    l = sub.add_parser("from-lrc", help="LRC-Datei (zeitgestempelte Lyrics) in JSON-Vorlage umwandeln")
    l.add_argument("lrc")
    l.add_argument("-o", "--output")
    l.add_argument("--title", default="")
    l.add_argument("--artist", default="")
    l.add_argument("--handle", default="")
    l.add_argument("--audio")
    l.set_defaults(fn=cmd_from_lrc)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
