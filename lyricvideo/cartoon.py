#!/usr/bin/env python3
"""cartoon – "Timo ist heute ein …": 2D-Cartoon-Serie für TikTok/Reels (1080x1920).

  python3 cartoon.py episode.json -o folge.mp4
  python3 cartoon.py episode.json --preview 6.5 -o f.png

Ablauf jeder Folge: Glücksrad wählt den Typ -> 5 Alltagsszenen mit Sprecher,
Untertiteln, Uhrzeit, Karten und Stempeln -> Glücksrad verrät die nächste Folge.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lyricvid import font, mix, clamp, ease_out, ease_io, ease_back, with_alpha  # noqa: E402
from clipvid import paste  # noqa: E402

W, H, FPS, SR = 1080, 1920, 30, 44100
F_CAP = "Fredoka-Bold.ttf"
F_UI = "Inter-Bold.otf"
F_UI2 = "Inter-SemiBold.otf"
HERE = os.path.dirname(os.path.abspath(__file__))
VOICE_MODEL = os.environ.get("CARTOON_VOICE", os.path.join(HERE, "voices", "de_DE-thorsten-medium.onnx"))
CACHE = os.path.join(HERE, ".tts_cache")

SKIN = (255, 214, 180)
YELLOW = (255, 214, 40)
INK = (34, 30, 38)


def syll(w):
    return max(1, len(re.findall(r"[aeiouyäöü]+", w.lower())))


# =================================================================== audio
EMO = {"lustig": 0, "wuetend": 1, "eklig": 2, "betrunken": 3, "neutral": 4, "muede": 5, "baff": 6, "fluester": 7}
TAG = re.compile(r"^\s*\[(\w+)\]\s*")


def clean(text):
    """Satz ohne Emotions-Tag ([baff], [wuetend], …) für Untertitel."""
    return TAG.sub("", text)


class Voice:
    """Sprecher. Standard: Thorsten-Emotional, schneller, +2 Halbtöne, Kompressor.
    Pro Satz Emotion per Tag wählbar: "[baff] Was?!", "[wuetend] …", "[fluester] …"."""

    def __init__(self, cfg=None):
        cfg = cfg or {}
        emo_model = os.path.join(HERE, "voices", "de_DE-thorsten_emotional-medium.onnx")
        default = emo_model if os.path.exists(emo_model) else VOICE_MODEL
        if os.environ.get("CARTOON_VOICE"):
            self.model = os.environ["CARTOON_VOICE"]
        elif cfg.get("model"):
            self.model = os.path.join(HERE, cfg["model"])
        else:
            self.model = default
        self.speed = cfg.get("speed", 0.8)
        self.pitch = cfg.get("pitch", 2.0)
        self.emotion = cfg.get("emotion", "lustig")
        self.punch = cfg.get("punch", True)
        self.v = None

    def fish(self, text):
        """Fertig gesprochene Zeile (z. B. Fish Audio) in voices_fish/<md5(satz)>.mp3 – hat Vorrang vor Piper."""
        path = os.path.join(HERE, "voices_fish", hashlib.md5(text.encode()).hexdigest() + ".mp3")
        if not os.path.exists(path):
            return None
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
        env = np.convolve(np.abs(a), np.ones(441) / 441, "same")
        idx = np.nonzero(env > 0.015)[0]
        if len(idx):
            a = a[max(0, idx[0] - 600): idx[-1] + 2000]
        env = np.convolve(np.abs(a), np.ones(300) / 300, "same") + 1e-4
        a = a * np.minimum(1, (0.14 / env) ** 0.35)          # sanfter Kompressor
        return (a / (np.max(np.abs(a)) + 1e-6) * 0.92).astype(np.float32)

    def say(self, text):
        f = self.fish(text)
        if f is not None:
            return f
        m = TAG.match(text)
        emo = m.group(1).lower() if m else self.emotion
        text = clean(text)
        os.makedirs(CACHE, exist_ok=True)
        key = hashlib.md5(f"{text}|{self.speed}|{self.model}|{emo}".encode()).hexdigest()
        path = os.path.join(CACHE, key + ".wav")
        if not os.path.exists(path):
            if self.v is None:
                from piper import PiperVoice
                self.v = PiperVoice.load(self.model)
            from piper.config import SynthesisConfig
            spk = EMO.get(emo, 0) if self.v.config.num_speakers > 1 else None
            with wave.open(path, "wb") as w:
                self.v.synthesize_wav(text, w, syn_config=SynthesisConfig(
                    speaker_id=spk, length_scale=self.speed, noise_scale=0.75, noise_w_scale=0.9))
        with wave.open(path) as w:
            sr = w.getframerate()
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        step = sr / SR * 2 ** (self.pitch / 12)      # Resample + Tonhöhe (heller, schneller)
        a = np.interp(np.arange(0, len(a) - 1, step), np.arange(len(a)), a).astype(np.float32)
        env = np.convolve(np.abs(a), np.ones(441) / 441, "same")
        idx = np.nonzero(env > 0.02)[0]
        if len(idx):
            a = a[max(0, idx[0] - 600): idx[-1] + 1500]
        if self.punch:                                 # Präsenz + Kompressor = "Radio-Stimme"
            hp = a - np.convolve(a, np.ones(40) / 40, "same")
            a = a * 0.7 + hp * 0.9
            env = np.convolve(np.abs(a), np.ones(300) / 300, "same") + 1e-4
            a = a * np.minimum(1, (0.12 / env) ** 0.5)
        return (a / (np.max(np.abs(a)) + 1e-6) * 0.92).astype(np.float32)


def pluck(freq, dur, amp=0.3):
    n = int(dur * SR)
    p = max(2, int(SR / freq))
    buf = np.random.default_rng(int(freq)).uniform(-1, 1, p)
    out = np.zeros(n, np.float32)
    for i in range(n):
        out[i] = buf[i % p]
        buf[i % p] = 0.5 * (buf[i % p] + buf[(i + 1) % p]) * 0.996
    return out * amp


def music(dur, bpm=104):
    n = int(dur * SR) + SR
    out = np.zeros(n, np.float32)
    beat = 60 / bpm
    chords = [[261.6, 329.6, 392.0], [196.0, 246.9, 293.7], [220.0, 261.6, 329.6], [174.6, 220.0, 261.6]]
    bass = [130.8, 98.0, 110.0, 87.3]
    cache = {}

    def add(sig, t):
        i = int(t * SR)
        if i < n:
            j = min(n, i + len(sig))
            out[i:j] += sig[: j - i]
    t, bar = 0.0, 0
    tt = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 * tt + 40 / 20 * (1 - np.exp(-20 * tt)))) * np.exp(-14 * tt) * 0.35
    rng = np.random.default_rng(2)
    clap = rng.normal(0, 1, int(0.12 * SR)) * np.exp(-30 * np.arange(int(0.12 * SR)) / SR) * 0.08
    hat = np.diff(rng.normal(0, 1, int(0.04 * SR) + 1)) * np.exp(-90 * np.arange(int(0.04 * SR)) / SR) * 0.05
    while t < dur:
        ch = chords[bar % 4]
        for s in range(8):
            f = ch[[0, 1, 2, 1, 0, 2, 1, 2][s]] * (2 if s in (2, 5) else 1)
            if f not in cache:
                cache[f] = pluck(f, 0.5, 0.16)
            add(cache[f], t + s * beat / 2)
        bf = bass[bar % 4]
        if bf not in cache:
            cache[bf] = pluck(bf, 1.2, 0.3)
        add(cache[bf], t)
        add(cache[bf], t + 2 * beat)
        for b in range(4):
            add(kick, t + b * beat)
            if b in (1, 3):
                add(clap, t + b * beat)
            add(hat, t + b * beat + beat / 2)
        t += 4 * beat
        bar += 1
    return out[: int(dur * SR)]


def sfx(kind):
    rng = np.random.default_rng(len(kind))
    if kind == "tick":
        n = int(0.025 * SR)
        x = rng.normal(0, 1, n)
        return (np.diff(x, prepend=0) * np.exp(-np.arange(n) / SR * 250) * 0.25).astype(np.float32)
    if kind == "pop":
        t = np.arange(int(0.09 * SR)) / SR
        f = 1100 - 6000 * t
        return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 40) * 0.35).astype(np.float32)
    if kind == "stamp":
        t = np.arange(int(0.22 * SR)) / SR
        return ((np.sin(2 * np.pi * 70 * t) * 0.7 + rng.normal(0, 1, len(t)) * 0.25) * np.exp(-t * 22) * 0.6).astype(np.float32)
    if kind == "whoosh":
        n = int(0.3 * SR)
        x = np.convolve(rng.normal(0, 1, n), np.ones(12) / 12, "same")
        env = np.sin(np.linspace(0, np.pi, n)) ** 2
        return (x * env * 0.35).astype(np.float32)
    if kind == "ding":
        t = np.arange(int(0.8 * SR)) / SR
        return ((np.sin(2 * np.pi * 1318 * t) + 0.5 * np.sin(2 * np.pi * 1976 * t)) * np.exp(-t * 5) * 0.18).astype(np.float32)
    if kind == "boom":                      # Bass-Drop für Punchlines
        t = np.arange(int(0.9 * SR)) / SR
        f = 38 + 70 * np.exp(-t * 9)
        x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 4.5)
        x[: int(0.01 * SR)] += rng.normal(0, 1, int(0.01 * SR)) * 0.6
        return (np.tanh(x * 2.2) * 0.55).astype(np.float32)
    if kind == "bonk":                      # Gesichts-Wechsel
        t = np.arange(int(0.18 * SR)) / SR
        f = 520 * np.exp(-t * 9) + 140
        x = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.4 * np.sin(4 * np.pi * np.cumsum(f) / SR)
        return (x * np.exp(-t * 22) * 0.3).astype(np.float32)
    if kind == "bubble":                    # Emoji-Pop
        t = np.arange(int(0.12 * SR)) / SR
        f = 380 + 9000 * t
        return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / 0.12) * 0.22).astype(np.float32)
    if kind == "riser":                     # Spannung vor dem Rad-Stopp
        n = int(0.9 * SR)
        x = np.diff(rng.normal(0, 1, n + 1))
        t = np.arange(n) / SR
        tone = np.sin(2 * np.pi * np.cumsum(300 + 900 * (t / 0.9) ** 2) / SR)
        return ((x * 0.25 + tone * 0.35) * (t / 0.9) ** 2.5 * 0.35).astype(np.float32)
    return np.zeros(10, np.float32)


AUTO_EMOJI = {"shocked": "😱", "angry": "😤", "annoyed": "🙄", "happy": "😎", "smug": "😏", "closed": "😌",
              "neutral": "😐", "facepalm": "🤦"}
_emoji_cache = {}


def emoji_img(e, size=150):
    if (e, size) not in _emoji_cache:
        f = ImageFont.truetype("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf", 109)
        im = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((80, 80), e, font=f, embedded_color=True, anchor="mm")
        bb = im.getbbox() or (0, 0, 160, 160)
        im = im.crop(bb)
        k = size / max(im.size)
        _emoji_cache[(e, size)] = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
    return _emoji_cache[(e, size)]


# =================================================================== drawing
class Rig:
    """Zeichnet in Figur-Koordinaten (Ursprung Füße, y nach oben negativ) auf 2x-Leinwand."""

    def __init__(self, s, SS=2):
        self.s, self.SS = s, SS
        self.cw, self.ch = int(560 * s * SS), int(1010 * s * SS)
        self.im = Image.new("RGBA", (self.cw, self.ch), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)
        self.ox, self.oy = self.cw / 2, self.ch - 14 * s * SS

    def P(self, x, y):
        return (self.ox + x * self.s * self.SS, self.oy + y * self.s * self.SS)

    def B(self, x0, y0, x1, y1):
        a, b = self.P(x0, y0), self.P(x1, y1)
        return (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))

    def w(self, v):
        return max(1, int(v * self.s * self.SS))

    def circ(self, x, y, r, fill, outline=None, width=0):
        self.d.ellipse(self.B(x - r, y - r, x + r, y + r), fill=fill, outline=outline, width=self.w(width) if width else 0)

    def ell(self, x, y, rx, ry, fill):
        self.d.ellipse(self.B(x - rx, y - ry, x + rx, y + ry), fill=fill)

    def rr(self, x0, y0, x1, y1, r, fill, outline=None, width=0):
        self.d.rounded_rectangle(self.B(x0, y0, x1, y1), radius=self.w(r), fill=fill, outline=outline,
                                 width=self.w(width) if width else 0)

    def line(self, pts, fill, width):
        self.d.line([self.P(*p) for p in pts], fill=fill, width=self.w(width), joint="curve")

    def poly(self, pts, fill):
        self.d.polygon([self.P(*p) for p in pts], fill=fill)

    def arc(self, x, y, r, a0, a1, fill, width):
        self.d.arc(self.B(x - r, y - r, x + r, y + r), a0, a1, fill=fill, width=self.w(width))


POSES = {
    "down": ((-150, -235), (150, -235)),
    "hold": ((-150, -235), (105, -360)),
    "raise": ((-150, -235), (175, -575)),
    "point": ((-150, -235), (250, -430)),
    "shrug": ((-215, -420), (215, -420)),
    "cross": ((70, -335), (-70, -315)),
    "eat": ((-150, -235), (70, -575)),
    "phone": ((-60, -400), (95, -430)),
    "facepalm": ((-150, -235), (30, -690)),
    "wave": ((-150, -235), (215, -620)),
}


def draw_item(r, item, x, y, t):
    if item == "cable":
        r.line([(x, y), (x + 30, y + 60), (x - 20, y + 110), (x + 10, y + 150)], (245, 245, 245, 255), 9)
        r.rr(x - 18, y - 46, x + 18, y + 4, 6, (240, 240, 240, 255))
        r.rr(x - 8, y - 64, x + 8, y - 44, 2, (190, 190, 196, 255))
    elif item == "fries":
        for i in range(6):
            fx = x - 38 + i * 15
            r.rr(fx, y - 105 - (i % 3) * 12, fx + 11, y - 20, 3, (255, 205, 60, 255))
        r.poly([(x - 52, y - 50), (x + 52, y - 50), (x + 40, y + 40), (x - 40, y + 40)], (226, 40, 40, 255))
        r.circ(x, y - 8, 14, (255, 205, 60, 255))
    elif item in ("phone", "map"):
        r.rr(x - 38, y - 72, x + 38, y + 62, 12, (30, 30, 36, 255))
        scr = (120, 200, 255, 255) if item == "map" else (90, 150, 255, 255)
        r.rr(x - 30, y - 62, x + 30, y + 52, 8, scr)
        if item == "map":
            r.line([(x - 22, y + 40), (x - 5, y), (x + 18, y - 40)], (255, 80, 80, 255), 6)
    elif item == "light":
        r.rr(x - 38, y - 72, x + 38, y + 62, 12, (30, 30, 36, 255))
        r.poly([(x - 20, y - 72), (x + 20, y - 72), (x + 120, y - 420), (x - 120, y - 420)], (255, 250, 200, 90))
    elif item == "bill":
        r.rr(x - 45, y - 80, x + 45, y + 40, 6, (255, 255, 255, 255), (200, 200, 200, 255), 2)
        for k in range(4):
            r.line([(x - 30, y - 58 + k * 22), (x + 30, y - 58 + k * 22)], (170, 170, 176, 255), 5)
        r.line([(x - 30, y + 24), (x + 30, y + 24)], (226, 40, 40, 255), 7)
    elif item == "cup":
        r.rr(x - 38, y - 60, x + 38, y + 40, 12, (255, 255, 255, 255), (200, 200, 205, 255), 3)
        r.arc(x + 42, y - 10, 24, -90, 90, (200, 200, 205, 255), 8)
        for k in range(2):
            off = math.sin(t * 3 + k) * 6
            r.line([(x - 12 + k * 24, y - 75), (x - 6 + k * 24 + off, y - 110), (x - 12 + k * 24, y - 140)], (230, 230, 235, 180), 5)
    elif item == "tea":
        draw_item(r, "cup", x, y, t)
        r.line([(x + 10, y - 55), (x + 30, y - 120)], (180, 150, 120, 255), 3)
        r.rr(x + 22, y - 150, x + 46, y - 118, 3, (170, 120, 70, 255))
    elif item == "tupper":
        r.rr(x - 60, y - 50, x + 60, y + 30, 10, (210, 240, 255, 230), (120, 170, 210, 255), 4)
        r.rr(x - 66, y - 62, x + 66, y - 44, 6, (80, 150, 220, 255))
        for k in range(3):
            r.circ(x - 30 + k * 30, y - 5, 14, [(240, 120, 60, 255), (120, 200, 90, 255), (240, 200, 80, 255)][k])
    elif item == "tag":
        r.poly([(x - 50, y - 40), (x + 30, y - 40), (x + 60, y), (x + 30, y + 40), (x - 50, y + 40)], (255, 220, 40, 255))
        r.circ(x + 28, y, 8, (60, 50, 30, 255))
        r.d.text(r.P(x - 10, y), "-30%", font=font(F_CAP, 26 * r.s * r.SS), fill=(200, 30, 30, 255), anchor="mm")
    elif item == "ball":
        r.circ(x, y - 20, 50, (255, 255, 255, 255), (40, 40, 40, 255), 3)
        r.poly([(x - 16, y - 36), (x + 16, y - 36), (x + 24, y - 8), (x, y + 8), (x - 24, y - 8)], (40, 40, 40, 255))


def draw_person(spec, face, pose, item, t, s=1.0, look=0.0):
    r = Rig(s)
    top = tuple(spec.get("top", (255, 196, 60)))
    skin = tuple(spec.get("skin", SKIN))
    hair = tuple(spec.get("hair_color", (120, 72, 40)))
    style = spec.get("hair", "timo")
    phase = spec.get("phase", 0.0)
    bob = math.sin(t * 2.6 + phase) * 5
    breathe = math.sin(t * 2.6 + phase) * 3
    r.ell(0, -6, 135, 18, (0, 0, 0, 45))
    jeans = tuple(spec.get("pants", (74, 96, 150)))
    r.rr(-78, -205, -8, -24, 24, jeans + (255,))
    r.rr(8, -205, 78, -24, 24, jeans + (255,))
    r.rr(-95, -38, -4, 0, 18, (44, 44, 52, 255))
    r.rr(4, -38, 95, 0, 18, (44, 44, 52, 255))
    r.line([(-90, -4), (-8, -4)], (240, 240, 240, 255), 6)
    r.line([(8, -4), (90, -4)], (240, 240, 240, 255), 6)
    ty = -180 + bob
    hl, hr = POSES.get(pose, POSES["down"])
    hl = (hl[0], hl[1] + bob)
    hr = (hr[0], hr[1] + bob)
    sleeve = mix(top, (0, 0, 0), 0.08)

    def arm(sx, h):
        r.line([(sx, -430 + bob), ((sx + h[0]) / 2 + (8 if sx > 0 else -8), (-430 + h[1]) / 2 + bob * 0), h], sleeve + (255,), 64)
    behind = pose == "cross"
    front = pose in ("eat", "raise", "wave", "facepalm")
    if not behind:
        arm(-112, hl)
        if not front:
            arm(112, hr)
    r.rr(-128, -485 + bob - breathe, 128, ty, 62, top + (255,))
    r.rr(-72, -300 + bob, 72, -222 + bob, 26, mix(top, (0, 0, 0), 0.12) + (255,))
    if spec.get("hoodie", True):
        r.line([(-26, -470 + bob), (-30, -395 + bob)], (250, 250, 250, 255), 6)
        r.line([(26, -470 + bob), (30, -395 + bob)], (250, 250, 250, 255), 6)
    if spec.get("tie"):
        r.poly([(0, -470 + bob), (-16, -430 + bob), (0, -330 + bob), (16, -430 + bob)], (180, 30, 40, 255))
    if spec.get("chain"):
        r.arc(0, -455 + bob, 60, 20, 160, (255, 205, 60, 255), 8)
    if behind:
        arm(-112, hl)
        arm(112, hr)
    for h in (hl, hr):
        if front and h is hr:
            continue
        r.circ(h[0], h[1], 31, skin + (255,))
    if item and not front:
        draw_item(r, item, hr[0], hr[1] - 20, t)
    hx, hy = 0, -700 + bob
    r.circ(hx - 172, hy + 8, 32, skin + (255,))
    r.circ(hx + 172, hy + 8, 32, skin + (255,))
    if style == "long":
        r.rr(hx - 190, hy - 120, hx + 190, hy + 170, 80, hair + (255,))
    r.circ(hx, hy, 178, skin + (255,))
    # hair
    if style in ("timo", "short", "long"):
        r.d.chord(r.B(hx - 184, hy - 190, hx + 184, hy + 170), 180, 360, fill=hair + (255,))
        if style == "timo":
            r.poly([(hx - 170, hy - 30), (hx - 60, hy - 110), (hx + 40, hy - 70), (hx + 170, hy - 40), (hx + 160, hy - 150), (hx - 150, hy - 150)], hair + (255,))
            r.poly([(hx - 20, hy - 90), (hx + 40, hy - 40), (hx + 60, hy - 95)], hair + (255,))
        else:
            r.poly([(hx - 172, hy - 20), (hx + 172, hy - 20), (hx + 150, hy - 140), (hx - 150, hy - 140)], hair + (255,))
    elif style == "curly":
        for k in range(13):
            a = math.pi + k / 12 * math.pi
            r.circ(hx + math.cos(a) * 160, hy - 10 + math.sin(a) * 165, 52, hair + (255,))
        r.circ(hx, hy - 120, 90, hair + (255,))
    elif style == "bun":
        r.d.chord(r.B(hx - 180, hy - 182, hx + 180, hy + 150), 180, 360, fill=hair + (255,))
        r.circ(hx, hy - 205, 58, hair + (255,))
    elif style == "bald":
        r.arc(hx, hy, 176, 200, 340, mix(skin, (0, 0, 0), 0.15) + (255,), 6)
    elif style == "beanie":
        bc = tuple(spec.get("beanie", (40, 40, 46)))
        r.d.chord(r.B(hx - 190, hy - 215, hx + 190, hy + 120), 180, 360, fill=bc + (255,))
        r.rr(hx - 192, hy - 75, hx + 192, hy - 20, 22, mix(bc, (0, 0, 0), 0.25) + (255,))
        for k in range(-4, 5):
            r.line([(hx + k * 38, hy - 70), (hx + k * 38, hy - 26)], mix(bc, (255, 255, 255), 0.12) + (255,), 5)
        if spec.get("beanie_dot"):
            r.circ(hx + 110, hy - 48, 14, tuple(spec["beanie_dot"]) + (255,))
    elif style == "cap":
        r.d.chord(r.B(hx - 184, hy - 190, hx + 184, hy + 160), 180, 360, fill=hair + (255,))
        r.rr(hx - 60, hy - 140, hx + 210, hy - 100, 20, hair + (255,))
    if spec.get("headset"):
        r.arc(hx, hy - 10, 196, 190, 350, (40, 40, 46, 255), 22)
        for sx in (-1, 1):
            r.rr(hx + sx * 196 - 34, hy - 40, hx + sx * 196 + 34, hy + 60, 22, (40, 40, 46, 255))
            r.rr(hx + sx * 196 - 22, hy - 28, hx + sx * 196 + 22, hy + 48, 16, (90, 220, 120, 255))
        r.line([(hx - 196, hy + 40), (hx - 150, hy + 120), (hx - 60, hy + 120)], (40, 40, 46, 255), 10)
    # face
    ex, ey = 64, hy + 10
    blink = (t + phase) % 3.3 < 0.12
    lk = look * 8
    for sx in (-1, 1):
        x = hx + sx * ex
        f = "closed" if blink and face not in ("happy", "shocked") else face
        if f in ("happy",):
            r.arc(x, ey + 12, 26, 200, 340, INK + (255,), 9)
        elif f == "closed":
            r.line([(x - 24, ey), (x + 24, ey)], INK + (255,), 8)
        elif f == "shocked":
            r.circ(x, ey, 40, (255, 255, 255, 255), INK + (255,), 4)
            r.circ(x + lk, ey, 11, INK + (255,))
        else:
            r.ell(x, ey, 30, 36, (255, 255, 255, 255))
            r.circ(x + lk, ey + 4, 16, INK + (255,))
            r.circ(x + lk + 5, ey - 2, 5, (255, 255, 255, 255))
            if f in ("smug", "annoyed", "angry"):
                r.rr(x - 36, ey - 44, x + 36, ey - 2 if f != "angry" else ey - 10, 4, skin + (255,))
                r.line([(x - 32, ey - 2 if f != "angry" else ey - 10), (x + 32, ey - 2 if f != "angry" else ey - 10)], INK + (255,), 6)
        # brows
        by = ey - 62
        if f == "smug":
            r.line([(x - 28, by - (14 if sx > 0 else 0)), (x + 28, by - (6 if sx > 0 else 4))], hair + (255,), 9)
        elif f in ("angry", "annoyed"):
            r.line([(x - 28 * sx, by - 10), (x + 28 * sx, by + (10 if f == "angry" else 4))], hair + (255,), 10)
        elif f == "shocked":
            r.arc(x, by - 4, 30, 200, 340, hair + (255,), 8)
        else:
            r.line([(x - 26, by), (x + 26, by - 4)], hair + (255,), 9)
    if spec.get("glasses"):
        for sx in (-1, 1):
            r.circ(hx + sx * ex, ey, 46, None, INK + (255,), 6)
        r.line([(hx - 18, ey - 4), (hx + 18, ey - 4)], INK + (255,), 6)
    if spec.get("shades"):
        for sx in (-1, 1):
            r.rr(hx + sx * ex - 52, ey - 30, hx + sx * ex + 52, ey + 30, 18, (18, 18, 22, 255))
        r.line([(hx - 14, ey - 10), (hx + 14, ey - 10)], (18, 18, 22, 255), 8)
    r.ell(hx - 112, hy + 70, 30, 18, (255, 150, 150, 120))
    r.ell(hx + 112, hy + 70, 30, 18, (255, 150, 150, 120))
    if spec.get("freckles"):
        for fx, fy in ((-100, 45), (-82, 60), (-112, 64), (100, 45), (82, 60), (112, 64)):
            r.circ(hx + fx, hy + fy, 4, (200, 130, 90, 255))
    if spec.get("beard"):
        bcol = tuple(spec.get("beard_color", (40, 30, 26)))
        r.d.chord(r.B(hx - 172, hy - 150, hx + 172, hy + 182), 15, 165, fill=bcol + (255,))
        r.poly([(hx - 172, hy + 20), (hx - 150, hy + 20), (hx - 120, hy + 110), (hx - 166, hy + 60)], bcol + (255,))
        r.poly([(hx + 172, hy + 20), (hx + 150, hy + 20), (hx + 120, hy + 110), (hx + 166, hy + 60)], bcol + (255,))
        r.ell(hx, hy + 72, 62, 18, bcol + (255,))
    my = hy + 100
    mouth = {"smug": "smirk", "happy": "smile", "shocked": "open", "annoyed": "flat", "angry": "frown", "neutral": "flat"}.get(face, "flat")
    if pose == "eat":
        mouth = "chew"
    mc = (235, 150, 140) if spec.get("beard") else INK
    if mouth == "smirk":
        r.arc(hx + 18, my - 26, 40, 30, 120, mc + (255,), 9)
    elif mouth == "smile":
        r.d.chord(r.B(hx - 46, my - 34, hx + 46, my + 36), 0, 180, fill=(120, 30, 40, 255))
        r.d.chord(r.B(hx - 30, my - 34, hx + 30, my + 6), 0, 180, fill=(255, 255, 255, 255))
    elif mouth == "open":
        r.ell(hx, my + 6, 26, 34, (120, 30, 40, 255))
        r.ell(hx, my + 24, 16, 10, (240, 110, 120, 255))
    elif mouth == "frown":
        r.arc(hx, my + 30, 34, 210, 330, mc + (255,), 9)
    elif mouth == "chew":
        k = abs(math.sin(t * 12))
        r.ell(hx, my, 20, 6 + 12 * k, (120, 30, 40, 255))
    else:
        r.line([(hx - 26, my), (hx + 26, my)], mc + (255,), 9)
    if front:
        arm(112, hr)
        if item:
            draw_item(r, item, hr[0] + (40 if pose == "eat" else 0), hr[1] - 20, t)
        r.circ(hr[0], hr[1], 40 if pose == "facepalm" else 31, skin + (255,))
    return r.im.resize((r.cw // r.SS, r.ch // r.SS), Image.LANCZOS)


# ------------------------------------------------------------ backgrounds
def _sky(d, c0, c1, y1):
    for y in range(0, y1, 4):
        d.rectangle((0, y, W, y + 4), fill=mix(c0, c1, y / y1))


def bg_street(night=False):
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    _sky(d, (110, 190, 245) if not night else (14, 20, 48), (190, 228, 250) if not night else (40, 44, 90), 1200)
    if night:
        r = random.Random(1)
        for _ in range(70):
            x, y = r.uniform(0, W), r.uniform(0, 700)
            d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 255, 255))
        d.ellipse((780, 160, 920, 300), fill=(250, 245, 210))
        d.ellipse((740, 140, 880, 280), fill=(14, 20, 48))
    else:
        d.ellipse((800, 170, 940, 310), fill=(255, 220, 90))
        for cx, cy in ((180, 260), (560, 180)):
            for dx, rr in ((-60, 50), (0, 70), (60, 50)):
                d.ellipse((cx + dx - rr, cy - rr * 0.7, cx + dx + rr, cy + rr * 0.7), fill=(255, 255, 255))
    cols = [(244, 170, 150), (250, 210, 120), (150, 190, 230), (200, 170, 230), (160, 215, 170), (245, 150, 120)]
    x, r = -20, random.Random(3)
    while x < W:
        bw = r.randint(150, 230)
        top = r.randint(560, 820)
        c = cols[r.randint(0, 5)]
        if night:
            c = mix(c, (20, 22, 50), 0.7)
        d.rectangle((x, top, x + bw, 1380), fill=c)
        d.rectangle((x, top, x + bw, top + 16), fill=mix(c, (0, 0, 0), 0.15))
        for wy in range(top + 50, 1320, 95):
            for wx in range(x + 22, x + bw - 40, 58):
                lit = night and r.random() < 0.5
                wc = (255, 220, 120) if lit else ((255, 255, 255) if not night else (40, 44, 70))
                d.rectangle((wx, wy, wx + 36, wy + 52), fill=wc)
                if not night:
                    d.rectangle((wx, wy + 26, wx + 36, wy + 28), fill=mix(c, (0, 0, 0), 0.1))
        x += bw
    d.rectangle((0, 1380, W, H), fill=(200, 200, 206) if not night else (60, 60, 76))
    for y in range(1380, H, 70):
        for xx in range((y // 70 % 2) * 60, W, 120):
            d.rectangle((xx, y, xx + 116, y + 66), outline=(180, 180, 188) if not night else (50, 50, 64), width=3)
    if night:
        d.rectangle((140, 700, 152, 1400), fill=(40, 40, 50))
        g = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(g).ellipse((40, 620, 260, 800), fill=(255, 220, 140, 120))
        im = Image.alpha_composite(im.convert("RGBA"), g.filter(ImageFilter.GaussianBlur(30))).convert("RGB")
        ImageDraw.Draw(im).rectangle((120, 690, 175, 720), fill=(255, 230, 160))
    return im


def bg_room(night=False, wall=(250, 236, 222), floor=(232, 214, 196)):
    im = Image.new("RGB", (W, H), wall)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 1380, W, H), fill=floor)
    for y in range(1380, H, 46):
        d.line((0, y, W, y), fill=mix(floor, (0, 0, 0), 0.08), width=3)
    # window
    sky = (150, 205, 245) if not night else (20, 26, 60)
    d.rectangle((560, 470, 900, 840), fill=sky)
    if night:
        d.ellipse((780, 520, 850, 590), fill=(250, 245, 210))
    else:
        d.ellipse((610, 530, 720, 600), fill=(255, 255, 255))
    d.rectangle((560, 470, 900, 840), outline=(255, 255, 255), width=14)
    d.line((730, 470, 730, 840), fill=(255, 255, 255), width=10)
    for x0 in (520, 880):
        d.polygon([(x0, 440), (x0 + 60, 440), (x0 + 50, 880), (x0 + 10, 880)], fill=(236, 90, 100))
    d.rectangle((500, 430, 960, 446), fill=(200, 150, 120))
    # poster + shelf
    d.rectangle((110, 520, 300, 760), fill=(255, 255, 255))
    d.rectangle((126, 536, 284, 744), fill=(255, 120, 140))
    d.polygon([(205, 690), (150, 620), (175, 590), (205, 615), (235, 590), (260, 620)], fill=(255, 255, 255))
    d.rectangle((90, 950, 420, 966), fill=(190, 140, 110))
    for k, c in enumerate([(240, 120, 90), (120, 190, 120), (250, 200, 80), (130, 160, 230)]):
        d.rounded_rectangle((110 + k * 75, 870, 165 + k * 75, 950), radius=10, fill=c)
    # garland
    for k in range(14):
        x = 40 + k * 75
        y = 330 + math.sin(k / 13 * math.pi) * 40
        d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=[(255, 210, 90), (255, 140, 150), (150, 210, 255)][k % 3])
    d.line([(40 + k * 75, 330 + math.sin(k / 13 * math.pi) * 40) for k in range(14)], fill=(120, 100, 90), width=3)
    # rug
    d.ellipse((150, 1560, 930, 1740), fill=(250, 170, 200))
    if night:
        ov = Image.new("RGB", (W, H), (20, 24, 60))
        im = Image.blend(im, ov, 0.58)
    return im


def bg_kitchen():
    im = Image.new("RGB", (W, H), (240, 246, 248))
    d = ImageDraw.Draw(im)
    for y in range(400, 1100, 60):
        for x in range(0, W, 60):
            d.rectangle((x, y, x + 58, y + 58), outline=(215, 228, 232), width=2)
    d.rectangle((0, 1100, W, 1380), fill=(170, 210, 200))
    d.rectangle((0, 1080, W, 1110), fill=(250, 250, 250))
    for x in range(30, W, 200):
        d.rectangle((x, 1140, x + 180, 1360), outline=(140, 180, 170), width=4)
        d.rectangle((x + 80, 1160, x + 100, 1172), fill=(110, 140, 130))
    d.rounded_rectangle((60, 520, 300, 1080), radius=20, fill=(225, 232, 236), outline=(190, 200, 205), width=4)
    d.line((60, 700, 300, 700), fill=(190, 200, 205), width=4)
    d.rectangle((270, 580, 282, 660), fill=(160, 170, 175))
    d.rectangle((640, 480, 960, 760), fill=(160, 210, 245))
    d.rectangle((640, 480, 960, 760), outline=(255, 255, 255), width=12)
    for k, c in enumerate([(255, 170, 80), (240, 100, 100), (120, 200, 130)]):
        d.ellipse((420 + k * 70, 1020, 480 + k * 70, 1080), fill=c)
    d.rectangle((0, 1380, W, H), fill=(235, 225, 210))
    for y in range(1380, H, 80):
        for x in range((y // 80 % 2) * 80, W, 160):
            d.rectangle((x, y, x + 80, y + 80), fill=(222, 210, 192))
    return im


def bg_office():
    im = Image.new("RGB", (W, H), (226, 234, 244))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 1380, W, H), fill=(150, 160, 180))
    d.rounded_rectangle((120, 470, 640, 860), radius=12, fill=(255, 255, 255), outline=(180, 190, 200), width=6)
    pts = [(170, 800), (270, 720), (360, 760), (460, 620), (580, 560)]
    d.line(pts, fill=(60, 170, 110), width=10)
    for x, y in pts:
        d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=(60, 170, 110))
    d.rectangle((700, 520, 960, 800), fill=(180, 220, 250), outline=(255, 255, 255), width=10)
    d.rectangle((60, 1150, 1020, 1190), fill=(170, 130, 100))
    d.rectangle((100, 1190, 130, 1380), fill=(140, 100, 80))
    d.rectangle((950, 1190, 980, 1380), fill=(140, 100, 80))
    d.rounded_rectangle((820, 1030, 1000, 1150), radius=10, fill=(60, 60, 70))
    d.polygon([(880, 1060), (900, 960), (930, 1060)], fill=(70, 170, 90))
    d.rounded_rectangle((850, 1050, 960, 1150), radius=10, fill=(200, 120, 80))
    return im


def bg_restaurant():
    im = Image.new("RGB", (W, H), (120, 52, 48))
    d = ImageDraw.Draw(im)
    for x in range(0, W, 90):
        d.rectangle((x, 400, x + 45, 1380), fill=(130, 58, 52))
    for x in (200, 540, 880):
        d.line((x, 0, x, 420), fill=(40, 30, 30), width=4)
        d.chord((x - 80, 400, x + 80, 520), 180, 360, fill=(250, 200, 90))
    g = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for x in (200, 540, 880):
        ImageDraw.Draw(g).ellipse((x - 170, 380, x + 170, 700), fill=(255, 210, 120, 90))
    im = Image.alpha_composite(im.convert("RGBA"), g.filter(ImageFilter.GaussianBlur(40))).convert("RGB")
    d = ImageDraw.Draw(im)
    for x0 in (90, 760):
        d.rectangle((x0, 640, x0 + 230, 900), fill=(230, 190, 110))
        d.rectangle((x0 + 16, 656, x0 + 214, 884), fill=(70, 110, 90))
    d.rectangle((0, 1380, W, H), fill=(90, 50, 40))
    d.rectangle((0, 1250, W, 1290), fill=(245, 245, 240))
    d.rectangle((0, 1290, W, 1390), fill=(225, 225, 220))
    for x in (230, 850):
        d.ellipse((x - 90, 1220, x + 90, 1280), fill=(255, 255, 255), outline=(210, 210, 210), width=4)
    return im


def bg_market():
    im = Image.new("RGB", (W, H), (246, 246, 240))
    d = ImageDraw.Draw(im)
    r = random.Random(7)
    cols = [(240, 90, 80), (250, 200, 60), (90, 170, 230), (110, 200, 120), (240, 140, 60), (200, 120, 220)]
    for sy in range(470, 1300, 200):
        d.rectangle((0, sy + 150, W, sy + 170), fill=(180, 180, 186))
        x = 20
        while x < W - 40:
            w = r.randint(50, 90)
            h = r.randint(80, 140)
            d.rounded_rectangle((x, sy + 150 - h, x + w, sy + 150), radius=8, fill=cols[r.randint(0, 5)])
            x += w + 10
        for px in range(60, W, 240):
            d.rectangle((px, sy + 172, px + 90, sy + 205), fill=(255, 230, 60))
    d.rectangle((0, 300, W, 400), fill=(230, 60, 60))
    d.text((W / 2, 350), "SUPERMARKT", font=font(F_CAP, 60), fill=(255, 255, 255), anchor="mm")
    d.rectangle((0, 1380, W, H), fill=(220, 222, 226))
    for y in range(1380, H, 90):
        d.line((0, y, W, y), fill=(200, 202, 208), width=3)
    return im


def bg_park():
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    _sky(d, (120, 196, 245), (200, 232, 250), 1250)
    d.ellipse((790, 190, 930, 330), fill=(255, 220, 90))
    for cx, cy in ((200, 300), (600, 220)):
        for dx, rr in ((-60, 50), (0, 70), (60, 50)):
            d.ellipse((cx + dx - rr, cy - rr * 0.7, cx + dx + rr, cy + rr * 0.7), fill=(255, 255, 255))
    d.rectangle((0, 1100, W, H), fill=(120, 200, 110))
    d.ellipse((-300, 1000, 700, 1300), fill=(130, 210, 120))
    d.ellipse((400, 1020, 1400, 1300), fill=(110, 190, 100))
    for tx in (130, 930):
        d.rectangle((tx - 22, 820, tx + 22, 1160), fill=(140, 95, 60))
        for dx, dy, rr in ((0, -60, 150), (-90, 20, 110), (90, 20, 110)):
            d.ellipse((tx + dx - rr, 820 + dy - rr, tx + dx + rr, 820 + dy + rr), fill=(80, 170, 90))
    d.rectangle((380, 1000, 720, 1022), fill=(255, 255, 255))
    d.rectangle((380, 1000, 392, 1150), fill=(255, 255, 255))
    d.rectangle((708, 1000, 720, 1150), fill=(255, 255, 255))
    for x in range(392, 708, 26):
        d.line((x, 1022, x, 1150), fill=(230, 230, 230), width=2)
    return im


BGS = {"street": lambda: bg_street(False), "street_night": lambda: bg_street(True), "room": lambda: bg_room(False),
       "room_night": lambda: bg_room(True), "kitchen": bg_kitchen, "office": bg_office, "restaurant": bg_restaurant,
       "market": bg_market, "park": bg_park}
_bg_cache = {}


def get_bg(name):
    if name not in _bg_cache:
        _bg_cache[name] = BGS[name]().convert("RGBA")
    return _bg_cache[name]


# ------------------------------------------------------------- ui pieces
def draw_icon(d, kind, cx, cy, s):
    def B(x0, y0, x1, y1):
        return (cx + x0 * s, cy + y0 * s, cx + x1 * s, cy + y1 * s)
    if kind == "battery":
        d.rounded_rectangle(B(-60, -30, 50, 30), radius=int(8 * s), outline=(40, 40, 46), width=int(7 * s))
        d.rectangle(B(52, -12, 62, 12), fill=(40, 40, 46))
        d.rectangle(B(-50, -20, -38, 20), fill=(230, 50, 50))
    elif kind == "fries":
        for i in range(5):
            d.rounded_rectangle(B(-36 + i * 15, -60 + (i % 2) * 10, -26 + i * 15, 0), radius=int(3 * s), fill=(250, 200, 60))
        d.polygon([(cx - 46 * s, cy - 20 * s), (cx + 46 * s, cy - 20 * s), (cx + 34 * s, cy + 50 * s), (cx - 34 * s, cy + 50 * s)], fill=(226, 40, 40))
    elif kind == "wallet":
        d.rounded_rectangle(B(-60, -40, 60, 45), radius=int(12 * s), fill=(150, 100, 60))
        d.rounded_rectangle(B(20, -10, 66, 20), radius=int(8 * s), fill=(120, 80, 45))
        d.ellipse(B(32, -2, 44, 10), fill=(255, 210, 90))
    elif kind == "wc":
        d.rounded_rectangle(B(-60, -45, 60, 45), radius=int(12 * s), fill=(40, 120, 220))
        d.text((cx, cy), "WC", font=font(F_CAP, 50 * s), fill=(255, 255, 255), anchor="mm")
    elif kind == "tv":
        d.rounded_rectangle(B(-64, -42, 64, 38), radius=int(10 * s), fill=(30, 30, 36))
        d.polygon([(cx - 14 * s, cy - 20 * s), (cx + 22 * s, cy - 2 * s), (cx - 14 * s, cy + 16 * s)], fill=(230, 50, 60))
        d.rectangle(B(-24, 42, 24, 50), fill=(30, 30, 36))
    elif kind == "thermo":
        d.rounded_rectangle(B(-12, -60, 12, 30), radius=int(12 * s), outline=(40, 40, 46), width=int(6 * s))
        d.ellipse(B(-24, 18, 24, 66), fill=(230, 50, 50))
        d.rectangle(B(-5, -30, 5, 30), fill=(230, 50, 50))
    elif kind == "chart":
        for i, h in enumerate((30, 55, 40, 80)):
            d.rectangle(B(-55 + i * 30, 50 - h, -35 + i * 30, 50), fill=(60, 170, 110))
        d.line([(cx - 60 * s, cy + 52 * s), (cx + 60 * s, cy + 52 * s)], fill=(40, 40, 46), width=int(5 * s))
    elif kind == "clock":
        d.ellipse(B(-55, -55, 55, 55), outline=(40, 40, 46), width=int(8 * s))
        d.line([(cx, cy), (cx, cy - 34 * s)], fill=(40, 40, 46), width=int(7 * s))
        d.line([(cx, cy), (cx + 26 * s, cy + 10 * s)], fill=(230, 50, 50), width=int(7 * s))
    elif kind == "ball":
        d.ellipse(B(-50, -50, 50, 50), fill=(255, 255, 255), outline=(40, 40, 46), width=int(5 * s))
        d.polygon([(cx - 16 * s, cy - 16 * s), (cx + 16 * s, cy - 16 * s), (cx + 24 * s, cy + 10 * s), (cx, cy + 26 * s), (cx - 24 * s, cy + 10 * s)], fill=(40, 40, 46))
    elif kind == "search":
        d.ellipse(B(-50, -50, 20, 20), outline=(40, 40, 46), width=int(10 * s))
        d.line([(cx + 12 * s, cy + 12 * s), (cx + 50 * s, cy + 50 * s)], fill=(40, 40, 46), width=int(14 * s))
    elif kind == "tea":
        d.rounded_rectangle(B(-44, -30, 34, 50), radius=int(12 * s), fill=(255, 255, 255), outline=(40, 40, 46), width=int(5 * s))
        d.arc(B(20, -14, 64, 30), -90, 90, fill=(40, 40, 46), width=int(6 * s))
        d.line([(cx - 4 * s, cy - 30 * s), (cx + 10 * s, cy - 64 * s)], fill=(150, 120, 90), width=int(3 * s))
        d.rectangle(B(2, -82, 26, -58), fill=(170, 120, 70))
    elif kind == "steps":
        for dx, dy in ((-26, 20), (20, -20)):
            d.ellipse(B(dx - 16, dy - 30, dx + 16, dy + 20), fill=(40, 40, 46))
            d.ellipse(B(dx - 12, dy + 24, dx + 12, dy + 44), fill=(40, 40, 46))
    elif kind == "tag":
        d.polygon([(cx - 60 * s, cy - 36 * s), (cx + 30 * s, cy - 36 * s), (cx + 62 * s, cy), (cx + 30 * s, cy + 36 * s), (cx - 60 * s, cy + 36 * s)], fill=(255, 210, 40))
        d.ellipse(B(22, -8, 38, 8), fill=(255, 255, 255))
    elif kind == "box":
        d.rounded_rectangle(B(-60, -30, 60, 46), radius=int(10 * s), fill=(210, 240, 255), outline=(90, 150, 210), width=int(5 * s))
        d.rounded_rectangle(B(-66, -44, 66, -26), radius=int(6 * s), fill=(80, 150, 220))
    elif kind == "bulb":
        d.ellipse(B(-40, -60, 40, 20), fill=(255, 225, 80), outline=(40, 40, 46), width=int(5 * s))
        d.rectangle(B(-20, 18, 20, 46), fill=(150, 150, 160))
    elif kind == "camera":
        d.rounded_rectangle(B(-64, -36, 64, 46), radius=int(14 * s), fill=(40, 40, 46))
        d.rounded_rectangle(B(-30, -52, 10, -30), radius=int(6 * s), fill=(40, 40, 46))
        d.ellipse(B(-30, -24, 30, 36), fill=(255, 255, 255))
        d.ellipse(B(-18, -12, 18, 24), fill=(90, 150, 255))
        d.ellipse(B(40, -26, 52, -14), fill=(255, 90, 90))
    elif kind == "heart":
        d.ellipse(B(-56, -46, 4, 10), fill=(240, 60, 90))
        d.ellipse(B(-4, -46, 56, 10), fill=(240, 60, 90))
        d.polygon([(cx - 54 * s, cy - 10 * s), (cx + 54 * s, cy - 10 * s), (cx, cy + 54 * s)], fill=(240, 60, 90))
    elif kind == "car":
        d.rounded_rectangle(B(-64, -6, 64, 30), radius=int(12 * s), fill=(226, 40, 52))
        d.polygon([(cx - 36 * s, cy - 6 * s), (cx - 20 * s, cy - 36 * s), (cx + 24 * s, cy - 36 * s), (cx + 42 * s, cy - 6 * s)], fill=(226, 40, 52))
        d.polygon([(cx - 26 * s, cy - 8 * s), (cx - 14 * s, cy - 28 * s), (cx + 18 * s, cy - 28 * s), (cx + 30 * s, cy - 8 * s)], fill=(180, 220, 250))
        for wx in (-36, 36):
            d.ellipse(B(wx - 16, 16, wx + 16, 48), fill=(30, 30, 36))
    elif kind == "chat":
        d.rounded_rectangle(B(-64, -44, 64, 30), radius=int(20 * s), fill=(60, 200, 100))
        d.polygon([(cx - 30 * s, cy + 26 * s), (cx - 44 * s, cy + 54 * s), (cx - 6 * s, cy + 28 * s)], fill=(60, 200, 100))
        for k in range(3):
            d.ellipse(B(-34 + k * 28, -14, -18 + k * 28, 2), fill=(255, 255, 255))
    elif kind == "money":
        d.rounded_rectangle(B(-64, -36, 64, 36), radius=int(8 * s), fill=(110, 190, 120), outline=(60, 130, 70), width=int(5 * s))
        d.ellipse(B(-18, -18, 18, 18), outline=(60, 130, 70), width=int(5 * s))


def make_card(icon, big, small):
    S = 2
    w, h = 330, 340
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((8 * S, 14 * S, w * S - 2, h * S - 2), radius=40 * S, fill=(0, 0, 0, 50))
    d.rounded_rectangle((0, 0, (w - 8) * S, (h - 12) * S), radius=40 * S, fill=(255, 255, 255, 255))
    draw_icon(d, icon, (w - 8) * S / 2, 105 * S, 1.0 * S)
    f = 84
    while font(F_CAP, f * S).getlength(big) > (w - 50) * S and f > 30:
        f -= 4
    d.text(((w - 8) * S / 2, 225 * S), big, font=font(F_CAP, f * S), fill=(30, 30, 36, 255), anchor="mm")
    d.text(((w - 8) * S / 2, 286 * S), small, font=font(F_UI, 26 * S), fill=(130, 130, 140, 255), anchor="mm")
    return im.resize((w, h), Image.LANCZOS)


def make_stamp(text, color=(226, 40, 52)):
    f = font(F_CAP, 74)
    tw = int(f.getlength(text))
    w, h = tw + 80, 130
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((4, 4, w - 4, h - 4), radius=16, fill=(255, 255, 255, 235), outline=color + (255,), width=10)
    d.text((w / 2, h / 2 + 2), text, font=f, fill=color + (255,), anchor="mm")
    return im.rotate(7, resample=Image.BICUBIC, expand=True)


def make_chip(time_s, night):
    S = 2
    w, h = 230, 76
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), radius=38 * S, fill=(25, 25, 30, 235))
    if night:
        d.ellipse((24 * S, 18 * S, 64 * S, 58 * S), fill=(250, 240, 200, 255))
        d.ellipse((36 * S, 12 * S, 74 * S, 50 * S), fill=(25, 25, 30, 255))
    else:
        d.ellipse((28 * S, 22 * S, 58 * S, 52 * S), fill=(255, 210, 60, 255))
        for k in range(8):
            a = k / 8 * 2 * math.pi
            d.line([(43 * S + math.cos(a) * 20 * S, 37 * S + math.sin(a) * 20 * S),
                    (43 * S + math.cos(a) * 27 * S, 37 * S + math.sin(a) * 27 * S)], fill=(255, 210, 60, 255), width=4 * S)
    d.text((140 * S, 38 * S), time_s, font=font(F_UI, 40 * S), fill=(255, 255, 255, 255), anchor="mm")
    return im.resize((w, h), Image.LANCZOS)


class Caption:
    def __init__(self):
        self.cache = {}

    def draw(self, fr, words, cur, scale=1.0):
        key = (tuple(words), cur)
        if key not in self.cache:
            f = font(F_CAP, 76)
            sp = f.getlength(" ")
            lines, ln, lw = [], [], 0
            for i, w in enumerate(words):
                wl = f.getlength(w)
                if ln and lw + sp + wl > 900:
                    lines.append(ln)
                    ln, lw = [], 0
                lw += (sp if ln else 0) + wl
                ln.append((i, w))
            if ln:
                lines.append(ln)
            im = Image.new("RGBA", (W, 100 * len(lines) + 40), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            for li, ln in enumerate(lines):
                tw = sum(f.getlength(w) for _, w in ln) + sp * (len(ln) - 1)
                x = (W - tw) / 2
                for i, w in ln:
                    col = YELLOW if i == cur else (255, 255, 255)
                    d.text((x, 20 + li * 100), w, font=f, fill=col + (255,), anchor="la", stroke_width=8, stroke_fill=(0, 0, 0, 255))
                    x += f.getlength(w) + sp
            self.cache[key] = im
        im = self.cache[key]
        if abs(scale - 1) > 0.01:
            im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BILINEAR)
        paste(fr, im, W / 2 - im.width / 2, 1300 - im.height / 2)


# ------------------------------------------------------------------ wheel
WHEEL_COLS = [(255, 94, 98), (255, 176, 59), (255, 222, 89), (120, 214, 120), (90, 190, 240), (130, 130, 250),
              (205, 120, 240), (250, 130, 190)]


class Wheel:
    def __init__(self, labels, R=360):
        self.labels = labels
        self.R = R
        n = len(labels)
        self.seg = 360 / n
        S = 2
        size = int(2 * R * S + 40)
        im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        c = size / 2
        d.ellipse((c - R * S - 18, c - R * S - 18, c + R * S + 18, c + R * S + 18), fill=(40, 34, 50, 255))
        for i in range(n):
            a0 = -90 + i * self.seg
            d.pieslice((c - R * S, c - R * S, c + R * S, c + R * S), a0, a0 + self.seg, fill=WHEEL_COLS[i % 8] + (255,),
                       outline=(255, 255, 255, 255), width=6)
            lab = labels[i].upper()
            fs = 46
            while font(F_CAP, fs * S).getlength(lab) > R * S * 0.62 and fs > 20:
                fs -= 2
            ti = Image.new("RGBA", (int(R * S * 0.9), int(fs * S * 1.5)), (0, 0, 0, 0))
            ImageDraw.Draw(ti).text((ti.width - 30 * S, ti.height / 2), lab, font=font(F_CAP, fs * S), fill=(255, 255, 255, 255),
                                    anchor="rm", stroke_width=3 * S, stroke_fill=(0, 0, 0, 120))
            mid = a0 + self.seg / 2
            tr = ti.rotate(-mid, resample=Image.BICUBIC, expand=True)
            cx = c + math.cos(math.radians(mid)) * R * S * 0.45
            cy = c + math.sin(math.radians(mid)) * R * S * 0.45
            im.alpha_composite(tr, (int(cx - tr.width / 2), int(cy - tr.height / 2)))
        d.ellipse((c - 60 * S, c - 60 * S, c + 60 * S, c + 60 * S), fill=(255, 255, 255, 255), outline=(40, 34, 50, 255), width=10)
        self.img = im.resize((size // S, size // S), Image.LANCZOS)

    def rotation(self, t, T, target, turns=4):
        n = len(self.labels)
        final = turns * 360 - (target * self.seg + self.seg / 2) + random.Random(target).uniform(-self.seg * 0.3, self.seg * 0.3)
        x = clamp(t / T)
        return final * (1 - (1 - x) ** 4)

    def draw(self, fr, cx, cy, rot, glow_idx=None, tick=0.0):
        im = self.img.rotate(-rot, resample=Image.BICUBIC)
        paste(fr, im, cx - im.width / 2, cy - im.height / 2)
        d = ImageDraw.Draw(fr)
        R = self.R
        for k in range(16):
            a = k / 16 * 2 * math.pi
            on = (k + int(rot / 20)) % 2 == 0
            x, y = cx + math.cos(a) * (R + 9), cy + math.sin(a) * (R + 9)
            d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(255, 240, 150, 255) if on else (120, 100, 80, 255))
        py = cy - R - 30 + tick * 10
        d.polygon([(cx - 36, py - 30), (cx + 36, py - 30), (cx, py + 46)], fill=(226, 40, 52, 255), outline=(255, 255, 255, 255), width=5)


# ================================================================== episode
class Episode:
    def __init__(self, cfg):
        self.cfg = cfg
        self.voice = Voice(cfg.get("voice"))
        self.punches = []    # (time, stärke): Zoom-Punch + Wackeln
        self.flashes = []    # weiße Blitze
        rng = random.Random(7)
        self.confetti = [((1 if k % 2 else -1) * rng.uniform(250, 950), -rng.uniform(1500, 2500), random.Random(k).choice(WHEEL_COLS),
                          rng.uniform(-12, 12), rng.uniform(14, 26)) for k in range(120)]   # Konfetti-Kanonen links/rechts
        self.name = cfg.get("name", "Timo")
        self.hero = cfg.get("hero", {"top": (255, 196, 60), "hair": "timo", "freckles": True})
        self.events = []     # (time, kind)
        self.voice_track = []
        self.segments = []
        self.caption = Caption()
        labels = cfg["wheel"]
        self.wheel = Wheel(labels)
        t = 0.0
        # intro
        T = 2.4
        a = self.voice.say(f"{self.name} ist heute ein")
        b = self.voice.say(cfg["type"] + ".")
        self.voice_track += [(0.15, a), (T + 0.05, b)]
        words = [(f"{self.name} ist heute ein …".upper().split(), 0.15, 0.15 + len(a) / SR)]
        intro_len = max(T + 0.3 + len(b) / SR, 3.2)
        self.segments.append(dict(kind="wheel", start=0, end=intro_len, T=T, target=labels.index(cfg["type"]),
                                  title=f"{self.name} ist heute ein …", word=cfg["type"] + ".", caps=words))
        self._wheel_ticks(0, T, labels.index(cfg["type"]))
        self.events += [(T, "ding"), (T, "boom"), (T - 0.9, "riser")]
        self.punches.append((T, 0.12))
        self.flashes.append(T)
        t = intro_len
        for i, sc in enumerate(cfg["scenes"]):
            st = t
            self.events.append((st, "whoosh"))
            caps, wt = [], {}
            tt = st + 0.25
            for sent in sc["say"]:
                au = self.voice.say(sent)
                dur = len(au) / SR
                self.voice_track.append((tt, au))
                ws = clean(sent).split()
                wts = [syll(w) for w in ws]
                cum = np.cumsum([0] + wts) / sum(wts)
                for j, w in enumerate(ws):  # noqa
                    wt.setdefault(re.sub(r"\W", "", w.lower()), tt + 0.05 + cum[j] * dur * 0.95)
                k = 0
                while k < len(ws):
                    n = 3 if len(ws) - k > 4 else len(ws) - k if len(ws) - k <= 3 else 2
                    chunk = ws[k:k + n]
                    c0 = tt + 0.02 + cum[k] * dur * 0.95
                    c1 = tt + 0.02 + cum[k + n] * dur * 0.95
                    caps.append(([w.upper() for w in chunk], c0, c1, [tt + 0.02 + cum[k + j] * dur * 0.95 for j in range(n)]))
                    k += n
                tt += dur + 0.28
            end = tt + 0.15
            stamp_t = None
            if sc.get("stamp"):
                key = re.sub(r"\W", "", sc["stamp"].get("at", "").lower())
                stamp_t = wt.get(key, st + 1.2)
                self.events += [(stamp_t, "stamp"), (stamp_t, "boom")]
                self.punches.append((stamp_t, 0.14))
                self.flashes.append(stamp_t)
            self.events.append((st + 0.35, "pop"))
            # Emoji-Reaktionen: automatisch beim Gesichtswechsel + frei per "emoji": [{"e": "💀", "at": "wort"}]
            emojis = []
            h = sc.get("hero", {})
            people = [(h, h.get("x", 540))] if h.get("show", True) else []
            people += [(o, o.get("x", 370)) for o in sc.get("others", [])]
            for pp, x in people:
                th = pp.get("then")
                if th and re.sub(r"\W", "", th["at"].lower()) in wt:
                    tt_ = wt[re.sub(r"\W", "", th["at"].lower())]
                    e = AUTO_EMOJI.get(th.get("pose")) or AUTO_EMOJI.get(th.get("face"))
                    if e:
                        emojis.append((tt_, e, x))
                    self.events.append((tt_, "bonk"))
                    self.punches.append((tt_, 0.06))
            for em in sc.get("emoji", []):
                tt_ = wt.get(re.sub(r"\W", "", em.get("at", "").lower()), st + 0.8)
                emojis.append((tt_, em["e"], em.get("x", h.get("x", 540))))
            for tt_, _, _ in emojis:
                self.events.append((tt_, "bubble"))
            self.segments.append(dict(kind="scene", start=st, end=end, sc=sc, caps=caps, stamp_t=stamp_t, idx=i, wt=wt,
                                      emojis=emojis))
            t = end
        # outro
        T2 = 2.2
        st = t
        a = self.voice.say(f"Nächstes Mal ist {self.name} ein")
        b = self.voice.say(cfg["next"] + ".")
        self.voice_track += [(st + 0.1, a), (st + T2 + 0.1, b)]
        self.events.append((st, "whoosh"))
        self._wheel_ticks(st, T2, labels.index(cfg["next"]))
        self.events += [(st + T2, "ding"), (st + T2, "boom"), (st + T2 - 0.9, "riser")]
        self.punches.append((st + T2, 0.12))
        self.flashes.append(st + T2)
        oend = st + max(T2 + 0.4 + len(b) / SR + 0.6, 3.4)
        self.segments.append(dict(kind="wheel", start=st, end=oend, T=T2, target=labels.index(cfg["next"]),
                                  title=f"Nächstes Mal ist {self.name} ein …", word=cfg["next"] + "?",
                                  caps=[], outro=True))
        self.duration = oend

    def _wheel_ticks(self, st, T, target):
        last = None
        for k in range(int(T * 120)):
            tt = k / 120
            rot = self.wheel.rotation(tt, T, target)
            seg = int(rot // self.wheel.seg)
            if last is not None and seg != last:
                self.events.append((st + tt, "tick"))
            last = seg

    # ---------------------------------------------------------- rendering
    def frame(self, t):
        seg = self.segments[-1]
        for s in self.segments:
            if s["start"] <= t < s["end"]:
                seg = s
                break
        fr = self.frame_wheel(seg, t) if seg["kind"] == "wheel" else self.frame_scene(seg, t)
        return self.post(fr, t, seg)

    def post(self, fr, t, seg):
        """Kamera-Effekte: Beat-Pulse, Push-in, Zoom-Punch + Wackeln, Whip-Übergang, Blitz."""
        z, dx, dy = 1.0, 0.0, 0.0
        beat = 60 / 104
        z += 0.014 * math.exp(-(t % beat) * 11)
        for ti, st in self.punches:
            u = t - ti
            if 0 <= u < 0.7:
                e = math.exp(-u * 8)
                z += st * e
                dx += math.sin(u * 85 + ti) * st * 300 * e
                dy += math.cos(u * 71 + ti) * st * 220 * e
        blur = 0
        lt = t - seg["start"]
        if seg["kind"] == "scene":
            z += 0.045 * lt / max(1e-3, seg["end"] - seg["start"])
            if lt < 0.22:
                p = lt / 0.22
                z += 0.22 * (1 - p) ** 2
                dx += (1 - p) ** 3 * 420 * (1 if seg["idx"] % 2 else -1)
                blur = 16 * (1 - p) ** 2
        w, h = W / z, H / z
        x0 = clamp(W / 2 + dx - w / 2, 0, W - w)
        y0 = clamp(H / 2 + dy - h / 2, 0, H - h)
        if z > 1.001:
            fr = fr.resize((W, H), Image.BILINEAR, box=(x0, y0, x0 + w, y0 + h))
        if blur > 1:
            fr = fr.filter(ImageFilter.BoxBlur(blur))
        for ti in self.flashes:
            u = t - ti
            if 0 <= u < 0.12:
                fr = Image.blend(fr, Image.new("RGB", (W, H), (255, 255, 255)), 0.45 * (1 - u / 0.12))
        return fr

    def frame_wheel(self, seg, t):
        lt = t - seg["start"]
        top = (255, 92, 110) if not seg.get("outro") else (110, 90, 250)
        bot = (255, 170, 120) if not seg.get("outro") else (240, 120, 200)
        key = ("wheelbg", seg.get("outro", False))
        if key not in _bg_cache:
            im = Image.new("RGB", (W, H))
            d = ImageDraw.Draw(im)
            _sky(d, top, bot, H)
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            for k in range(16):
                a0 = k * 22.5
                od.pieslice((-W, -H * 0.2, 2 * W, H * 1.6), a0, a0 + 11.25, fill=(255, 255, 255, 22))
            _bg_cache[key] = Image.alpha_composite(im.convert("RGBA"), ov)
        fr = _bg_cache[key].copy()
        d = ImageDraw.Draw(fr)
        d.text((W / 2, 300), seg["title"], font=font(F_CAP, 74), fill=(255, 255, 255, 255), anchor="mm",
               stroke_width=7, stroke_fill=(0, 0, 0, 255))
        rot = self.wheel.rotation(lt, seg["T"], seg["target"])
        tick = 0
        if lt < seg["T"]:
            ph = (rot % self.wheel.seg) / self.wheel.seg
            tick = max(0, 1 - ph * 4)
        self.wheel.draw(fr, W / 2, 860, rot, tick=tick)
        hero = draw_person(self.hero, "smug" if not seg.get("outro") else "happy", "down" if not seg.get("outro") else "wave", None, t, s=0.62, look=0)
        paste(fr, hero, W / 2 - hero.width / 2, H - hero.height + 10)
        if seg["T"] <= lt < seg["T"] + 2.2:
            u = lt - seg["T"]
            for vx, vy, col, rs, sz in self.confetti:
                x = (0 if vx > 0 else W) + vx * u
                y = 1650 + vy * u + 1900 * u * u
                if -50 < y < H + 50:
                    a = rs * u + vx
                    pts = [(x + math.cos(a + k * math.pi / 2 + (0.5 if k % 2 else 0)) * sz,
                            y + math.sin(a + k * math.pi / 2 + (0.5 if k % 2 else 0)) * sz * 0.6) for k in range(4)]
                    d.polygon(pts, fill=col + (255,))
        if lt >= seg["T"]:
            p = ease_back((lt - seg["T"]) / 0.35)
            f = font(F_CAP, 128)
            im = Image.new("RGBA", (W, 220), (0, 0, 0, 0))
            ImageDraw.Draw(im).text((W / 2, 110), seg["word"].upper(), font=f, fill=YELLOW + (255,), anchor="mm",
                                    stroke_width=10, stroke_fill=(0, 0, 0, 255))
            sc = 0.4 + 0.6 * p
            im2 = im.resize((max(1, int(W * sc)), max(1, int(220 * sc))), Image.BILINEAR)
            paste(fr, im2, W / 2 - im2.width / 2, 1330 - im2.height / 2)
            if seg.get("outro") and lt > seg["T"] + 0.6:
                chip = Image.new("RGBA", (520, 96), (0, 0, 0, 0))
                cd = ImageDraw.Draw(chip)
                cd.rounded_rectangle((0, 0, 519, 95), radius=48, fill=(255, 255, 255, 255))
                cd.text((260, 48), f"FOLG {self.name.upper()}!", font=font(F_CAP, 52), fill=(226, 40, 52, 255), anchor="mm")
                e = ease_back((lt - seg["T"] - 0.6) / 0.35)
                paste(fr, with_alpha(chip, clamp(e)), W / 2 - 260, 1450 + (1 - e) * 30)
        return fr.convert("RGB")

    def frame_scene(self, seg, t):
        sc = seg["sc"]
        lt = t - seg["start"]
        fr = get_bg(sc["bg"]).copy()
        night = "night" in sc["bg"]
        key = ("chip", sc["time"], night)
        if key not in _bg_cache:
            _bg_cache[key] = make_chip(sc["time"], night)
        chip = _bg_cache[key]
        paste(fr, chip, W / 2 - chip.width / 2, 150)
        left = seg["idx"] % 2 == 0
        if sc.get("card"):
            key = ("card", json.dumps(sc["card"]))
            if key not in _bg_cache:
                c = sc["card"]
                _bg_cache[key] = make_card(c["icon"], c["big"], c["small"])
            cim = _bg_cache[key]
            e = ease_back((lt - 0.3) / 0.4)
            if lt > 0.3:
                s = 0.5 + 0.5 * e
                ci = cim.resize((max(1, int(cim.width * s)), max(1, int(cim.height * s))), Image.BILINEAR)
                cx = 250 if left else W - 250
                paste(fr, with_alpha(ci, clamp(e * 1.5)), cx - ci.width / 2, 470 - ci.height / 2 + 170)
        # characters
        actors = []
        for o in sc.get("others", []):
            actors.append((o, o.get("face", "neutral"), o.get("pose", "down"), o.get("item"), o.get("x", 370), True))
        if sc.get("hero", {}).get("show", True):
            h = sc.get("hero", {})
            face, pose = h.get("face", "smug"), h.get("pose", "down")
            if h.get("then") and t >= seg["wt"].get(re.sub(r"\W", "", h["then"]["at"].lower()), 1e9):
                face = h["then"].get("face", face)
                pose = h["then"].get("pose", pose)
            spec = dict(self.hero)
            spec.update(h.get("spec", {}))
            actors.append((spec, face, pose, h.get("item"), h.get("x", 540), False))
        for spec, face, pose, item, x, mirror in actors:
            then = spec.get("then") if isinstance(spec, dict) else None
            if then and t >= seg["wt"].get(re.sub(r"\W", "", then["at"].lower()), 1e9):
                face = then.get("face", face)
                pose = then.get("pose", pose)
            look = 0.0
            if len(actors) > 1:
                look = 1.0 if x < 540 else -1.0
            im = draw_person(spec, face, pose, item, t, s=0.92, look=look * (-1 if mirror else 1))
            if mirror:
                im = ImageOps.mirror(im)
            paste(fr, im, x - im.width / 2, 1700 - im.height)
        if seg["stamp_t"] is not None and t >= seg["stamp_t"]:
            key = ("stamp", sc["stamp"]["text"])
            if key not in _bg_cache:
                _bg_cache[key] = make_stamp(sc["stamp"]["text"])
            st = _bg_cache[key]
            p = clamp((t - seg["stamp_t"]) / 0.14)
            s = 1.8 - 0.8 * ease_out(p)
            si = st.resize((max(1, int(st.width * s)), max(1, int(st.height * s))), Image.BILINEAR)
            cx = (W - 330) if left else 330
            cx = min(max(cx, si.width / 2 + 30), W - si.width / 2 - 30)
            paste(fr, with_alpha(si, clamp(p * 2)), cx - si.width / 2, 520 - si.height / 2)
        for words, c0, c1, wtimes in seg["caps"]:
            if c0 <= t < c1 + 0.15:
                cur = 0
                for j, wt_ in enumerate(wtimes):
                    if t >= wt_:
                        cur = j
                self.caption.draw(fr, words, cur, 0.7 + 0.3 * ease_back(clamp((t - c0) / 0.16)))
                break
        for te, e, x in seg.get("emojis", []):
            u = t - te
            if 0 <= u < 1.4:
                im = emoji_img(e)
                p = ease_back(clamp(u / 0.25))
                s = max(0.05, p)
                im2 = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.BILINEAR)
                ex = min(max(x + (190 if x >= 540 else -190), 95), W - 95)   # neben dem Kopf, außen
                ey = 960 - u * 60 + math.sin(u * 9) * 8
                paste(fr, with_alpha(im2, clamp((1.4 - u) / 0.3)), ex - im2.width / 2, ey - im2.height / 2)
        return fr.convert("RGB")

    # ------------------------------------------------------------- audio
    def audio(self, path):
        n = int(self.duration * SR) + SR
        voice = np.zeros(n, np.float32)
        fx = np.zeros(n, np.float32)
        for t, a in self.voice_track:
            i = int(t * SR)
            j = min(n, i + len(a))
            voice[i:j] += a[: j - i]
        cache = {}
        for t, k in self.events:
            if k not in cache:
                cache[k] = sfx(k)
            s = cache[k]
            i = int(t * SR)
            j = min(n, i + len(s))
            fx[i:j] += s[: j - i]
        mus = np.zeros(n, np.float32)
        m = music(self.duration + 0.5)
        mus[: len(m)] = m[:n]
        env = np.convolve(np.abs(voice), np.ones(4410) / 4410, "same")
        duck = 1 - 0.55 * np.clip(env * 12, 0, 1)
        mix_ = voice * 1.0 + fx * 0.8 + mus * 0.38 * duck
        L = int(self.duration * SR)
        mix_ = mix_[:L]
        fade = np.minimum(1, (L - np.arange(L)) / (0.5 * SR))
        mix_ = np.tanh(mix_ * 1.1) * 0.85 * fade
        pcm = (np.clip(mix_, -1, 1) * 32767).astype(np.int16)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode")
    ap.add_argument("-o", "--output")
    ap.add_argument("--preview", type=float)
    a = ap.parse_args()
    cfg = json.load(open(a.episode, encoding="utf-8"))
    ep = Episode(cfg)
    if a.preview is not None:
        ep.frame(a.preview).save(a.output or "preview.png")
        print(f"Dauer: {ep.duration:.1f}s")
        return
    out = a.output or os.path.splitext(a.episode)[0] + ".mp4"
    wav = out + ".wav"
    ep.audio(wav)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", wav, "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-af", "alimiter=limit=0.89",
           "-movflags", "+faststart", "-t", f"{ep.duration:.3f}", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = int(ep.duration * FPS)
    for k in range(total):
        p.stdin.write(ep.frame(k / FPS).tobytes())
        if k % 90 == 0:
            print(f"\r{k * 100 // total:3d}%", end="", file=sys.stderr, flush=True)
    p.stdin.close()
    p.wait()
    os.remove(wav)
    print(f"\rFertig: {out} ({ep.duration:.1f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
