#!/usr/bin/env python3
"""rapcartoon – Rap-Song als Comic-Clip (Hochformat 1080x1920).

Oben die Textzeile in Comic-Schrift (Wortgruppen im Takt), in der Mitte eine
animierte Illustration zur Zeile, unten die Rapper als Cartoon-Figuren, die im
Beat wippen. Hintergrund: Comic-Strahlen mit Rasterpunkten.

  python3 rapcartoon.py songs/wempe_cartoon.json -o clip.mp4
  python3 rapcartoon.py songs/wempe_cartoon.json --preview 5 -o f.png
"""
import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lyricvid import font, mix, clamp, ease_out, with_alpha  # noqa: E402
from clipvid import paste, Pen, VISUALS, syll  # noqa: E402
from cartoon import draw_person  # noqa: E402

W, H, FPS = 1080, 1920, 30
F_COMIC = "Bangers-Regular.ttf"
BG_COLORS = {
    "gelb": ((255, 214, 60), (245, 170, 30)), "rot": ((230, 40, 40), (160, 16, 22)),
    "lila": ((150, 70, 220), (80, 30, 140)), "gruen": ((80, 200, 130), (30, 130, 80)),
    "grau": ((190, 192, 198), (120, 122, 130)), "blau": ((70, 150, 240), (30, 80, 170)),
    "nacht": ((40, 46, 90), (14, 16, 40)), "pink": ((250, 120, 180), (200, 50, 120)),
}
_cache = {}


def sunburst(name):
    if name in _cache:
        return _cache[name]
    c1, c2 = BG_COLORS[name]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W / 2, H * 0.45
    ang = np.arctan2(yy - cy, xx - cx)
    rays = (np.sin(ang * 14) > 0).astype(np.float32)
    rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (H * 0.75)
    base = np.array(c1, np.float32) * (1 - rad[..., None] * 0.55) + np.array(c2, np.float32) * rad[..., None] * 0.55
    img = base * (1 - rays[..., None] * 0.12)
    dots = ((xx % 14 - 7) ** 2 + (yy % 14 - 7) ** 2 < (2.2 + rad * 2.5) ** 2).astype(np.float32)
    img = img * (1 - dots[..., None] * 0.08)
    img *= (1 - 0.35 * np.clip(rad - 0.6, 0, 1))[..., None]
    a = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    b = Image.fromarray(np.clip(img * 1.12 + 8, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    _cache[name] = (a, b)
    return a, b


class Lyric:
    def __init__(self, line, reveal):
        raw = [c.strip() for c in line["text"].split("|") if c.strip()]
        acc = tuple(line.get("accent", (255, 214, 40)))
        self.imgs = [self.render(c, acc) for c in raw]
        D = line["end"] - line["start"]
        win = D * (line.get("reveal") or reveal)
        wts = [sum(syll(w) for w in c.split()) for c in raw]
        cum = np.cumsum([0] + wts[:-1]) / max(1, sum(wts))
        self.times = [line["start"] + float(f) * win for f in cum]

    def render(self, chunk, acc):
        words, hl = [], False
        for tok in chunk.split():
            if tok.startswith("*"):
                hl = True
            words.append((tok.replace("*", "").upper(), hl))
            if tok.rstrip(",.!?").endswith("*"):
                hl = False
        size = 150
        while True:
            f = font(F_COMIC, size)
            sp = f.getlength(" ")
            lines, cur, cw = [], [], 0
            for w in words:
                wl = f.getlength(w[0])
                if cur and cw + sp + wl > 940:
                    lines.append(cur)
                    cur, cw = [], 0
                cw += (sp if cur else 0) + wl
                cur.append(w)
            lines.append(cur)
            widest = max(sum(f.getlength(w[0]) for w in ln) + sp * (len(ln) - 1) for ln in lines)
            if (widest <= 960 and len(lines) <= 2) or size < 70:
                break
            size -= 8
        lh = size * 1.02
        im = Image.new("RGBA", (W, int(lh * len(lines) + 60)), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        for li, ln in enumerate(lines):
            lw = sum(f.getlength(w[0]) for w in ln) + sp * (len(ln) - 1)
            x = (W - lw) / 2
            for w, h in ln:
                for dx, dy, col, sw in ((8, 10, (0, 0, 0), 12), (0, 0, acc if h else (255, 255, 255), 10)):
                    d.text((x + dx, 20 + li * lh + dy), w, font=f, fill=col + (255,), anchor="la",
                           stroke_width=sw, stroke_fill=(0, 0, 0, 255))
                x += f.getlength(w) + sp
        return im

    def draw(self, fr, t, pulse):
        idx = -1
        for i, ts in enumerate(self.times):
            if t >= ts:
                idx = i
        if idx < 0:
            return
        im = self.imgs[idx]
        p = clamp((t - self.times[idx]) / 0.12)
        sc = 1 + (1 - ease_out(p)) * 0.35 + pulse * 0.03
        im2 = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.BILINEAR)
        paste(fr, with_alpha(im2, clamp(p * 3)), W / 2 - im2.width / 2, 330 - im2.height / 2)


class Song:
    def __init__(self, cfg):
        self.cfg = cfg
        self.t0 = float(cfg["clip_start"])
        self.duration = float(cfg.get("duration", 30))
        self.cast = cfg["cast"]
        lines = cfg["lines"]
        for i, l in enumerate(lines):
            if l.get("end") is None:
                l["end"] = lines[i + 1]["start"] if i + 1 < len(lines) else l["start"] + 4
        rv = float(cfg.get("reveal", 0.88))
        self.items = [(l, Lyric(l, rv)) for l in lines]

    def pulse(self, st):
        P = 60.0 / float(self.cfg["bpm"])
        x = st - float(self.cfg.get("beat_offset", 0))
        n = int(x // P)
        return (1.0 if n % 2 == 0 else 0.6) * math.exp(-(x - n * P) * 8)

    def frame(self, t):
        st = t + self.t0
        pu = self.pulse(st)
        cur = None
        for it in self.items:
            if it[0]["start"] <= st:
                cur = it
        if cur is None:
            cur = self.items[0]
        line, lyr = cur
        a, b = sunburst(line.get("bg", "gelb"))
        fr = Image.blend(a, b, min(1, pu * 0.8)) if pu > 0.05 else a.copy()
        lt = st - line["start"]
        D = line["end"] - line["start"]
        # Illustration
        vis = line.get("visual")
        if vis:
            size = int(line.get("panel", 800))
            p = Pen(size * 2)
            VISUALS[vis["type"]](p, max(0, lt), D, vis, pu)
            im = p.im.resize((size, size), Image.LANCZOS)
            e = ease_out(lt / 0.25)
            sc = 0.85 + 0.15 * e
            if sc < 0.999:
                im = im.resize((int(size * sc), int(size * sc)), Image.BILINEAR)
            paste(fr, with_alpha(im, clamp(e * 1.4)), W / 2 - im.width / 2, 880 - im.height / 2)
        # Figuren
        for c in line.get("cast", []):
            spec = self.cast[c["who"]]
            jump = pu * 14 if c.get("bounce", True) else 0
            im = draw_person(spec, c.get("face", "smug"), c.get("pose", "down"), c.get("item"), st, s=0.78)
            x = c.get("x", 540)
            if x > 560:
                im = ImageOps.mirror(im)
            paste(fr, im, x - im.width / 2, 1905 - im.height - jump)
        lyr.draw(fr, st, pu)
        return fr.convert("RGB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("-o", "--output")
    ap.add_argument("--preview", type=float)
    ap.add_argument("--silent", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.config, encoding="utf-8"))
    s = Song(cfg)
    if a.preview is not None:
        s.frame(a.preview).save(a.output or "preview.png")
        return
    out = a.output or os.path.splitext(a.config)[0] + ".mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    if cfg.get("audio") and not a.silent:
        cmd += ["-ss", str(cfg.get("audio_start", s.t0)), "-i", cfg["audio"], "-map", "0:v", "-map", "1:a", "-c:a", "aac",
                "-b:a", "192k", "-af", "afade=t=out:st=%.2f:d=0.6" % (s.duration - 0.6)]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-t", f"{s.duration:.3f}", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = int(s.duration * FPS)
    for k in range(total):
        p.stdin.write(s.frame(k / FPS).tobytes())
        if k % 90 == 0:
            print(f"\r{k * 100 // total:3d}%", end="", file=sys.stderr, flush=True)
    p.stdin.close()
    p.wait()
    print(f"\rFertig: {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
