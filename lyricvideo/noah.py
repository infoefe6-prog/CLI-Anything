#!/usr/bin/env python3
"""noah – "DU STEUERST NOAH": interaktive Lebens-Serie für TikTok/Reels (1080x1920).

Jede Folge = ein Tag in Noahs Leben, erzählt wie ein Spiel (Lebens-HUD mit Geld/Liebe/Respekt/Energie,
Handy-Nachrichten, Bank-Pushs). Am Ende steht eine Entscheidung A/B – die Community stimmt in den
Kommentaren ab, die nächste Folge zeigt die Konsequenz.

  python3 noah.py series/noah_tag1.json -o tag1.mp4
  python3 noah.py series/noah_tag1.json --preview 12 -o p.png

Folge-JSON: day, clock, noah{spec}, people{name:spec}, stats{geld,liebe,respekt,energie}, beats[…]
  beat kind "hook":     say[], show[] (große Texte, *Wort* = neon)
  beat kind "scene":    bg, time, say[], noah{face,pose,item,x,then}, others[{who,…}],
                        ui[{type chat|bank, from, who, text, at}], stats[{stat,to,at}], emoji[{e,at}]
  beat kind "decision": say[], q, a{text,e}, b{text,e}, next
Sätze können mit [baff] [lustig] [wuetend] [fluester] [neutral] [muede] beginnen (Emotion der Stimme).
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cartoon import (W, H, FPS, SR, Voice, clean, sfx, pluck, draw_person, get_bg, emoji_img, Caption, syll,  # noqa: E402
                     AUTO_EMOJI)
from lyricvid import font, clamp, ease_out, ease_back, with_alpha  # noqa: E402
from clipvid import paste  # noqa: E402

NEON = (60, 255, 140)
PURP = (176, 120, 255)
RED = (255, 72, 96)
GOLD = (255, 214, 40)
F_HEAD = "Anton-Regular.ttf"
F_UI = "Inter-Bold.otf"
F_UI2 = "Inter-SemiBold.otf"
F_CAP = "Fredoka-Bold.ttf"
BPM = 90
STATS = [("geld", "💶", "GELD"), ("liebe", "❤️", "LIEBE"), ("respekt", "😎", "RESPEKT"), ("energie", "⚡", "ENERGIE")]
EMO_RE = re.compile("([\U0001F000-\U0001FAFF⌀-⏿☀-➿]️?)")


def key(w):
    return re.sub(r"\W", "", w.lower())


# ------------------------------------------------------------ text with emoji
def tokens(text):
    out = []
    for part in EMO_RE.split(text):
        if not part:
            continue
        if EMO_RE.fullmatch(part):
            out.append(("e", part))
        else:
            out.append(("t", part.replace("️", "")))
    return out


def rich_len(text, f):
    return sum(f.getlength(s) if k == "t" else f.size * 1.2 for k, s in tokens(text))


def rich_draw(im, x, y, text, f, fill):
    """Text mit Farb-Emojis; (x, y) = linke Grundlinie."""
    d = ImageDraw.Draw(im)
    for k, s in tokens(text):
        if k == "t":
            d.text((x, y), s, font=f, fill=fill, anchor="ls")
            x += f.getlength(s)
        else:
            e = emoji_img(s, int(f.size * 1.05))
            im.alpha_composite(e, (int(x + f.size * 0.08), int(y - f.size * 0.92)))
            x += f.size * 1.2
    return x


def wrap(text, f, maxw):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if cur and rich_len(t.replace("*", ""), f) > maxw:
            lines.append(cur)
            cur = w
        else:
            cur = t
    if cur:
        lines.append(cur)
    return lines


def marked_text(text, size, maxw=960, col=(255, 255, 255), hi=NEON):
    """Großer Headline-Text (Anton), *Wörter* in Neon, zentriert, mit Kontur."""
    f = font(F_HEAD, size)
    while size > 60 and (len(wrap(text.replace("*", ""), f, maxw)) > 2 or
                         max(f.getlength(w) for w in text.replace("*", "").split()) > maxw):
        size -= 6
        f = font(F_HEAD, size)
    lines = wrap(text, f, maxw)
    lh = int(size * 1.08)
    im = Image.new("RGBA", (W, lh * len(lines) + 40), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i, ln in enumerate(lines):
        words = ln.split()
        tw = sum(f.getlength(w.replace("*", "")) for w in words) + f.getlength(" ") * (len(words) - 1)
        x = (W - tw) / 2
        on = False
        for w in words:
            if w.startswith("*"):
                on = True
            c = hi if on else col
            ww = w.replace("*", "")
            d.text((x, 20 + i * lh), ww, font=f, fill=c + (255,), anchor="la", stroke_width=6, stroke_fill=(0, 0, 0, 255))
            x += f.getlength(ww) + f.getlength(" ")
            if w.endswith("*"):
                on = False
    return im


def glitch(im, u, seed=0):
    """RGB-Split + Versatz in den ersten Zehntelsekunden."""
    if u >= 0.2:
        return im
    a = 1 - u / 0.2
    r, g, b, al = im.split()
    off = int(18 * a)
    rng = np.random.default_rng(seed + int(u * 100))
    base = Image.new("RGBA", im.size, (0, 0, 0, 0))
    red = Image.merge("RGBA", (r, Image.new("L", im.size, 0), Image.new("L", im.size, 0), al.point(lambda v: v * 0.7)))
    cya = Image.merge("RGBA", (Image.new("L", im.size, 0), g, b, al.point(lambda v: v * 0.7)))
    base.alpha_composite(red, (off, 0))
    base.alpha_composite(cya, (-off, 0) if off else (0, 0))
    base.alpha_composite(im, (int(rng.integers(-8, 9) * a), 0))
    return base


# ------------------------------------------------------------------ pieces
_cache = {}


def avatar(spec, emoji=None, size=100, ring=NEON):
    k = ("av", json.dumps(spec, sort_keys=True), emoji, size, ring)
    if k in _cache:
        return _cache[k]
    S = 2
    im = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0))
    m = Image.new("L", (size * S, size * S), 0)
    ImageDraw.Draw(m).ellipse((0, 0, size * S - 1, size * S - 1), fill=255)
    bg = Image.new("RGBA", (size * S, size * S), (230, 236, 245, 255))
    if emoji:
        e = emoji_img(emoji, int(size * S * 0.62))
        bg.alpha_composite(e, ((size * S - e.width) // 2, (size * S - e.height) // 2))
    else:
        p = draw_person(spec, "happy", "down", None, 0.0, s=0.75 * S * size / 100)
        side = int(p.width * 0.78)
        x0 = (p.width - side) // 2
        head = p.crop((x0, int(p.height * 0.02), x0 + side, int(p.height * 0.02) + side)).resize((size * S, size * S), Image.LANCZOS)
        bg.alpha_composite(head)
    im.paste(bg, (0, 0), m)
    d = ImageDraw.Draw(im)
    d.ellipse((2, 2, size * S - 3, size * S - 3), outline=ring + (255,), width=5 * S)
    _cache[k] = im.resize((size, size), Image.LANCZOS)
    return _cache[k]


def make_notif(n, people):
    """Push-Benachrichtigung im Handy-Look."""
    S = 2
    w = 960
    ftit, ftxt, fapp = font(F_UI, 36 * S), font(F_UI2, 34 * S), font(F_UI2, 24 * S)
    if n["type"] == "bank":
        app, title, ring, av = "BANKING · jetzt", n.get("title", n.get("text", "")), RED, avatar({}, "🏦", 100, RED)
        body = n.get("sub", "")
        ftit = font(F_UI, 52 * S)
    else:
        who = n.get("who")
        app, title, ring = "NACHRICHTEN · jetzt", n["from"], NEON
        av = avatar(people.get(who, {}), n.get("avatar_emoji") if who not in people else None, 100)
        body = n["text"]
    lines = wrap(body, ftxt, (w - 190) * S) if body else []
    th = 52 if n["type"] == "bank" else 40
    h = 92 + th + 46 * len(lines) + 34
    im = Image.new("RGBA", (w * S, (h + 16) * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((6 * S, 14 * S, w * S - 1, (h + 15) * S), radius=42 * S, fill=(0, 0, 0, 70))
    d.rounded_rectangle((0, 0, (w - 6) * S, h * S), radius=42 * S, fill=(250, 250, 252, 248))
    im.alpha_composite(av.resize((100 * S, 100 * S), Image.LANCZOS), (30 * S, 30 * S))
    d.text((158 * S, 52 * S), app, font=fapp, fill=(130, 132, 140, 255), anchor="ls")
    title_col = RED if n["type"] == "bank" else (20, 20, 24)
    rich_draw(im, 158 * S, (60 + th + 14) * S, title, ftit, title_col + (255,))
    for i, ln in enumerate(lines):
        rich_draw(im, 158 * S, (60 + th + 14 + 50 + i * 46) * S, ln, ftxt, (40, 40, 46, 255))
    return im.resize((w, h + 16), Image.LANCZOS)


def hook_bg():
    if "hookbg" not in _cache:
        im = Image.new("RGBA", (W, H), (8, 10, 14, 255))
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        for x in range(0, W, 60):
            d.line([(x, 0), (x, H)], fill=(60, 255, 140, 26), width=2)
        for y in range(0, H, 60):
            d.line([(0, y), (W, y)], fill=(60, 255, 140, 26), width=2)
        im = Image.alpha_composite(im, ov)
        v = Image.new("L", (W, H), 0)
        ImageDraw.Draw(v).ellipse((-300, -200, W + 300, H + 200), fill=255)
        v = v.filter(ImageFilter.GaussianBlur(260))
        dark = Image.new("RGBA", (W, H), (0, 0, 0, 255))
        _cache["hookbg"] = Image.composite(im, dark, v)
    return _cache["hookbg"]


def brackets(d, x0, y0, x1, y1, col, L=60, wdt=8):
    for (x, y, sx, sy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        d.line([(x, y + sy * L), (x, y), (x + sx * L, y)], fill=col, width=wdt)


# ------------------------------------------------------------------- audio
def music_noah(dur):
    """Dunkler Trap-Beat in a-Moll (90 BPM), Pluck-Arpeggio + 808."""
    n = int(dur * SR) + SR
    out = np.zeros(n, np.float32)
    beat = 60 / BPM
    chords = [[220.0, 261.6, 329.6], [174.6, 220.0, 261.6], [261.6, 329.6, 392.0], [196.0, 246.9, 293.7]]
    roots = [55.0, 43.65, 65.4, 49.0]
    cache = {}

    def add(sig, t, g=1.0):
        i = int(t * SR)
        if i < n:
            j = min(n, i + len(sig))
            out[i:j] += sig[: j - i] * g
    tt = np.arange(int(0.9 * SR)) / SR
    rng = np.random.default_rng(3)
    kick = np.sin(2 * np.pi * (45 * tt + 60 / 25 * (1 - np.exp(-25 * tt)))) * np.exp(-9 * tt) * 0.4
    sn = int(0.2 * SR)
    snare = (rng.normal(0, 1, sn) * 0.6 + np.sin(2 * np.pi * 190 * np.arange(sn) / SR)) * np.exp(-18 * np.arange(sn) / SR) * 0.12
    hn = int(0.03 * SR)
    hat = np.diff(rng.normal(0, 1, hn + 1)) * np.exp(-120 * np.arange(hn) / SR) * 0.045
    t, bar = 0.0, 0
    while t < dur:
        ch = chords[bar % 4]
        for s in range(8):
            f = ch[[0, 1, 2, 1, 2, 1, 0, 2][s]] * 2
            if f not in cache:
                cache[f] = pluck(f, 0.45, 0.11)
            add(cache[f], t + s * beat / 2)
        r = roots[bar % 4]
        if ("808", r) not in cache:
            ln = int(1.3 * SR)
            x = np.arange(ln) / SR
            cache[("808", r)] = np.tanh(np.sin(2 * np.pi * r * x) * 2.0) * np.exp(-1.6 * x) * 0.3
        add(cache[("808", r)], t)
        add(cache[("808", r)], t + 1.5 * beat, 0.8)
        add(kick, t)
        add(kick, t + 1.5 * beat, 0.8)
        add(snare, t + 2 * beat)
        for h in range(16):
            add(hat, t + h * beat / 4, 1.0 if h % 2 == 0 else 0.5)
        t += 4 * beat
        bar += 1
    return out[: int(dur * SR)]


def sfx2(kind):
    t = lambda d: np.arange(int(d * SR)) / SR  # noqa: E731
    if kind == "ping":
        x = t(0.5)
        a = np.sin(2 * np.pi * 1568 * x) * np.exp(-x * 9) * (x < 0.12)
        b = np.sin(2 * np.pi * 2093 * x) * np.exp(-np.maximum(0, x - 0.12) * 7) * (x >= 0.12)
        return ((a + b) * 0.22).astype(np.float32)
    if kind == "buzz":
        x = t(0.42)
        return (np.sign(np.sin(2 * np.pi * 150 * x)) * (np.sin(2 * np.pi * 9 * x) > -0.2) * np.exp(-x * 2) * 0.05).astype(np.float32)
    if kind == "up":
        out = np.zeros(int(0.5 * SR), np.float32)
        for k, f in enumerate([784, 988, 1319]):
            x = t(0.3)
            s = np.sin(2 * np.pi * f * x) * np.exp(-x * 14) * 0.16
            i = int(k * 0.07 * SR)
            out[i:i + len(s)] += s[: len(out) - i]
        return out
    if kind == "down":
        x = t(0.55)
        f = 520 * np.exp(-x * 2.2)
        return (np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * np.exp(-x * 4) * 0.08).astype(np.float32)
    if kind == "glitch":
        rng = np.random.default_rng(9)
        x = rng.normal(0, 1, int(0.18 * SR)) * (rng.random(int(0.18 * SR) // 400 + 1).repeat(400)[: int(0.18 * SR)] > 0.4)
        return (x * 0.16).astype(np.float32)
    return sfx(kind)


# ------------------------------------------------------------------ episode
class Day:
    def __init__(self, cfg):
        self.cfg = cfg
        self.voice = Voice(cfg.get("voice"))
        self.noah = cfg.get("noah", {})
        self.people = cfg.get("people", {})
        self.vtrack, self.events, self.punches, self.flashes, self.segs = [], [], [], [], []
        self.stat0 = dict(cfg["stats"])
        self.changes = {k: [] for k, _, _ in STATS}
        self.goal = cfg.get("goal")          # {"label", "icon", "start"} – Staffel-Ziel in %
        if self.goal:
            self.stat0["ziel"] = self.goal.get("start", 0)
            self.changes["ziel"] = []
        self.caption = Caption()
        self.duck = []          # (t0, t1): Musik leise (Drop)
        self.hud_t0 = None
        t = 0.0
        for i, b in enumerate(cfg["beats"]):
            kind = b.get("kind", "scene")
            st = t
            caps, wt, sents, end = self.speak(b["say"], st + (0.15 if i == 0 else 0.3))
            seg = dict(kind=kind, start=st, b=b, caps=caps, wt=wt, sents=sents, idx=i, ui=[], emojis=[])
            if kind == "hook":
                for k, (s0, _, _) in enumerate(sents):
                    self.events += [(s0, "glitch"), (s0, "whoosh")]
                    self.punches.append((s0, 0.05 if k < len(sents) - 1 else 0.13))
                s0 = sents[-1][0]
                self.events.append((s0, "boom"))
                self.flashes.append(s0)
                end += 0.25
            elif kind == "scene":
                if self.hud_t0 is None:
                    self.hud_t0 = st
                self.events.append((st, "whoosh"))
                seg["labels"] = []
                for lb in b.get("labels", []):
                    ta = wt.get(key(lb.get("at", "")), st + 0.6)
                    seg["labels"].append((ta, lb))
                    self.events.append((ta, "pop"))
                for n in b.get("ui", []):
                    ta = wt.get(key(n.get("at", "")), st + 0.4)
                    self.events += [(ta, "ping"), (ta, "buzz")]
                    seg["ui"].append((ta, make_notif(n, self.people)))
                for s in b.get("stats", []):
                    ta = wt.get(key(s.get("at", "")), st + 0.6)
                    self.changes[s["stat"]].append((ta, s["to"]))
                for nm in self.changes:
                    self.changes[nm].sort()
                for s in b.get("stats", []):
                    ta = wt.get(key(s.get("at", "")), st + 0.6)
                    before = self.value(s["stat"], ta - 1e-3)
                    self.events.append((ta, "up" if s["to"] >= before else "down"))
                    self.punches.append((ta, 0.05))
                people = [(b.get("noah", {}), b.get("noah", {}).get("x", 540))]
                people += [(o, o.get("x", 330)) for o in b.get("others", [])]
                for pp, x in people:
                    th = pp.get("then")
                    if th and key(th["at"]) in wt:
                        e = AUTO_EMOJI.get(th.get("pose")) or AUTO_EMOJI.get(th.get("face"))
                        if e:
                            seg["emojis"].append((wt[key(th["at"])], e, x))
                        self.events.append((wt[key(th["at"])], "bonk"))
                for em in b.get("emoji", []):
                    seg["emojis"].append((wt.get(key(em.get("at", "")), st + 0.8), em["e"], em.get("x", 540)))
                for te, _, _ in seg["emojis"]:
                    self.events.append((te, "bubble"))
                end += 0.15
            elif kind == "decision":
                self.events += [(st - 0.9, "riser"), (st, "boom"), (st, "glitch")]
                self.flashes.append(st)
                self.punches.append((st, 0.12))
                self.duck.append((st - 0.05, st + 1.0))
                seg["ta"] = wt.get("a", st + 0.8)
                seg["tb"] = wt.get("b", seg["ta"] + 0.5)
                seg["tcta"] = wt.get(key(b.get("cta_at", "kommentare")), seg["tb"] + 0.8)
                seg["tnext"] = wt.get(key(b.get("next_at", "morgen")), seg["tcta"] + 1.0)
                for tt_ in (seg["ta"], seg["tb"]):
                    self.events.append((tt_, "pop"))
                    self.punches.append((tt_, 0.05))
                self.events += [(seg["tcta"], "bubble"), (seg["tnext"], "ding")]
                end += 1.3
            seg["end"] = end
            self.segs.append(seg)
            t = end
        self.duration = t

    def speak(self, says, t0, gap=0.24):
        caps, wt, sents = [], {}, []
        tt = t0
        for sent in says:
            au = self.voice.say(sent)
            dur = len(au) / SR
            self.vtrack.append((tt, au))
            ws = clean(sent).split()
            wts = [syll(w) for w in ws]
            cum = np.cumsum([0] + wts) / sum(wts)
            at = lambda j: tt + 0.03 + cum[j] * dur * 0.95  # noqa: E731
            for j, w in enumerate(ws):
                wt.setdefault(key(w), at(j))
            k = 0
            while k < len(ws):
                n = 3 if len(ws) - k > 4 else len(ws) - k if len(ws) - k <= 3 else 2
                caps.append(([w.upper() for w in ws[k:k + n]], at(k), at(k + n), [at(k + j) for j in range(n)]))
                k += n
            sents.append((tt, tt + dur, clean(sent)))
            tt += dur + gap
        return caps, wt, sents, tt

    def value(self, k, t):
        v = self.stat0[k]
        for ta, to in self.changes[k]:
            if t < ta:
                break
            v = v + (to - v) * ease_out(clamp((t - ta) / 0.6))
        return v

    # ------------------------------------------------------------- drawing
    def hud(self, fr, t, clock):
        if self.hud_t0 is None or t < self.hud_t0:
            return
        e = ease_back(clamp((t - self.hud_t0) / 0.4))
        gh = 58 if self.goal else 0
        x0, y0, x1, y1 = 36, 128, 1044, 336 + gh
        layer = Image.new("RGBA", (W, 420), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle((x0, y0, x1, y1), radius=30, fill=(10, 12, 16, 222), outline=NEON + (255,), width=3)
        head = self.cfg.get("countdown", "DU STEUERST NOAH")
        rich_draw(layer, x0 + 30, y0 + 46, head, font(F_UI, 30), NEON + (255,))
        if self.goal:
            gy = y0 + 76
            gv = self.value("ziel", t)
            layer.alpha_composite(emoji_img(self.goal.get("icon", "🎯"), 40), (x0 + 26, gy))
            d.text((x0 + 80, gy + 32), self.goal["label"], font=font(F_UI, 26), fill=(255, 255, 255, 255), anchor="ls")
            gx0, gx1 = x0 + 430, x1 - 140
            d.rounded_rectangle((gx0, gy + 10, gx1, gy + 34), radius=12, fill=(48, 52, 60, 255))
            d.rounded_rectangle((gx0, gy + 10, gx0 + max(24, (gx1 - gx0) * gv / 100), gy + 34), radius=12, fill=GOLD + (255,))
            d.text((x1 - 30, gy + 34), f"{gv:.0f} %", font=font(F_UI, 34), fill=GOLD + (255,), anchor="rs")
        day = f"TAG {self.cfg.get('day', 1)} · {clock}"
        d.text((x1 - 30, y0 + 46), day, font=font(F_UI, 30), fill=(255, 255, 255, 255), anchor="rs")
        d.line([(x0 + 24, y0 + 66), (x1 - 24, y0 + 66)], fill=(60, 255, 140, 70), width=2)
        bw = (x1 - x0 - 40) / 4
        floaters = []
        for i, (k, emo, lab) in enumerate(STATS):
            bx = x0 + 20 + i * bw
            by = y0 + 82 + gh
            v = self.value(k, t)
            last = [(ta, to) for ta, to in self.changes[k] if ta <= t < ta + 1.5]
            if last:
                ta, to = last[-1]
                before = self.value(k, ta - 1e-3)
                up = to >= before
                u = t - ta
                glow = (1 - u / 1.5) * (0.6 + 0.4 * math.sin(u * 20))
                col = NEON if up else RED
                d.rounded_rectangle((bx + 4, by - 4, bx + bw - 6, by + 112), radius=18, fill=col + (int(80 * glow),))
                delta = to - before
                txt = (f"{delta:+.0f} €" if k == "geld" else f"{delta:+.0f}")
                floaters.append((bx + bw / 2, by + 40 - u * 50, txt, col, clamp((1.5 - u) / 0.4)))
            ei = emoji_img(emo, 46)
            layer.alpha_composite(ei, (int(bx + 14), int(by + 30)))
            d.text((bx + 74, by + 30), lab, font=font(F_UI, 22), fill=(150, 156, 168, 255), anchor="ls")
            if k == "geld":
                d.text((bx + 74, by + 84), f"{v:.0f} €", font=font(F_UI, 42), fill=(255, 255, 255, 255), anchor="ls")
            else:
                bx0, bx1 = bx + 74, bx + bw - 20
                d.rounded_rectangle((bx0, by + 56, bx1, by + 80), radius=12, fill=(48, 52, 60, 255))
                fill = NEON if v >= 50 else GOLD if v >= 25 else RED
                d.rounded_rectangle((bx0, by + 56, bx0 + max(24, (bx1 - bx0) * v / 100), by + 80), radius=12, fill=fill + (255,))
        paste(fr, layer, 0, -260 * (1 - e))
        d2 = ImageDraw.Draw(fr)
        for x, y, txt, col, a in floaters:
            d2.text((x, y), txt, font=font(F_HEAD, 64), fill=col + (int(255 * a),), anchor="mt",
                    stroke_width=5, stroke_fill=(0, 0, 0, int(255 * a)))

    def frame(self, t):
        seg = self.segs[-1]
        for s in self.segs:
            if s["start"] <= t < s["end"]:
                seg = s
                break
        fr = getattr(self, "f_" + seg["kind"])(seg, t)
        return self.post(fr.convert("RGB"), t, seg)

    def f_hook(self, seg, t):
        b = seg["b"]
        fr = hook_bg().copy()
        d = ImageDraw.Draw(fr)
        sy = (t * 520) % (H + 400) - 200
        band = Image.new("RGBA", (W, 90), (60, 255, 140, 16))
        if -80 < sy < H - 10:
            paste(fr, band, 0, sy)
        show = b.get("show", [s[2] for s in seg["sents"]])
        y = 330
        for k, txt in enumerate(show):
            ck = ("hk", txt, k)
            if ck not in _cache:
                _cache[ck] = marked_text(txt, 104 if k < len(show) - 1 else 132, maxw=1000)
            im = _cache[ck]
            s0 = seg["sents"][k][0] if k < len(seg["sents"]) else seg["start"]
            if t >= s0:
                im = glitch(im, t - s0, k)
                p = ease_back(clamp((t - s0) / 0.25))
                sc = 0.75 + 0.25 * p
                im2 = im.resize((int(im.width * sc), int(im.height * sc)), Image.BILINEAR)
                paste(fr, im2, W / 2 - im2.width / 2, y + im.height / 2 - im2.height / 2)
            y += im.height - 10
        p = draw_person(self.noah, b.get("face", "neutral"), b.get("pose", "down"), b.get("item"), t, s=0.62)
        px, py = W / 2 - p.width / 2, 1760 - p.height
        paste(fr, p, px, py)
        pulse = 0.5 + 0.5 * math.sin(t * 6)
        col = NEON + (int(150 + 100 * pulse),)
        brackets(d, px + 20, py - 10, px + p.width - 20, 1770, col)
        d.text((W / 2, py - 40), "NOAH · 19 · SPIELER: DU", font=font(F_UI, 34), fill=NEON + (255,), anchor="ms")
        return fr

    def actors(self, fr, b, t, wt):
        acts = []
        for o in b.get("others", []):
            spec = dict(self.people.get(o.get("who"), {}))
            acts.append((spec, o, o.get("x", 330), True))
        n = b.get("noah", {})
        acts.append((self.noah, n, n.get("x", 540), False))
        for spec, o, x, mirror in acts:
            face, pose = o.get("face", "neutral"), o.get("pose", "down")
            th = o.get("then")
            if th and t >= wt.get(key(th["at"]), 1e9):
                face, pose = th.get("face", face), th.get("pose", pose)
            look = (1.0 if x < 540 else -1.0) if len(acts) > 1 else 0.0
            im = draw_person(spec, face, pose, o.get("item"), t, s=0.92, look=look * (-1 if mirror else 1))
            if mirror:
                from PIL import ImageOps
                im = ImageOps.mirror(im)
            paste(fr, im, x - im.width / 2, 1700 - im.height)

    def f_scene(self, seg, t):
        b = seg["b"]
        fr = get_bg(b["bg"]).copy()
        self.actors(fr, b, t, seg["wt"])
        for lt_, lb in seg.get("labels", []):
            u = t - lt_
            if u < 0:
                continue
            e = ease_back(clamp(u / 0.3))
            d = ImageDraw.Draw(fr)
            x, y_, tx, ty = lb["x"], lb["y"], lb["tx"], lb["ty"]
            ex, ey = x + (tx - x) * clamp(u / 0.2), y_ + (ty - y_) * clamp(u / 0.2)
            d.line([(x, y_), (ex, ey)], fill=(0, 0, 0, 255), width=10)
            d.line([(x, y_), (ex, ey)], fill=(255, 255, 255, 255), width=5)
            d.ellipse((x - 11, y_ - 11, x + 11, y_ + 11), fill=(255, 255, 255, 255), outline=(0, 0, 0, 255), width=4)
            ck = ("lbl", lb["text"])
            if ck not in _cache:
                f = font(F_HEAD, 46)
                w = int(f.getlength(lb["text"])) + 40
                im = Image.new("RGBA", (w, 72), (0, 0, 0, 0))
                dd = ImageDraw.Draw(im)
                dd.rectangle((0, 0, w - 1, 71), fill=tuple(lb.get("color", GOLD)) + (255,), outline=(0, 0, 0, 255), width=5)
                dd.text((w / 2, 37), lb["text"], font=f, fill=(0, 0, 0, 255), anchor="mm")
                _cache[ck] = im.rotate(lb.get("rot", -3), resample=Image.BICUBIC, expand=True)
            im = _cache[ck]
            im2 = im.resize((max(1, int(im.width * e)), max(1, int(im.height * e))), Image.BILINEAR)
            paste(fr, im2, tx - im2.width / 2, ty - im2.height / 2)
        y = 372 + (58 if self.goal else 0)
        for ta, im in seg["ui"]:
            u = t - ta
            if u < 0:
                continue
            e = ease_back(clamp(u / 0.35))
            sh = math.sin(u * 90) * 12 * (1 - u / 0.5) if u < 0.5 else 0
            paste(fr, with_alpha(im, clamp(u / 0.15)), 60 + sh, y - (1 - e) * 260)
            y += (im.height + 6) * e
        for te, e_, x in seg["emojis"]:
            u = t - te
            if 0 <= u < 1.4:
                im = emoji_img(e_)
                p = max(0.05, ease_back(clamp(u / 0.25)))
                im2 = im.resize((max(1, int(im.width * p)), max(1, int(im.height * p))), Image.BILINEAR)
                ex = min(max(x + (190 if x >= 540 else -190), 95), W - 95)
                paste(fr, with_alpha(im2, clamp((1.4 - u) / 0.3)), ex - im2.width / 2, 960 - u * 60 - im2.height / 2)
        for words, c0, c1, wts in seg["caps"]:
            if c0 <= t < c1 + 0.15:
                cur = max([j for j, w_ in enumerate(wts) if t >= w_] or [0])
                self.caption.draw(fr, words, cur, 0.7 + 0.3 * ease_back(clamp((t - c0) / 0.16)))
                break
        self.hud(fr, t, b.get("time", "--:--"))
        return fr

    def f_decision(self, seg, t):
        b = seg["b"]
        prev = [s for s in self.segs if s["kind"] == "scene" and s["start"] < seg["start"]]
        ck = ("decbg", prev[-1]["b"]["bg"] if prev else "")
        if ck not in _cache:
            base = get_bg(prev[-1]["b"]["bg"]).copy() if prev else hook_bg().copy()
            base = base.filter(ImageFilter.GaussianBlur(14))
            base = Image.alpha_composite(base, Image.new("RGBA", (W, H), (5, 6, 10, 175)))
            _cache[ck] = base
        fr = _cache[ck].copy()
        lt = t - seg["start"]
        tk = ("q", b.get("q", "WAS SOLL NOAH TUN?"))
        if tk not in _cache:
            _cache[tk] = marked_text(b.get("q", "WAS SOLL NOAH TUN?"), 120)
        q = glitch(_cache[tk], lt)
        dy = 58 if self.goal else 0
        paste(fr, q, 0, 420 + dy - q.height / 2)
        for side, ta, col, yy in (("a", seg["ta"], NEON, 640 + dy), ("b", seg["tb"], PURP, 900 + dy)):
            u = t - ta
            if u < 0:
                continue
            ck = ("btn", side, b[side]["text"])
            if ck not in _cache:
                _cache[ck] = self.button(side.upper(), b[side].get("e"), b[side]["text"], col, b[side].get("sub"))
            im = _cache[ck]
            e = ease_back(clamp(u / 0.35))
            beat = 60 / BPM
            pul = 1 + 0.025 * math.exp(-((t - seg["start"]) % beat) * 8) if u > 0.4 else 1
            s = (0.6 + 0.4 * e) * pul
            im2 = im.resize((int(im.width * s), int(im.height * s)), Image.BILINEAR)
            x = 490 - im2.width / 2 + (1 - e) * (-300 if side == "a" else 300)
            paste(fr, with_alpha(im2, clamp(u / 0.15)), x, yy - im2.height / 2)
        if t >= seg["tcta"]:
            u = t - seg["tcta"]
            ck = ("cta",)
            if ck not in _cache:
                im = Image.new("RGBA", (W, 140), (0, 0, 0, 0))
                rich_draw(im, 0, 100, "👇 SCHREIB  A  ODER  B 👇", font(F_CAP, 74), GOLD + (255,))
                bb = im.getbbox()
                im = im.crop((bb[0] - 10, 0, bb[2] + 10, 140))
                _cache[ck] = im
            im = _cache[ck]
            bounce = abs(math.sin(u * 5)) * 18
            e = ease_back(clamp(u / 0.3))
            im2 = im.resize((max(1, int(im.width * e)), max(1, int(im.height * e))), Image.BILINEAR)
            paste(fr, im2, 490 - im2.width / 2, 1130 + dy - im2.height / 2 - bounce)
        if t >= seg["tnext"]:
            u = t - seg["tnext"]
            ck = ("next", b.get("next", ""))
            if ck not in _cache:
                f = font(F_UI, 40)
                txt = b.get("next", "TAG 2 · MORGEN 18:00")
                w = int(f.getlength(txt)) + 80
                im = Image.new("RGBA", (w, 92), (0, 0, 0, 0))
                dd = ImageDraw.Draw(im)
                dd.rounded_rectangle((0, 0, w - 1, 91), radius=46, fill=(10, 12, 16, 235), outline=NEON + (255,), width=4)
                dd.text((w / 2, 47), txt, font=f, fill=NEON + (255,), anchor="mm")
                _cache[ck] = im
            im = _cache[ck]
            e = ease_back(clamp(u / 0.35))
            paste(fr, with_alpha(im, clamp(e)), 490 - im.width / 2, 1290 + dy + (1 - e) * 40)
        self.hud(fr, t, prev[-1]["b"].get("time", "--:--") if prev else "--:--")
        return fr

    def button(self, letter, emo, text, col, sub=None):
        S = 2
        w, h = 880, 220
        im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), radius=44 * S, fill=(14, 16, 22, 240), outline=col + (255,), width=7 * S)
        d.ellipse((28 * S, 40 * S, 168 * S, 180 * S), fill=col + (255,))
        d.text((98 * S, 112 * S), letter, font=font(F_HEAD, 96 * S), fill=(10, 12, 16, 255), anchor="mm")
        x = 196
        if emo:
            e = emoji_img(emo, 90 * S)
            im.alpha_composite(e, (x * S, (h * S - e.height) // 2))
            x += 112
        f = font(F_CAP, 52 * S)
        lines = wrap(text, f, (w - x - 30) * S)
        fs = font(F_UI2, 30 * S)
        subl = wrap(sub, fs, (w - x - 30) * S)[:2] if sub else []
        lh, sh = 60, 38
        tot = lh * len(lines) + sh * len(subl) + (8 if subl else 0)
        y0 = h / 2 - tot / 2 + 46
        for i, ln in enumerate(lines):
            rich_draw(im, x * S, (y0 + i * lh) * S, ln, f, (255, 255, 255, 255))
        for i, ln in enumerate(subl):
            rich_draw(im, x * S, (y0 + (len(lines) - 1) * lh + 8 + (i + 1) * sh) * S, ln, fs, col + (255,))
        return im.resize((w, h), Image.LANCZOS)

    def post(self, fr, t, seg):
        z, dx, dy = 1.0, 0.0, 0.0
        z += 0.012 * math.exp(-(t % (60 / BPM)) * 10)
        for ti, st in self.punches:
            u = t - ti
            if 0 <= u < 0.7:
                e = math.exp(-u * 8)
                z += st * e
                dx += math.sin(u * 85 + ti) * st * 300 * e
                dy += math.cos(u * 71 + ti) * st * 220 * e
        lt = t - seg["start"]
        blur = 0
        if seg["kind"] == "scene":
            z += 0.04 * lt / max(1e-3, seg["end"] - seg["start"])
            if lt < 0.22:
                p = lt / 0.22
                z += 0.2 * (1 - p) ** 2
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

    # ---------------------------------------------------------------- audio
    def audio(self, path):
        n = int(self.duration * SR) + SR
        voice, fx = np.zeros(n, np.float32), np.zeros(n, np.float32)
        for t, a in self.vtrack:
            i = int(t * SR)
            j = min(n, i + len(a))
            voice[i:j] += a[: j - i]
        cache = {}
        for t, k in self.events:
            if k not in cache:
                cache[k] = sfx2(k)
            s = cache[k]
            i = max(0, int(t * SR))
            j = min(n, i + len(s))
            fx[i:j] += s[: j - i]
        mus = np.zeros(n, np.float32)
        m = music_noah(self.duration + 0.5)
        mus[: len(m)] = m[:n]
        g = np.ones(n, np.float32)
        for a, b in self.duck:
            g[int(a * SR): int(b * SR)] = 0.15
        g = np.convolve(g, np.ones(2205) / 2205, "same")
        env = np.convolve(np.abs(voice), np.ones(4410) / 4410, "same")
        duck = 1 - 0.5 * np.clip(env * 12, 0, 1)
        mx = voice + fx * 0.8 + mus * 0.42 * duck * g
        L = int(self.duration * SR)
        mx = mx[:L]
        fade = np.minimum(1, (L - np.arange(L)) / (0.4 * SR))
        mx = np.tanh(mx * 1.1) * 0.85 * fade
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.clip(mx, -1, 1) * 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode")
    ap.add_argument("-o", "--output")
    ap.add_argument("--preview", type=float)
    a = ap.parse_args()
    ep = Day(json.load(open(a.episode, encoding="utf-8")))
    if a.preview is not None:
        ep.frame(a.preview).save(a.output or "preview.png")
        print(f"Dauer: {ep.duration:.1f}s")
        return
    out = a.output or os.path.splitext(a.episode)[0] + ".mp4"
    wav = out + ".wav"
    ep.audio(wav)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", wav, "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
           "-af", "alimiter=limit=0.89", "-movflags", "+faststart", "-t", f"{ep.duration:.3f}", out]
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
