# lyricvid – Lyric-Videos im „App-Karten“-Stil

Jede Textzeile wird Wort für Wort eingeblendet. Schlüsselwörter, die du mit `*Sternchen*` markierst, erscheinen farbig, kursiv und unterstrichen. Rechts daneben animiert eine passende App-Karte. Ausgabe: MP4 in 1280×720 bei 30 fps (änderbar; `width: 1080, height: 1920` ergibt ein Hochformat-Video).

## Schnellstart

```bash
python3 lyricvid.py render beispiel_standort.json -o video.mp4      # rendern
python3 lyricvid.py render beispiel_standort.json --preview 12 -o f.png  # Einzelbild prüfen
```

Voraussetzungen: Python 3 mit Pillow und numpy sowie `ffmpeg`.

## Eigenes Video zu einem Song

1. **Audio** (MP3/WAV) neben die JSON-Datei legen und mit `"audio": "song.mp3"` eintragen. Mit `"audio_offset": 30` startet das Video bei Sekunde 30 des Songs.
2. **Textzeilen mit Zeitstempeln** eintragen, entweder von Hand in der JSON-Datei oder aus einer `.lrc`-Datei:
   ```bash
   python3 lyricvid.py from-lrc song.lrc --artist "Künstler" --title "Titel" --audio song.mp3
   ```
   Dabei werden Farbthema und Karte automatisch nach Stichwörtern gewählt, zum Beispiel „Geld“ → Kontostand oder „fahr“ → Route.
3. Schlüsselwörter mit `*…*` markieren und die Karten nach Wunsch anpassen. Danach rendern.

## Szene (Eintrag in `scenes`)

```json
{"start": 2.6, "end": 5.2, "label": "Karten · Standort",
 "text": "Schick mir dein'n *Standort*, ich bin gleich da",
 "theme": "nacht-blau",
 "card": {"type": "location", "place": "Frankfurt", "status": "Live"}}
```

- `end` ist optional. Ohne `end` läuft die Szene bis zum Start der nächsten.
- `word_times` ist optional: eine Liste mit einer Startzeit pro Wort, für exaktes Timing auf die Silbe.
- `"card": {"type": "none"}` blendet die Karte aus.

**Farbthemen:** `nacht-gold`, `nacht-gruen`, `nacht-rot`, `nacht-blau`, `nacht-lila`, `hell-rosa`, `hell-grau`, `hell-blau`

**Karten:**

| type | Felder |
|---|---|
| `wallet` | `title`, `from`, `to`, `currency`, `note` |
| `stock` | `name`, `from`, `to` |
| `location` | `place`, `status`, `note` |
| `route` | `from`, `to`, `eta`, `status` |
| `search` | `query`, `results` (Liste), `count` |
| `message` | `from`, `messages` (`[["in","…"],["out","…"]]`) |
| `delivery` | `item`, `sub`, `status_from`, `status_to`, `eta` |
| `toggles` | `title`, `items` (`[["Label", true/false], …]`) |
| `compare` | `title`, `rows` (`[["Label", Prozent], …]`) |

Globale Felder: `title`, `artist`, `handle` (Wasserzeichen), `intro_label`, `outro_label`, `intro_theme`, `outro_theme`, `outro_duration`, `demo_beat` (erzeugt einen einfachen Beat, wenn kein Audio angegeben ist), `bpm`.

Hinweis: Verwende nur Audio und Liedtexte, an denen du die Rechte hast oder für die eine Nutzung erlaubt ist.
