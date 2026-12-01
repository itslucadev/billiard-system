# Referenzdatensatz

Messlatte für alles zwischen Tracking und Übungsbewertung (Karte
[#6](https://github.com/itslucadev/billiard-system/issues/6), Ticket
[#7](https://github.com/itslucadev/billiard-system/issues/7)). Zwei Ebenen:

1. **Übungsergebnis** für alle 16 Übungsvideos: [`videos.json`](videos.json).
   Pro Video: Pfad, Übungsdatei, Tischfarbe/Leerbild, fps, erwartetes Ergebnis
   (`pass`/`fail`) mit Grund, Stöße, Abweichungen zur Übungsdatei.
2. **Ereignisliste** für ausgewählte Videos, vom User Ereignis für Ereignis
   bestätigt: [`events/`](events/). Eine Datei pro Video.

## Videos holen

Videos liegen auf dem NAS, nicht im Repo (`assets/` ist gitignored):

```bash
ssh nas 'cd /volume1/Billiard/assets && tar cf - --exclude=@eaDir "!exercises"' | tar xf - -C assets
```

## Ereignis-Schema (`events/*.json`)

Frames 0-basiert, wie `strategies.processing.read_frames` sie liefert.
Kugel-IDs: 0 = Weiße, sonst Kugelnummer. Banden und Taschen heißen wie in
[ADR 0002](../docs/adr/0002-taschen-und-banden.md), so wie man das Video sieht
(Kopfende links). Banden: `oben_links`, `oben_rechts`, `unten_links`,
`unten_rechts`, `kopf`, `fuss`; ein Treffer an der Backe zählt zur angrenzenden
Bande. Taschen: `oben_links`, `oben_mitte`, `oben_rechts`, `unten_links`,
`unten_mitte`, `unten_rechts`.

| `kind` | Felder | Frame bedeutet |
|---|---|---|
| `cue_strike` | `ball` | erstes Bild, in dem die Kugel sich bewegt hat |
| `ball_contact` | `balls` [stoßend, getroffen] | letztes Bild vor der Bewegung der getroffenen Kugel (Kontakt zwischen diesem und dem nächsten Bild) |
| `cushion` | `ball`, `bande` | Bild mit dem Umkehrpunkt der Normalkomponente |
| `pocket` | `ball`, `tasche` | erstes Bild, in dem die Kugel den Taschenrand nicht mehr überlappt (Abstand Mitte zu Rand > R, Mitte im Loch); überlappt sie bis zum Verschwinden (klappert im Maul): erstes Bild, in dem sie nicht mehr sichtbar ist |
| `rest` | | erstes Bild, ab dem sich keine Kugel mehr sichtbar bewegt |

`tolerance` (Frames) pro Ereignis: wie genau der Frame aus dem Video
bestimmbar ist. Ein Detektor gilt als richtig, wenn Art, Kugeln, Bande/Tasche
stimmen und der Frame innerhalb der Toleranz liegt.

## Werkzeuge (`tools/`)

Kandidaten vorschlagen und per Auge bestätigen. Aufruf aus dem Repo-Root:

```bash
V="assets/!exercises/0002/success_2.MP4"; E=assets/table_gray.png   # blau: assets/table.png
PYTHONPATH=. .venv/bin/python reference/tools/track.py "$V" $E /tmp/s2.json        # ~1 min
.venv/bin/python reference/tools/candidates.py /tmp/s2.json                          # Kandidatenliste
PYTHONPATH=. .venv/bin/python reference/tools/frames.py /tmp/s2.json /tmp/ev 682:0,8:1   # Bildstreifen f-2s..f+2s
PYTHONPATH=. .venv/bin/python reference/tools/paths.py /tmp/s2.json /tmp/shot1.jpg 660 1030  # Bahnen eines Stoßes
PYTHONPATH=. .venv/bin/python reference/tools/pockets.py $E /tmp/rim.jpg "$V" 767       # Taschenrand -> /tmp/rim.json
```

Taschenrand (`pockets.py`): dunkles Loch pro Tasche (Otsu-Schwelle um die
Tasche, Rillen entlang der Banden per Opening abgetrennt), Rand = Stück der
Lochkontur, das an Tuch grenzt. Gemessen auf dem Median von 25 Videobildern,
nicht auf dem Leerbild: das graue Leerbild liegt ~8 px neben den grauen Videos.
Ergebnis: [`pockets_zoom.jpg`](pockets_zoom.jpg) (oben grau, unten blau).

Erwartet für success_2 (Commit 1250166): Tracks `{0: [10, 1784], 8: [10, 780],
9: [10, 1472]}`, Kandidaten u.a. `666 start 0 cue_strike`, `683 start 8`,
`780 vanish 8 pocket_unten_rechts`, `1440 start 0`, `1447 start 9`,
`1472 vanish 9 pocket_oben_links`. Die Kandidaten sind Vorschläge, keine
Wahrheit: z.B. `262 start 0` ist ein Fehlalarm (Queue verdeckt die Kugel).
