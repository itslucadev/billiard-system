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
| `pocket` | `ball`, `tasche` | erstes Bild, in dem die ganze Kugel über der Taschenlinie liegt, also den Taschenrand (`pockets.py`) nicht mehr überlappt (Abstand Mitte zu Rand > R, Mitte im Loch). Entschieden erst nach dem Stoß (`rest`): gilt nur, wenn sie bis dahin nicht auf den Tisch zurückgekommen ist (Mitte bleibt im Loch oder Kugel unsichtbar) |
| `rest` | | erstes Bild, ab dem sich keine Kugel mehr sichtbar bewegt |

`tolerance` (Frames) pro Ereignis: wie genau der Frame aus dem Video
bestimmbar ist. Ein Detektor gilt als richtig, wenn Art, Kugeln, Bande/Tasche
stimmen und der Frame innerhalb der Toleranz liegt.

`confirmed` pro Ereignis: vom User bestätigt. Nur bestätigte Ereignisse sind
Wahrheit; `false` heißt Vorschlag. Eine Kugel, die an einer Bande entlangrollt,
ohne abzuprallen, ist kein `cushion`-Ereignis.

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

## Ruhe messen (`rest.py`)

Ruhe ist aus Standbildern nicht bestätigbar: Kugeln kriechen noch 1-2 px, so
viel wie das Rauschen des Detektors. Darum aus Messdaten:

- **Rauschen** (Rohdetektionen, Kugeln sicher still vor dem ersten Stoß,
  2540 mm / ~3200 px = 0,79 mm/px): Std 0,4-1,0 px (0,3-0,8 mm) pro Achse,
  max. Abweichung vom Median 3,0 px roh, 2,24 px (1,8 mm) nach Median über
  9 Frames. Positionen sind ganzzahlig, Sprünge um 1-2 px sind normal.
- **Regel**: Rohdetektionen pro Kugelklasse (nicht die Tracks, die tauschen
  IDs), Detektionen in Taschen verworfen (Mitte außerhalb der Spielfläche oder
  < 45 px von einer Taschenmitte), also zählen eingelochte Kugeln und Geister im
  Loch nicht. Median über 9 Frames. `still(f)`: jede Kugel mit mind. 10
  Positionen in [f, f+1 s) bleibt innerhalb **3 px (2,4 mm)** um ihren Median
  dort (Schwelle = Rauschmaximum 2,24 px plus Rand). Ruhe = erstes `still`-Bild
  nach Bewegung (> 20 px). Ergebnis schwankt bei 2,5-5 px Schwelle um nur
  ±3 Frames.
- **Clips** (`--clips`): pro Ruhe `rest_<frame>.mp4`, halbe Geschwindigkeit,
  f-2 s bis f+1,5 s, Draufsicht, Framenummer, Plot Geschwindigkeit (px/Frame)
  und Plot der Regelgröße (max. Abweichung in der nächsten Sekunde) mit
  3-px-Linie, Ruhe grün markiert.

```bash
E=assets/table_gray.png
PYTHONPATH=. .venv/bin/python reference/tools/track.py "assets/!exercises/0002/success_2.MP4" $E /tmp/s2.json
PYTHONPATH=. .venv/bin/python reference/tools/rest.py /tmp/s2.json --clips reference/events/0002_success_2
PYTHONPATH=. .venv/bin/python reference/tools/track.py assets/long_form/thin_fast_cut.mp4 assets/table.png /tmp/tfc.json
PYTHONPATH=. .venv/bin/python reference/tools/rest.py /tmp/tfc.json --clips reference/events/long_form_thin_fast_cut
```

Erwartet (Dumps von Commit 1e5fa96):

```
assets/!exercises/0002/success_2.MP4: 59.94 fps, window 60 frames, threshold 3.0 px (2.4 mm)
rest 1030  (Bewegung ab 665, max 1799 px weit)  0: 2.8 px  9: 1.0 px
rest 1693  (Bewegung ab 1440, max 1240 px weit)  0: 2.2 px
assets/long_form/thin_fast_cut.mp4: 59.94 fps, window 60 frames, threshold 3.0 px (2.4 mm)
rest 1255  (Bewegung ab 763, max 2457 px weit)  0: 2.0 px
```

"Bewegung ab" trifft genau die bestätigten `cue_strike`-Frames (665, 1440,
763). Zur Ruhe läuft die Weiße noch ~0,4 px/Frame, kommt aber nur noch
≤ 3 px weit; die Geschwindigkeit ist erst 0,25-0,45 s später bei 0. Toleranz darum 0,5 s (30 Frames).
