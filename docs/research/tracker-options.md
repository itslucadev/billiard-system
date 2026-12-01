# Tracker-Optionen für Billard

Recherche zu #10 (Karte #6). Stand: 2026-12-01.

Frage: Welcher Tracker passt am besten zu unserem Material? Verglichen werden SORT (heute im Repo), ByteTrack, OC-SORT, BoT-SORT, Deep OC-SORT, C-BIoU und eine Zuordnung allein über die Kugelnummer. Dazu: braucht die Kontakterkennung einen Tracker mit Bewegungsmodell oder sind rohe Erkennungen besser?

## Kurzfassung

- **Empfehlung: kein Wechsel auf einen generischen MOT-Tracker.** Alle untersuchten Tracker sind für viele gleich aussehende Objekte mit unbekannter Anzahl gebaut (Fußgänger, Tänzer, Spieler). Billard ist ein geschlossenes Set: 16 Objekte, jedes genau einmal, und der Detektor liefert die Identität (Nummer) gleich mit. Das ist die stärkste Information, die wir haben, und kein Standard-Tracker nutzt sie.
- **Ziel-Design: nummernbasierte Zuordnung mit Positions-Gate** ("identity-first"): pro Frame eine Hungarian-Zuordnung Erkennungen -> 16 Kugel-IDs, Kosten = Klassenevidenz + Distanz zur letzten bekannten Position. Bewegungsmodell nur als Hilfe für die Distanz, nicht als Quelle der Identität.
- **IoU-basierte Kosten sind für unser Material ungeeignet** (ByteTrack, BoT-SORT, OC-SORT im Default): bei ~1 Kugeldurchmesser pro Frame und plötzlichem Anstoß ist die IoU zwischen Vorhersage und Erkennung oft 0. Unser SORT nutzt schon Zentrumsdistanz, das ist richtig.
- **Für die Kontakterkennung rohe Erkennungen (mit ID) verwenden, nicht den Kalman-Zustand.** Ein Constant-Velocity-Kalman glättet genau die Knicke weg, die #13 erkennen will. Wichtig: `SortTrackingStrategy` gibt heute den Kalman-Zustand aus, nicht die Erkennung.
- **Entscheidung am Material treffen**, wie ADR 0004 auf `origin/codex/benchmark-harness-core` es verlangt: SORT (heute) vs. nummernbasiert vs. OC-SORT mit Distanz-Kosten auf denselben Clips.

## Ausgangslage im Repo

`strategies/tracking/sort_strategy.py`, konfiguriert in `main.py:141-155`:

- Kalman-Zustand nach SORT-Original: Zentrum, Fläche, Seitenverhältnis + Geschwindigkeiten (7 Dimensionen). Fläche und Seitenverhältnis sind bei Draufsicht und gleich großen Kugeln konstant und bringen nichts.
- Kosten: 0,5 x normierte Zentrumsdistanz + 0,5 x (1 - IoU), Gate `max_match_distance=150` px (~3,4 Kugelradien).
- `min_hits=10` (Summe, nicht Serie), `max_age=30` (~0,5 s).
- ID = Kugelnummer aus konfidenzgewichteten Klassenstimmen (>= 60 % Anteil), wird bei Bestätigung einmal vergeben und nie geändert. Taucht eine Nummer neu auf, deren alter Track gerade fehlt, übernimmt der neue Track die Nummer (Versetzen per Hand). Sonst Fallback-ID ab 16.
- Ausgabe: `trk.get_state()`, also die Kalman-Schätzung, nicht die rohe Erkennung (`sort_strategy.py`, Schleife über `self.trackers` in `update`).
- Detektor (`strategies/ball_detection/yolo_strategy.py`): YOLO mit `conf=0.05`, danach klassenunabhängige NMS, dann Filter `min_confidence=0.15`. Pro Erkennung nur die Top-1-Klasse.

Das ist bereits ein Hybrid aus SORT und Nummernzuordnung. Die Nummer wird aber nur einmal gelesen; danach entscheidet nur die Position. Eine Klassenverwechslung beim Bestätigen (z.B. 14/15) bleibt für immer, und ein ID-Tausch durch Positions-Matching (zwei Kugeln kreuzen sich, Rack) wird nie durch die Nummer korrigiert.

## Die Kandidaten

### SORT (Bewley et al. 2016)

- Kalman-Filter mit konstanter Geschwindigkeit + Hungarian-Algorithmus auf IoU. 260 Hz Tracker-Update. [arXiv:1602.00763](https://arxiv.org/abs/1602.00763)
- Original-Defaults: `max_age=1`, `min_hits=3`, `iou_threshold=0.3`. [abewley/sort, sort.py](https://github.com/abewley/sort/blob/master/sort.py)
- Billard: Mit IoU-Kosten unbrauchbar bei schnellen Kugeln (siehe unten), mit Distanz-Kosten (unser Stand) brauchbar. Keine Mechanik für Verdeckung außer Vorhersage über `max_age`.

### ByteTrack (Zhang et al. 2021, ECCV 2022)

- Kern: zweistufige Zuordnung. Erst Tracks gegen Erkennungen mit hoher Konfidenz, dann übrige Tracks gegen Erkennungen mit niedriger Konfidenz, um verdeckte Objekte zu halten. [arXiv:2110.06864](https://arxiv.org/abs/2110.06864)
- Kosten sind IoU (`matching.iou_distance`, optional mit Score fusioniert), Schwelle `match_thresh` (Default 0.8), zweite Stufe mit IoU-Schwelle 0.5, Low-Score ab 0.1. Verlorene Tracks leben `track_buffer` Frames. [ifzhang/ByteTrack, byte_tracker.py](https://github.com/ifzhang/ByteTrack/blob/main/yolox/tracker/byte_tracker.py)
- Ultralytics-Defaults: `track_high_thresh 0.25`, `track_low_thresh 0.1`, `track_buffer 30`, `match_thresh 0.8`. [ultralytics bytetrack.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/bytetrack.yaml)
- Billard: Die Low-Score-Idee passt gut zu teilverdeckten Kugeln (Hand/Queue) und zum Rack. Das setzt voraus, dass wir Erkennungen unter 0.15 an den Tracker geben (heute weggefiltert). Die IoU-Kosten passen schlecht. Klasse wird bei der Zuordnung ignoriert.

### OC-SORT (Cao et al. 2022, CVPR 2023)

- Adressiert genau zwei Schwächen von SORT: Fehlerakkumulation des Kalman während Verdeckung und nichtlineare Bewegung. Observation-centric Re-Update (ORU) baut nach einer Verdeckung eine virtuelle Bahn aus Beobachtungen und korrigiert den Filter; Observation-Centric Momentum (OCM) nutzt die Bewegungsrichtung aus Beobachtungen in den Kosten. 700+ FPS auf einer CPU. [arXiv:2203.14360](https://arxiv.org/abs/2203.14360)
- Code: `OCSort(det_thresh, max_age=30, min_hits=3, iou_threshold=0.3, delta_t=3, asso_func="iou", inertia=0.2, use_byte=False)`; `asso_func` erlaubt `iou`, `giou`, `ciou`, `diou`, `ct_dist`; `use_byte` schaltet die ByteTrack-Zweitstufe zu. [noahcao/OC_SORT, ocsort.py](https://github.com/noahcao/OC_SORT/blob/master/trackers/ocsort_tracker/ocsort.py)
- Billard: Inhaltlich der passendste generische Tracker: Kugeln bewegen sich stückweise linear mit abrupten Knicken (Kontakte, Banden), und ORU hilft nach Verdeckung durch die Hand. Mit `asso_func="ct_dist"` oder `giou` ist das IoU-Problem entschärft. Nutzt die Klasse nicht.

### BoT-SORT (Aharon et al. 2022)

- ByteTrack plus Kamera-Bewegungskompensation (GMC), genauerer Kalman-Zustand (Breite/Höhe statt Fläche/Verhältnis) und optional ReID-Merkmale. [arXiv:2206.14651](https://arxiv.org/abs/2206.14651), [NirAharon/BoT-SORT](https://github.com/NirAharon/BoT-SORT/blob/main/tracker/bot_sort.py)
- Ultralytics-Default ist `gmc_method: sparseOptFlow` und `with_reid: False`. [ultralytics botsort.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/trackers/botsort.yaml)
- Billard: Kamera ist fest, Bild ist entzerrt. GMC kostet nur Rechenzeit (Optical Flow auf 4K) und muss auf `none`. ReID ist bei uns redundant: das "Aussehen" einer Kugel ist ihre Nummer, und die klassifiziert YOLO schon. Bleibt ByteTrack mit anderem Kalman-Zustand, also kein Mehrwert gegenüber ByteTrack/OC-SORT.

### Deep OC-SORT (Maggiolino et al. 2023)

- OC-SORT plus adaptiv gewichtete Appearance-Merkmale (ReID-Netz). [arXiv:2302.11813](https://arxiv.org/abs/2302.11813)
- Billard: Zusätzliches Netz pro Erkennung auf dem Mac, für eine Information, die der Detektor als Klasse schon liefert. Nicht empfohlen.

### C-BIoU (Yang et al. 2022, WACV 2023)

- Für Objekte mit irregulärer Bewegung und ununterscheidbarem Aussehen: Boxen werden vor der IoU um einen Puffer vergrößert, damit nicht überlappende Erkennung und Track in aufeinanderfolgenden Frames trotzdem matchen; kaskadiert (erst kleiner, dann großer Puffer). [arXiv:2211.14317](https://arxiv.org/abs/2211.14317)
- Billard: Bestätigt das Kernproblem (IoU = 0 bei schneller Bewegung) aus der Literatur. Die Kaskade "erst eng, dann weit" ist eine gute Idee für unser Gate (eng für ruhende Kugeln, weit für fahrende). Inhaltlich deckt Zentrumsdistanz mit Gate dasselbe ab.

### MOLT (Rodriguez-Lozano et al. 2023), billardspezifisch

- Tracker mit Populationen lokaler Tracker pro Kugel, Farb-Histogramm-Ähnlichkeit plus Distanz, für niedrige Auflösung/Bildrate und Bewegungsunschärfe; getestet auf Blackball, Karambol, Snooker. Initialisierung einmal pro Stoß aus bekannten Startpositionen. [Applied Intelligence, doi:10.1007/s10489-023-04542-3](https://doi.org/10.1007/s10489-023-04542-3)
- Billard: Relevante Bestätigung, dass Identität pro Kugel (Farbe) + lokale Suche funktioniert. Für uns nicht direkt nötig: 60 fps und 4K sind besser als deren Annahme, und YOLO-Klassen ersetzen das Histogramm.

### Zuordnung allein über die Kugelnummer

- Idee: Jede Nummer existiert einmal, YOLO liefert die Klasse; ID = Klasse, fertig. Kein Bewegungsmodell.
- Stärken: Versetzen per Hand ist trivial (Kugel taucht woanders mit derselben Nummer auf). Keine ID-Tausche durch kreuzende Bahnen oder im Rack, solange die Klasse stimmt. Kein Zustand, keine Parameter.
- Schwächen: Jede Klassenverwechslung wird sofort ein ID-Fehler (14/15, 7/15, bei Bewegungsunschärfe auch Volle/Halbe). Zwei Erkennungen mit derselben Klasse in einem Frame sind nicht auflösbar. Bei Verdeckung gibt es keine Position. Die Klasse kommt heute nur als Top-1 nach NMS an, also ohne Wahrscheinlichkeiten für die Alternativen.
- Fazit: Allein zu fragil, aber als **Hauptsignal** mit Positions-Gate und zeitlicher Glättung der Klassenevidenz die stärkste Option (siehe Empfehlung).

## Billard-Besonderheiten gegen die Kandidaten

| Besonderheit | SORT (heute) | ByteTrack | OC-SORT | BoT-SORT | Nur Nummer | Nummer + Gate (Empfehlung) |
| --- | --- | --- | --- | --- | --- | --- |
| Schnell, ~1 Durchmesser/Frame | ok (Distanz-Kosten) | schwach (IoU) | ok mit `ct_dist`/`giou` | schwach (IoU) | ok | ok |
| Anstoß aus dem Stand (v springt von 0) | Vorhersage liegt 1 Frame daneben, Gate 150 px fängt das | IoU 0, Track geht verloren | wie SORT, ORU hilft danach | wie ByteTrack | ok | ok |
| Verdeckung Hand/Queue | Vorhersage bis 30 Frames | Low-Score-Stufe hilft | ORU, beste Erholung | wie ByteTrack | keine Position während Verdeckung | letzte Position halten, Nummer bei Wiederkehr |
| Versetzen per Hand | Sonderregel beim Bestätigen | neue ID | neue ID | neue ID | trivial | trivial |
| Rack dicht | Distanz mehrdeutig, aber Kugeln ruhen | IoU zwischen Nachbarn hoch, Verwechslung möglich | wie ByteTrack | wie ByteTrack | gut, wenn Klassen stimmen | gut |
| Klassenverwechslung 14/15 | einmalige Abstimmung, Fehler bleibt | Klasse egal | Klasse egal | Klasse egal | direkter ID-Fehler | Distanz + Mehrheit über Zeit korrigiert |
| Echtzeit Mac | trivial | trivial | trivial | GMC teuer, ReID teuer | trivial | trivial |

Zur IoU-Zeile: Für zwei gleich große quadratische Boxen der Kantenlänge D mit Versatz d entlang einer Achse ist IoU = (D - d) / (D + d). Bei d = D ist sie 0. ByteTracks Default `match_thresh 0.8` (Kosten 1 - IoU <= 0.8, also IoU >= 0.2) verlangt d <= 2/3 D. Im ersten Frame nach dem Anstoß sagt ein CV-Kalman v = 0 voraus, der Fehler ist die volle Verschiebung (~1 D). Rechnung aus den zitierten Kostenfunktionen abgeleitet, nicht aus einem Paper.

Benchmarks aus der Roboflow-`trackers`-Bibliothek (gleiche Detektionen, nur der Tracker wechselt) zeigen, dass der Abstand zwischen SORT, ByteTrack und OC-SORT auf Sport-Daten klein ist: HOTA SportsMOT 70.9 / 73.0 / 71.7, SoccerNet 81.6 / 84.0 / 78.4. [roboflow/trackers README](https://github.com/roboflow/trackers). SportsMOT nennt als Kernproblem schnelle, variable Bewegung bei ähnlichem Aussehen, also Zuordnung. [arXiv:2304.05170](https://arxiv.org/abs/2304.05170). Folgerung (Inferenz): Der Wechsel des generischen Trackers verschiebt wenig; der Hebel liegt in Domänenwissen (Nummer, feste Anzahl, Tischgeometrie).

## Empfehlung

Nummer + Positions-Gate als eigene `TrackingStrategy`:

1. Zustand pro Kugel 0-15: letzte bestätigte Position, Zeitpunkt, Geschwindigkeit aus den letzten rohen Erkennungen, laufende Klassenevidenz (z.B. exponentiell gewichtete Stimmen).
2. Pro Frame Hungarian Erkennungen x 16 Kugeln (+ Spalte "unbekannt"). Kosten = a x (-log Klassenevidenz der Erkennung für diese Nummer) + b x Distanz zur vorhergesagten Position, mit Gate. Das Gate gilt für Kugeln, die bis eben sichtbar waren; für eine Kugel, die länger fehlt (versetzt, verdeckt), zählt nur die Klasse.
3. Eindeutigkeit kommt aus der Zuordnung selbst (jede Nummer höchstens einmal), Duplikate fallen auf "unbekannt".
4. Klassenevidenz verbessern: statt nur Top-1 die Alternativen nutzen. YOLO läuft schon mit `conf=0.05`; die von der klassenunabhängigen NMS verworfenen Boxen am selben Ort tragen andere Klassen mit Score. Alternativ die Klassenwahrscheinlichkeiten aus dem Rohausgang des Modells lesen (prüfen, ob der CoreML-Export sie liefert).
5. Unsicherheit ausweisen statt raten (passt zu ADR 0007 auf `origin/codex/benchmark-harness-core`): wenn Klassen- und Positionsevidenz widersprechen, ID als vorläufig markieren.
6. Bewegungsmodell minimal: Position + Geschwindigkeit aus Rohbeobachtungen (OC-SORT-Idee: Beobachtung vor Schätzung), keine Fläche/Seitenverhältnis.

Falls das Experiment zeigt, dass die Klassen zu unzuverlässig sind: OC-SORT mit `asso_func="ct_dist"` und `use_byte=True`, Nummer weiter als Abstimmung darüber (wie heute). ByteTrack und BoT-SORT nur mit Distanz-Kosten, BoT-SORT nur ohne GMC/ReID; dann ist es aber kein BoT-SORT mehr.

## Kontakterkennung: Bewegungsmodell oder rohe Erkennungen?

- Rohe Erkennungen. Ein CV-Kalman behandelt einen Knick als Messrauschen und gleicht ihn über mehrere Frames aus; das verschmiert Zeitpunkt und Winkel genau dort, wo #13 messen will. OC-SORT beschreibt dieselbe Schwäche für Verdeckung (linearer Schätzwert, Fehlerakkumulation) und setzt deshalb auf Beobachtungen. [arXiv:2203.14360](https://arxiv.org/abs/2203.14360)
- Der Tracker wird trotzdem gebraucht, aber nur für die **Identität** der Rohpunkte.
- Nützlich vom Kalman ist das Residuum (Innovation): ein Sprung zwischen Vorhersage und Messung ist selbst ein Kontaktkandidat. Das ist billig mitzuloggen.
- Die Kontakterkennung darf einige Frames verzögert sein. Damit ist stückweise lineare Anpassung auf Rohpunkten (oder ein Glätter mit Blick nach vorn) möglich, was ein Online-Filter nicht kann.
- Konsequenz für den Code: `SortTrackingStrategy` sollte die rohe Erkennung (mit Track-ID) ausgeben, nicht `get_state()`; die geglättete Position höchstens zusätzlich.

## Was am Material getestet werden soll

Gleiche Clips, gleiche Detektionen (einmal YOLO laufen lassen, Ausgaben cachen), nur der Tracker wechselt.

Clips (je 1-3, kurz):
- Anstoß ins volle Rack (dichtes Rack, plötzliche hohe Geschwindigkeit, viele Kontakte).
- Harter Einzelstoß mit Bandenkontakt (maximale px/Frame).
- Hand/Queue verdeckt eine Kugel mehrere Frames.
- Kugel per Hand versetzt (Weiße nach Foul / Ballinhand).
- Szene mit bekannter 14/15-Verwechslung.

Varianten:
- A: SORT heute (`main.py`-Parameter).
- B: A, aber Ausgabe rohe Erkennung statt Kalman-Zustand (nur für Kontaktgenauigkeit).
- C: Nummer + Gate (Prototyp wie oben).
- D: OC-SORT, `asso_func="ct_dist"`, `use_byte=True`, Detektionen ab 0.05 statt 0.15, Nummer per Abstimmung.
- Optional E: Nur Nummer, ohne Position (untere Schranke, zeigt wie gut die Klassen allein sind).

Messgrößen:
- Frames mit falscher Nummer an einer Kugel und Anzahl ID-Wechsel (Ground Truth für wenige Clips von Hand, Nummer pro Kugel und Frame).
- Frames, in denen eine sichtbare Kugel keine ID hat (Lücken nach Anstoß, nach Verdeckung).
- Zeit bis zur richtigen ID nach Versetzen.
- Kontaktzeitpunkt-Fehler in Frames (rohe Punkte vs. Kalman-Zustand) gegen von Hand markierte Kontakte.
- Laufzeit pro Frame des Trackers (sollte gegen den Detektor vernachlässigbar sein).
- Wie oft ist die Top-1-Klasse falsch, und wie oft steckt die richtige in den NMS-Alternativen? Das entscheidet über Variante C.

Wenn die Benchmark-Harness von `origin/codex/benchmark-harness-core` (ADR 0004) nutzbar ist, die Varianten dort einhängen statt eigenes Skript.

## Lücken

- Keine Primärquelle gefunden, die einen generischen MOT-Tracker auf Billard mit 60 fps / 4K evaluiert. Die Bewertung der IoU-Probleme ist aus den Kostenfunktionen abgeleitet, nicht gemessen.
- Nicht geprüft, ob der CoreML-Export die Klassenwahrscheinlichkeiten pro Box liefert.
- Klassenfehlerraten unseres Detektors sind nicht bekannt; die Empfehlung C hängt daran.
