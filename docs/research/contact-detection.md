# Wie erkennen Billard-Systeme Kontakte, Banden und Taschen?

Recherche zu #11 (Karte #6). Stand 2026-12-01.

Frage: Wie leiten bestehende Systeme aus Video Kugel-Kugel-Kontakte, Bandenkontakte (welche Bande), eingelochte Kugeln (welche Tasche), Anfang/Ende eines Stoßes und den Queue-Treffer ab? Schwerpunkt: Kontakte zwischen zwei Frames, dünne Kontakte, knappe Fehlschüsse. Rahmen: Draufsicht, 60 fps, entzerrt, Auswertung nach dem Stoß mit ganzer Bahn erlaubt.

Legende: **[Q]** = in der Quelle belegt, **[I]** = eigene Schlussfolgerung.

## 1. Kurzfassung

- Kein gefundenes System erkennt Kontakte primär über "Tempo-Änderung zwischen zwei Frames". Die belastbaren Verfahren arbeiten auf der **Bahn als Ganzes**: Knick- bzw. Richtungswechsel in der Rohbahn, gemeinsam mit räumlicher Nähe (Abstand ≈ 1 Kugeldurchmesser) und Geometrie (Bande, Tasche). [Q: phnam05, Gabdulkhakova 2014]
- Für Kontakte zwischen Frames ist das Standardwerkzeug **kontinuierliche Kollisionsprüfung**: Bahnsegmente analytisch auf minimalen Abstand bzw. Zeitpunkt `|p1(t) - p2(t)| = 2R` prüfen, statt nur Frame-Positionen zu vergleichen. Physik-Simulatoren machen genau das, weil diskrete Zeitschritte Kontaktzeit und -existenz verfälschen. [Q: Kiefl/pooltool, Leckie & Greenspan]
- Physik zwischen Ereignissen ist einfach: Rutschen = Parabelstück, Rollen = Gerade mit konstanter Verzögerung. Damit lassen sich Segmente zwischen Ereignissen robust fitten und Ereigniszeitpunkte als Schnitt zweier Fits bestimmen (Subframe). [Q: Jia/Mason/Erdmann; I: Anwendung]
- Taschen: überall "Kugel verschwindet in Taschennähe", oft mit Wartezeit ob sie zurückkommt. [Q: Denman 2003 via Gabdulkhakova, Legg 2011 Abstract, phnam05]
- Stoßanfang/-ende: Anfang = erste Kugel geht aus Ruhe in Bewegung, Ende = alle Kugeln ruhen. Das deckt sich mit dem heutigen Code und ist unstrittig. [Q: phnam05, pymak]
- Queue-Treffer per Video wird kaum direkt erkannt; man nimmt "erste Bewegung der Spielkugel" als Proxy. Kommerzielle Systeme mit echtem Stoßsignal nutzen Sensoren im Queue bzw. in den Taschen. [Q: CN122449990A, Dalton 2009 Abstract]
- Gelernte End-to-End-Modelle (Attention-Pool, Billiards-Analytics-Datensätze) klassifizieren Spielzustände (Ball gelocht, Foul, Sieg), nicht einzelne Kontakte mit Zeitpunkt. Für unsere Ereignisliste nicht direkt nutzbar. [Q: MDPI 2025, arXiv 2407.19686]
- Dokumentierte Genauigkeit des besten offenen Trackers (phnam05, synthetisch, Kamera hinter der Bande): Banden 22/23, Kugel-Kugel 5/6 mit 2 Fehlalarmen. Kollisionen sind auch dort das schwächste Ereignis. [Q]

## 2. Verfahren nach Ereignis

### 2.1 Kugel-Kugel-Kontakt

| Verfahren | Wer | Kern | Stärken / Schwächen |
|---|---|---|---|
| Gemeinsamer Knick + Nähe | phnam05/billiard-ball-tracking | "two paths turning a corner together, a ball's width apart" | Robust gegen Rauschen, da Richtungswechsel über mehrere Frames gemessen. Dünner Kontakt erzeugt beim Stoßball kaum Knick, aber die getroffene Kugel startet aus Ruhe. [Q/I] |
| Vorbeiflug innerhalb eines Frames | phnam05 | "two balls passing within 1.25 diameters during a frame while closing" | Fängt Kontakte zwischen Frames. Schwelle 1.25 D ist großzügig, erzeugt Fehlalarme bei knappen Fehlschüssen (dort 2 bzw. 5 falsche). [Q] |
| Ruhende Kugel beginnt sich zu bewegen, während eine andere nahe ist | Legg et al. 2011 (Snooker-Storyboards) | "a collision is detected where a ball starts moving, subject to another ball moving close to this" | Sehr robust für die erste Berührung einer ruhenden Kugel, auch bei dünnem Kontakt. Versagt bei Kontakt zweier bewegter Kugeln. [Q: Abstract] |
| Route-Maske vorhersagen | Gabdulkhakova et al. 2014 (Snooker) | Vorhergesagte Bahn als Korridor (Radius + delta), Schnitt mit Kugelmasken ergibt "es wird Kollision geben", Zeitfenster wird vorhergesagt | Nützlich zum Vorhersagen, Kontakt-Bestätigung bleibt heuristisch. [Q] |
| Abstandsreihenfolge nach dem Stoß | Patent CN122449990A (Foul "falsche Kugel zuerst") | Pixelabstand Spielkugel zu Objekt-/Nicht-Objektkugel im Zeitfenster nach dem Stoß; welche zuerst unter "nearest contact distance" fällt | Einfach, für "erste Kugel" ausreichend. Kein Subframe, Schwellen-abhängig. [Q] |
| Analytische Kollisionszeit | Leckie & Greenspan 2006, pooltool | Abstand zweier Kugeln als Polynom in t (Quartik bei Reibung), Wurzel = Kontaktzeitpunkt | Exakter Zeitpunkt, kein Tunneln. Ist Simulation, nicht Erkennung, aber auf gefittete Segmente übertragbar. [Q/I] |

### 2.2 Bandenkontakt

- **Richtungsumkehr der Normalkomponente nahe der Bande**: "motion toward a rail turning into motion away, within reach of it and with no other ball nearby" (phnam05). Welche Bande ergibt sich aus der Normalen. [Q]
- **Distanzschwelle**: pymak (Dreiband, MATLAB) zählt Frames mit Spielkugel < 9 px von einer Bande, nimmt je Lauf den ersten Frame, jede Bande einzeln. Einfach, aber fehleranfällig bei langsamem Entlangrollen. [Q]
- **Spiegelungsmodell**: Gabdulkhakova sagt Bahn bis Bandenschnittpunkt vorher und spiegelt; weisen darauf hin, dass Effet den Abprallwinkel von der idealen Reflexion abweichen lässt. [Q]
- [I] Auf der Draufsicht ist die Bande eine bekannte Gerade. Schnitt "einlaufendes Segment" und "auslaufendes Segment" liegt hinter der Bandennase um R: das liefert Zeitpunkt und Ort auch wenn der Aufprall zwischen Frames liegt.

### 2.3 Eingelochte Kugel / Tasche

- Snooker-Broadcast (Denman et al. 2003): Histogramm-Analyse der Taschenregionen. [Q: zitiert in Gabdulkhakova]
- Legg et al. 2011: "a pot is detected where a ball disappears from the table, subject to being close to a pocket". [Q: Abstract]
- phnam05: "Pots wait to see whether the ball comes back"; eine Kugel, die in den Taschenbacken verloren geht, behält ihre ID wenn sie wiederkommt. Schwarze Kugel in den Backen ist unsichtbar. [Q]
- jakubbiniu (9-Ball): lokale Maskenanalyse an der Tasche. [Q]
- Kommerziell mit Hardware: CN122449990A nutzt Taschensensoren als "goal signal". [Q]
- [I] Welche Tasche: letzte sichtbare Position + Richtung extrapolieren, nächste Tasche. Bei 60 fps reicht das praktisch immer.

### 2.4 Anfang und Ende des Stoßes, Queue-Treffer

- phnam05: "A shot opens when a ball goes from rest to struck and closes once every ball has settled." [Q]
- pymak: erste Bewegung = erster Frame mit > 9 px Abstand zur Startposition; Reihenfolge der Bewegungsstarts per `sortrows`. [Q]
- CN122449990A: Stoßsignal kommt aus einem Queue-Gerät (Sensor), Zeitfenster bis zum nächsten Stoß oder Timeout. [Q]
- Dalton et al. 2009: Draufsicht-Kamera plus Queue mit 3-Achsen-Beschleunigungssensor. [Q: Snippet]
- [I] Für uns: Stoßbeginn rückwärts aus der Bahn der Spielkugel bestimmen (erste Position, ab der sie die Ruheposition verlässt; Startpunkt des ersten Segment-Fits). Queue-Treffer selbst nur als "Spielkugel startet" modellieren; Doppelberührung ist aus Video kaum zuverlässig.

### 2.5 Gelernte Modelle

- TCGA-Pool / Attention-Pool (MDPI Computers 2025): Video-Klassifikation für "clear shot", Sieg, Anzahl gelochter Kugeln. Genauigkeiten 75-85 %, keine Kontakt-Zeitpunkte. [Q]
- Billiards Sports Analytics (arXiv 2407.19686): Datensätze mit Labels wie Reihenfolge gelochter Kugeln, Foultyp, Banden-Features pro Kugel/Tasche; Modelle auf Layouts, nicht auf Kontakt-Events. [Q]
- CueSportAi (kommerziell, Snooker): Overhead Global-Shutter-Kamera, 50 fps, lokaler Mini-PC, erkennt Pots und Fouls ("hitting the wrong ball first"). Verfahren nicht veröffentlicht. [Q]
- DrillRoom (kommerziell, iOS): erkennt Ballbewegung, Pocketing, Ergebnis aus Handy-Video, Verfahren nicht veröffentlicht. [Q]
- [I] Für unsere Datenmenge (16 Übungsvideos + einige lange Videos) ist ein gelernter Kontakt-Detektor nicht trainierbar; höchstens als späterer Klassifikator auf Bahn-Features.

## 3. Warum der heutige Ansatz schlecht funktioniert

Bezug: `modules/episode_manager.py`, `config.py`, `modules/motion_manager.py`.

- Kontakt wird nur angenommen, wenn **beide** Kugeln zwischen zwei aufeinanderfolgenden Frames eine Geschwindigkeitsänderung > `VELOCITY_CHANGE_THRESHOLD` zeigen. Bei dünnem Kontakt ändert sich die Spielkugel kaum; Rauschen der Frame-Differenz-Geschwindigkeit (`_compute_velocity` = dx/dt) liegt bei 60 fps in derselben Größenordnung. [I]
- Ein Kontakt, der kurz vor Frame k liegt, zeigt sich in der Geschwindigkeit oft erst über k..k+2; ein einzelnes Frame-Paar sieht nur einen Teil. phnam05 schreibt dazu ausdrücklich, Ereignisse kommen aus der Rohbahn und nicht aus dem Kalman-Filter, "which turns a corner over two or three frames". [Q/I]
- `BALL_COLLISION_DISTANCE = 60.0` bei `BALL_RADIUS = 45.0`: Gefordert wird ein Mittelpunktsabstand < 60 px, ein Kontakt passiert aber bei 2R = 90 px. Falls `BALL_RADIUS` stimmt, werden dünne Kontakte (Abstand nahe 2R) systematisch verworfen. Prüfen, welche Kugelgröße in px real ist. [I]
- `_min_distance_between_trajectories` extrapoliert nur ein Frame linear mit der Geschwindigkeit vor dem Kontakt; das ist der richtige Gedanke (kontinuierliche Prüfung), aber auf einem verrauschten Einzel-Frame-Vektor. [I]

## 4. Empfohlener Ansatz für 60 fps Draufsicht (Offline nach dem Stoß)

[I] Ableitung aus den Quellen, nicht selbst gemessen.

1. **Bahn segmentieren**: Pro Kugel Rohpositionen des Stoßes in Segmente zerlegen (Knickpunkte), z. B. rekursives Split-and-Merge oder Change-Point auf Richtung; je Segment Fit Gerade bzw. Parabel (Jia). Glatter als Frame-Differenzen.
2. **Ereigniskandidaten** an Segmentgrenzen: Zeitpunkt = Schnitt der beiden Fits (Subframe).
3. **Kandidat erklären** durch Geometrie: Bande (Schnitt liegt bei R vor einer Bande, Normalkomponente kehrt um), andere Kugel (zur Kandidatenzeit Abstand ≈ 2R zur anderen Kugel, die gleichzeitig startet oder knickt), sonst Rauschen/Effet-Kurve.
4. **Kugel-Kugel ohne Knick der Spielkugel** (dünn): getroffene Kugel startet aus Ruhe → rückwärts ihren Startzeitpunkt schätzen und prüfen, ob eine andere Kugel zu diesem Zeitpunkt auf ≈ 2R heranreicht (kontinuierlich zwischen Frames, analytisch auf den Fits).
5. **Knapper Fehlschuss**: Minimalabstand der Fits < 2R ± Toleranz *und* keine Reaktion (kein Start, kein Knick) → kein Kontakt. Die Reaktion ist das Entscheidungskriterium, nicht der Abstand allein.
6. **Tasche**: Kugel verschwindet, letzte Position + Richtung zeigen in Taschenradius, nach Stoßende nicht wieder aufgetaucht.
7. Optional später: Konsistenz mit Physik (Impulsrichtung der getroffenen Kugel ≈ Verbindungslinie der Mittelpunkte im Kontakt) als Bestätigung und zur Unterscheidung echter dünner Kontakte von Fehlalarmen. [I, physikalisch Standard]

## 5. Was ein Prototyp testen sollte

- Auf `thin_fast_cut.mp4`, `near_miss.mp4`, `curve_shot.mp4` und 1-2 `long_form`-Videos: Recall/Präzision je Ereignisart gegen vom User bestätigte Ereignisliste.
- Reale Kugelgröße in px und Positionsrauschen in Ruhe messen; daraus Toleranz für "≈ 2R".
- Segment-Fit vs. Frame-Differenz: wie genau ist der Kontaktzeitpunkt (Frames) und wie viele Knicke erkennt jede Variante.
- Dünner Kontakt: wird er allein über "getroffene Kugel startet" + Rückrechnung gefunden?
- Knapper Fehlschuss: falsche Kontakte bei Minimalabstand knapp über 2R.
- Effet-Kurve (Parabel) darf nicht als Kontakt gelten.
- Banden: richtige Bande und kein Doppelzählen bei Ecken/Taschenbacken.
- Laufzeit: Auswertung < 1-2 s nach Ruhe.

## 6. Quellen

- phnam05/billiard-ball-tracking, README (Abschnitte "How it works", "Accuracy"): https://github.com/phnam05/billiard-ball-tracking
- pymak/Billiard-Project, README (MATLAB `GetTouchIdx`, `GetFirstMoveIdx`): https://github.com/pymak/Billiard-Project
- jakubbiniu/Billiard-Match-Analysis-System, README: https://github.com/jakubbiniu/Billiard-Match-Analysis-System
- A. Gabdulkhakova et al., "Video Analysis of a Snooker Footage Based on a Kinematic Model", SSPR 2014: https://www.prip.tuwien.ac.at/people/krw/more/papers/2014/SSPR/Gabdulkhakova2014a.pdf
- O. Denman, N. Rea, A. Kokaram, "Content-based analysis for video from snooker broadcasts", CVIU 2003: https://doi.org/10.1016/j.cviu.2003.06.005 (nur über Zitat bei Gabdulkhakova gelesen)
- P. Legg et al., "Hierarchical event selection for video storyboards with a case study on snooker video visualization", IEEE TVCG 2011: https://doi.org/10.1109/tvcg.2011.208 (nur Abstract)
- Y.-B. Jia, M. Mason, M. Erdmann, "Trajectory of a Billiard Ball and Recovery of Its Initial Velocities": https://faculty.sites.iastate.edu/jia/files/inline-files/billiard-analysis.pdf
- E. Kiefl, "The algorithmic theory behind pool/billiards simulation" (pooltool): https://ekiefl.github.io/2020/12/20/pooltool-alg/
- W. Leckie, M. Greenspan, "Pool Physics Simulation by Event Prediction 1/2", ICGA Journal 2005/2006: https://doi.org/10.3233/icg-2005-28403, https://journals.sagepub.com/doi/10.3233/ICG-2006-29103 (Inhalt über Greenspan 2008 und pooltool)
- M. Greenspan et al., "Toward a Competitive Pool-Playing Robot", IEEE Computer 2008: https://billiards.colostate.edu/physics_articles/Greenspan_IEEE_08_article.pdf
- Patent CN122449990A, "A method and device for recognizing and controlling continuous scoring of billiards": https://eureka.patsnap.com/patent/CN122449990A
- Dalton et al. 2009, instrumentierter Pooltisch (Kamera + Beschleunigungssensor-Queue): https://lorcancoyle.org/pdf/2009/Dalton2009Pool.pdf (nur Suchsnippet)
- TCGA-Pool / Attention-Pool, MDPI Computers 14(9):352, 2025: https://mdpi.com/2073-431X/14/9/352
- "Billiards Sports Analytics: Datasets and Tasks", arXiv 2407.19686: https://arxiv.org/pdf/2407.19686v1
- CueSportAi, Produktseite: https://cuesportai.com/ai-scoring.html
- DrillRoom FAQ/Features: http://drillroom.ai/faqs.html, https://drillroom.ai/features.html

## 7. Lücken

- EP3733251 (Billard-Scoring-Patent) und IEEE-Volltexte waren für den Abruf gesperrt.
- Kommerzielle Systeme (DrillRoom, CueSportAi) veröffentlichen ihr Verfahren nicht.
- Keine Quelle mit Messwerten speziell für dünne Kontakte oder knappe Fehlschüsse bei 60 fps Draufsicht gefunden; das muss der Prototyp liefern.
