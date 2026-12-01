# 0003 Stufen: live und nach jedem Bewegungsabschnitt

Status: entschieden ([#14](https://github.com/itslucadev/billiard-system/issues/14))

## Kontext

Heute läuft jedes Bild durch dieselben Stufen: Tracking → Movement (Tempo pro Kugel) → EpisodeTracking. Stoßbeginn und -ende werden live über Tempo-Schwellen entschieden, Ereignisse und Bewertung danach in einem Hintergrund-Thread; der Validator stoppt beim ersten Fehlschlag die ganze Verarbeitung. Entschieden ist bereits: Kugeln live, Ergebnis spätestens 1-2 s nach Ruhe, Ereignisse dürfen mit der ganzen Bahn ausgewertet werden ([#6](https://github.com/itslucadev/billiard-system/issues/6), [#11](https://github.com/itslucadev/billiard-system/issues/11)), Kontakte aus rohen Erkennungen ([#10](https://github.com/itslucadev/billiard-system/issues/10)).

## Entscheidung

Zwei Phasen. Video-Datei und Kamera laufen durch dieselben Stufen; eine Datei ist nur eine andere Quelle.

**Live (jedes Bild)**: Kugelerkennung → Tracking → Ruhe/Bewegung → Grenzen der Bewegungsabschnitte. Liefert der Anzeige pro Bild Positionen und IDs. Deutet nichts: keine Ereignisse, keine Bewertung, kein Stoß/Versetzen.

- Grenzen nach der Ruhe-Regel aus `reference/tools/rest.py`: Ruhe = jede Kugel bleibt 1 s innerhalb 3 px (Rauschen des Detektors plus Rand); Bewegung beginnt, wenn eine Kugel darüber hinaus läuft. Das Ende steht 1 s nach Ruhebeginn fest.
- Übergabe pro Bewegungsabschnitt: rohe Erkennungen mit Track-ID für jedes Bild, Anfangs- und Endstellung. Stellung = Median der rohen Erkennungen über die Ruhesekunde, ohne Kugeln im Taschenloch. Die Kalman-Schätzung dient nur der Zuordnung und der Anzeige.

**Nach jedem Bewegungsabschnitt** (in Reihenfolge, Warteschlange; live läuft weiter), drei Schritte:

| Schritt | Erhält | Liefert | Zustand |
|---|---|---|---|
| 1. Auswertung | Bewegungsabschnitt, Tischgeometrie (ADR 0002) | Teile (Stoß, Versetzen, gestört, unvollständig) mit bereinigten Bahnen und Ereignissen: **das Ereignisprotokoll** | keiner, kennt keine Übung |
| 2. Stoßbewertung | Ereignisse und Stellungen eines Stoßes, Bedingungen des Schritts (ADR 0001) | bestanden ja/nein mit Grund | keiner |
| 3. Übungsablauf | Teile und Ergebnisse in Reihenfolge, Aufbau | Versuch, aktueller Schritt, Versuchsergebnis (ADR 0001, Verlauf) | einziger mit Zustand über Stöße |

- Ein Bewegungsabschnitt kann mehrere Teile haben, z.B. Ball in Hand: Versetzen, dann Stoß ohne Ruhe dazwischen. Das Abtrennen hängt an [#16](https://github.com/itslucadev/billiard-system/issues/16).
- Endet das Video mitten in einem Abschnitt, wird er trotzdem ausgewertet und als unvollständig protokolliert, nicht bewertet.
- Die Anzeige erhält aus dieser Phase Ereignisse, Stoßergebnis und Versuchsstand; sie wartet nie auf die Auswertung.

## Verworfen

- **Alles pro Bild wie heute**: Kontakte aus Tempowechseln von Bild zu Bild sind bei dünnen Kontakten unsicher; Taschennetz und ID-Tausch erzeugen sofort falsche Ereignisse, die sich mit der ganzen Bahn bereinigen ließen. Das Ergebnis ist ohnehin erst nach Ruhe fällig.
- **Stoß/Versetzen live entscheiden**: braucht die ganze Bewegung (#16).
- **Auswertung und Bewertung in einem Schritt**: Schritte 1 und 2 lassen sich so getrennt am Referenzdatensatz messen (Ereignislisten bzw. `videos.json`), und das Ereignisprotokoll entsteht auch ohne Übung.

## Folgen

- Movement-Stufe und `MotionManager` entfallen in heutiger Form; `EpisodeManager` wird zur Auswertung (Schritt 1), `exercise_validator` zu Schritt 2 und 3.
- Speicherformat und Ort des Ereignisprotokolls sind offen (Karte #6, „Not yet specified“).
- Wie die Auswertung IDs korrigiert, hängt am Tracker-Vergleich ([#15](https://github.com/itslucadev/billiard-system/issues/15)).
