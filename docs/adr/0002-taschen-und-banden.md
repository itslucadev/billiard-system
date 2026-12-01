# 0002 Taschen und Banden aus der Tischgeometrie

Status: entschieden ([#12](https://github.com/itslucadev/billiard-system/issues/12))

## Kontext

Bedingungen wie `eingelocht` mit `tasche` und `kontakt` mit `bande:<name>` (ADR 0001) brauchen die Lage der Taschen und Banden. Eine Taschenerkennung fehlt. `Table` findet bereits die Bandennasen (`play_area`) und entzerrt das Bild darauf.

## Entscheidung

Taschen und Banden werden nicht erkannt und nicht eingemessen, sondern aus der Spielfläche abgeleitet: `play_area` wird linear auf 254 × 127 cm abgebildet, darauf liegen feste Maße in cm.

**Nasenlinien**: y = 0 (oben), y = 127 (unten), x = 0 (Kopf), x = 254 (Fuß).

**Banden** (gerades Stück der Nase):

| Bande | Linie | Bereich |
|---|---|---|
| `oben_links` | y = 0 | x 4,5 - 121,2 |
| `oben_rechts` | y = 0 | x 132,8 - 249,5 |
| `unten_links` | y = 127 | x 4,5 - 121,2 |
| `unten_rechts` | y = 127 | x 132,8 - 249,5 |
| `kopf` | x = 0 | y 4,5 - 122,5 |
| `fuss` | x = 254 | y 4,5 - 122,5 |

**Backen**: Die schrägen Enden am Taschenmaul gehören zur angrenzenden Bande. Ein Treffer an der Backe ist ein Bandenkontakt dieser Bande (so auch im Referenzdatensatz bestätigt). An der Ecktasche oben links etwa gehört die obere Backe zu `oben_links`, die linke zu `kopf`.

**Taschen**: Taschenpunkte (0, 0), (127, 0), (254, 0), (0, 127), (127, 127), (254, 127) für `oben_links` … `unten_rechts`. Verschwindet eine Kugel, gehört sie zur nächsten Tasche, wenn ihre letzte Position höchstens 15 cm vom Taschenpunkt liegt. Sonst verschwindet sie außerhalb einer Tasche (gestörter Stoß). Im Referenzdatensatz verschwinden die eingelochten Kugeln 1,6 cm (success_2, 8), 1,9 cm (success_2, 9) und 2,6 cm (thin_fast_cut, 1) vom Taschenpunkt; die 15 cm lassen Platz für Verdeckung durch die Hand.

**Herkunft der Maße**: Mit `reference/tools/pockets.py` auf beiden Tischen (blau `assets/table.png`, grau `assets/table_gray.png`) gemessen, wo die Taschenränder die Nasenlinien schneiden. Beide Tische liegen innerhalb von 0,5 cm. Abstand der Backenspitzen: Ecken 10,8 cm, Mitte 11,1 - 11,7 cm. Der Maßstab passt ebenfalls (0,0794 cm/px in x, 0,0790 cm/px in y).

## Verworfen

- **Ränder pro Video erkennen** (`pockets.py` in der Pipeline): hängt von Otsu-Schwellen und Tischfarbe ab, liefert Haken an den Backenspitzen, und die Kamera steht pro Video ein paar px neben dem Leerbild. Die Ränder sind auf beiden Tischen gleich, eine Erkennung bringt also nichts. `pockets.py` bleibt ein Werkzeug für den Referenzdatensatz.
- **Einmalig von Hand einmessen**: Handarbeit pro Tisch, und die Werte veralten, wenn sich die Kamera verschiebt. Die Ableitung aus `play_area` folgt der Kamera automatisch.

## Folgen

- Gilt nur für Tische mit diesen Maßen. Für einen anderen Tischtyp werden die Maße mit `pockets.py` neu gemessen.
- Wie Bandenkontakte zeitlich und an der Backe erkannt werden, klärt [#13](https://github.com/itslucadev/billiard-system/issues/13).
- `reference/` benennt Seiten und Taschen noch englisch und die langen Seiten als Ganzes (`top`/`bottom`). Wird auf diese Namen umgestellt.
