# 0001 Einheitliches Übungsformat

Status: entschieden ([#9](https://github.com/itslucadev/billiard-system/issues/9))

## Kontext

Die vier Dateien in `training_exercises/` widersprechen sich: Prozent und cm gemischt, ein Schritt ist mal ein Stoß und mal mehrere, `cue` und `cueball` für dieselbe Kugel, `targets` neben `target_ball`, Kreis als `x/y` statt `center`. `modules/exercise_validator.py` kennt nur pocket, no_contact und position und stürzt bei Übung 3 und 4 ab.

## Entscheidung

**Koordinaten**: cm auf der Spielfläche (254 × 127, 9-Fuß-Tisch). Tisch liegend, Kopfende links. Ursprung oben links, x nach rechts, y nach unten. Kugeldurchmesser 57,2 mm.

**Taschen**: `oben_links`, `oben_mitte`, `oben_rechts`, `unten_links`, `unten_mitte`, `unten_rechts`.

**Banden** (Stücke zwischen den Taschen): `oben_links`, `oben_rechts`, `unten_links`, `unten_rechts`, `kopf` (links), `fuss` (rechts).

**Rollen**: Jede Kugel der Übung hat eine Rolle (`spielball`, `ziel1`, `hindernis1`, ...) mit Sollposition und optional fester Nummer. Vor dem ersten Stoß bekommt jede Rolle die echte Kugel, die ihrer Sollposition am nächsten liegt, höchstens 5 cm entfernt. Sonst wird „Aufbau abweichend“ protokolliert; bewertet wird trotzdem, mit Vermerk.

**Stöße**: Eine Übung ist eine Liste von Stößen. Jeder Schritt ist genau ein Stoß.

**Ball in Hand**: Regel pro Stoß. Vor dem Stoß darf der Spielball in einen Bereich gelegt werden (Versetzen, kein Stoß). Ohne Bereich gilt der ganze Tisch.

**Bedingungen pro Stoß**:

| Art | Felder | Bedeutung |
|---|---|---|
| `eingelocht` | `kugel`, optional `tasche` | Kugel fällt, optional in diese Tasche |
| `nicht_eingelocht` | `kugel` | Kugel fällt nicht |
| `kontakt` | `kugel`, `mit` (Rolle oder `bande:<name>`) | Kugel berührt Kugel oder Bande |
| `kein_kontakt` | `kugel`, `mit` | Kugel berührt sie nicht |
| `erster_kontakt` | `mit` | Spielball trifft zuerst diese Kugel |
| `endposition` | `kugel`, `bereich` | Kugel liegt in der Endstellung im Bereich |

Bereich: `{"kreis": {"x", "y", "r"}}` oder `{"vieleck": [[x, y], ...]}`, in cm. Jede Bedingung kann `"optional": true` haben. Keine Reihenfolge innerhalb eines Stoßes.

**Bewertung**: Ein Stoß ist bestanden, wenn alle nicht-optionalen Bedingungen erfüllt sind. Ein Versuch ist bestanden, wenn alle Stöße der Übung bestanden sind (siehe Verlauf). Keine stillen Zusatzregeln: was gelten soll, steht in der Datei. Gestörte und unvollständige Stöße werden protokolliert, aber nicht bewertet.

## Verlauf über mehrere Stöße ([#17](https://github.com/itslucadev/billiard-system/issues/17))

Ein **Versuch** ist ein Durchlauf der Übung vom Aufbau bis zu ihrem Ende. Ein Video oder eine Sitzung kann mehrere Versuche enthalten. Ergebnis gibt es nur pro Versuch, kein Gesamtergebnis über Versuche.

**Beginn**: Läuft kein Versuch, beginnt ein Stoß einen neuen, wenn seine Anfangsstellung zum Aufbau passt: jede Rolle bekommt eine eigene Kugel höchstens 15 cm von ihrer Sollposition (feste Nummern beachtet). Bis 5 cm ist der Aufbau regulär, 5-15 cm „Aufbau abweichend“ (bewertet, mit Vermerk). Ein Spielball, der nicht im Aufbau steht (Ball in Hand), zählt nicht mit. Stöße außerhalb eines Versuchs werden nur protokolliert. Die 15 cm werden am Referenzdatensatz geprüft, sobald die Übungsdateien stimmen.

**Ablauf**: Jeder Stoß im laufenden Versuch ist der nächste Schritt. Versetzen zwischen den Stößen (außer Ball in Hand) ist erlaubt und wird protokolliert; bewertet wird ab der tatsächlichen Stellung.

**Ende**:

| Ergebnis | Wann |
|---|---|
| bestanden | alle Stöße der Übung bestanden |
| nicht bestanden | beim ersten nicht bestandenen Stoß; Rest wird nicht gespielt (kein Wiederholen, kein Weiterspielen) |
| nicht bewertet | ein Stoß ist gestört oder unvollständig, oder Video/Sitzung endet vor dem letzten Stoß |
| abgebrochen | der Spieler baut im laufenden Versuch neu auf: seit dem letzten Stoß wurde eine Kugel versetzt (außer dem Ball-in-Hand-Spielball), und die Stellung passt zum Aufbau. Der nächste Stoß beginnt einen neuen Versuch. |

Verworfen: denselben Stoß wiederholen (ab Stoß 2 gibt es keine definierte Anfangsstellung, an der man einen Neuaufbau erkennt); weiterspielen (Folgestöße ergeben nach einem Fehlstoß oft keinen Sinn); jeder Stoß nach Versuchsende beginnt einen neuen Versuch (beiläufiges Wegspielen der Restkugeln würde als Fehlversuch zählen); Beginn nur bei 5 cm (ein ungenauer Aufbau ergäbe nie eine Rückmeldung). „Abgebrochen“ hängt an der Erkennung von Versetzen ([#16](https://github.com/itslucadev/billiard-system/issues/16)).

## Beispiel (Übung 4)

```json
{
  "name": "Drei Kugeln Ball in Hand",
  "aufbau": {
    "ziel1": {"x": 190, "y": 30},
    "ziel2": {"x": 127, "y": 90},
    "ziel3": {"x": 60, "y": 100}
  },
  "stoesse": [
    {"ball_in_hand": {},
     "bedingungen": [
       {"art": "eingelocht", "kugel": "ziel1", "tasche": "oben_rechts"},
       {"art": "endposition", "kugel": "spielball", "bereich": {"kreis": {"x": 150, "y": 70, "r": 15}}, "optional": true}]},
    {"ball_in_hand": {},
     "bedingungen": [{"art": "eingelocht", "kugel": "ziel2", "tasche": "unten_mitte"}]},
    {"ball_in_hand": {},
     "bedingungen": [{"art": "eingelocht", "kugel": "ziel3", "tasche": "unten_links"}]}
  ]
}
```

Positionen im Beispiel sind Platzhalter. Ist `spielball` nicht im Aufbau, ist es die Kugel, die per Ball in Hand gelegt wird.

## Offen

- Wie Taschen und Banden im Kamerabild gefunden werden: [#12](https://github.com/itslucadev/billiard-system/issues/12).
- Umstellung von Dateien und Validator: nach der Karte.
