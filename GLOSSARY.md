# Billard-Trainingssystem

Erkennt aus dem Video einer Draufsicht-Kamera, was auf dem Billardtisch passiert, und bewertet damit Trainingsübungen.

## Spielablauf

**Stoß**:
Der Abschnitt von dem Moment, in dem eine Kugel nach kurzer Berührung frei aus der Ruhe losrollt, bis wieder Ruhe herrscht. Jede Kugel kann einen Stoß beginnen, nicht nur die Weiße.
_Vermeiden_: Episode, Shot

**Spielball**:
Die Kugel, die mit dem Queue gespielt wird. Meist die Weiße, in manchen Übungen eine andere.
_Vermeiden_: Cue Ball, gestoßene Kugel

**Stoßbeginn**:
Das erste Ereignis eines Stoßes: der Spielball rollt los.
_Vermeiden_: Anstoß (ist der erste Stoß eines neu aufgebauten Spiels), Queue-Treffer, CUE_TO_BALL

**Stellung**:
Die Lage aller Kugeln auf dem Tisch, während alle ruhen. Jeder Stoß hat eine Anfangs- und eine Endstellung.
_Vermeiden_: Ruhezustand, Snapshot

**Ruhe**:
Keine Kugel auf dem Tisch bewegt sich 1 s lang. Eingelochte Kugeln zählen nicht mit. Das Ende eines Stoßes ist der Beginn dieser Sekunde.
_Vermeiden_: stationary, Stillstand

**Bewegungsabschnitt**:
Die Zeit von der ersten Bewegung nach einer Stellung bis zur nächsten Ruhe. Erst im Nachhinein steht fest, ob er ein Stoß, ein Versetzen oder beides ist.
_Vermeiden_: Episode, Segment

**Ereignis**:
Etwas, das während eines Stoßes an bestimmten Kugeln passiert: Stoßbeginn, Kugel-Kugel-Kontakt, Bandenkontakt, Kugel fällt in eine Tasche.
_Vermeiden_: Hit, Event

**Versetzen**:
Eine Kugel wird bewegt, während etwas sie die ganze Zeit berührt, meist eine Hand, etwa beim Aufbau oder bei Ball in Hand. Versetzen ist nie ein Stoß.
_Vermeiden_: Teleport, Reposition

**Press**:
Zwei Kugeln liegen so, dass sie sich berühren. Wird eine davon gestoßen, dürfen beide zugleich losrollen.

## Tisch

**Spielfläche**:
Die Fläche innerhalb der Banden, auf der die Kugeln rollen. Alle Tische sind 9-Fuß-Tische mit 254 × 127 cm. Positionen in Übungen stehen in cm auf der Spielfläche: Tisch liegend, Kopfende links, Ursprung oben links, x nach rechts, y nach unten.
_Vermeiden_: Play Area, Prozent

**Tasche**:
Eine der 6 Öffnungen: oben links, oben Mitte, oben rechts, unten links, unten Mitte, unten rechts.
_Vermeiden_: Pocket, Loch

**Bande**:
Eines der 6 Bandenstücke zwischen den Taschen: oben links, oben rechts, unten links, unten rechts, Kopf (links), Fuß (rechts).
_Vermeiden_: Rail, Cushion

**Backe**:
Das schräge Ende einer Bande am Taschenmaul. Gehört zur angrenzenden Bande: ein Treffer an der Backe ist ein Bandenkontakt.
_Vermeiden_: Jaw

**Kugel**:
Jede Kugel hat 57,2 mm Durchmesser. Zwei Kugeln berühren sich, wenn ihre Mittelpunkte 57,2 mm auseinander liegen.

## Übungen

**Übung**:
Eine Folge von Stößen mit Aufbau und Bedingungen. Jeder Schritt der Übung ist genau ein Stoß.
_Vermeiden_: Exercise, Episode

**Aufbau**:
Die Sollpositionen der Rollen vor dem ersten Stoß. Liegt eine Kugel mehr als 5 cm daneben oder fehlt, heißt das „Aufbau abweichend“; bewertet wird trotzdem, mit Vermerk.
_Vermeiden_: Setup

**Versuch**:
Ein Durchlauf einer Übung vom Aufbau bis zu ihrem Ende: bestanden, nicht bestanden (beim ersten nicht bestandenen Stoß), nicht bewertet (bei einem gestörten oder unvollständigen Stoß oder fehlenden Stößen) oder abgebrochen (der Spieler baut neu auf). Jeder Versuch hat sein eigenes Ergebnis.
_Vermeiden_: Durchgang, Run, Attempt

**Ball in Hand**:
Regel für einen Stoß: Der Spielball darf vorher in einen Bereich gelegt werden. Das Hinlegen ist Versetzen. Ohne Bereich gilt der ganze Tisch.

**Rolle**:
Der Name, unter dem eine Übung eine Kugel anspricht, etwa Spielball, Ziel 1 oder Hindernis 1. Beim Start bekommt jede Rolle die echte Kugel, die an ihrer Sollposition liegt. Eine feste Kugelnummer ist optional.
_Vermeiden_: Ball-ID, target_ball

**Bedingung**:
Eine prüfbare Aussage über einen Stoß: eingelocht, nicht eingelocht, Kontakt, kein Kontakt, erster Kontakt, Endposition. Eine optionale Bedingung zählt nicht für „bestanden“.
_Vermeiden_: Goal, Constraint

**Bestanden**:
Ein Stoß ist bestanden, wenn alle nicht-optionalen Bedingungen erfüllt sind; ein Versuch, wenn alle Stöße der Übung bestanden sind. Es gibt keine Regeln außer denen in der Übungsdatei.

## Zustand eines Stoßes

**Gestörter Stoß**:
Ein Stoß, bei dem etwas Unvorhergesehenes passiert: eine Kugel verschwindet außerhalb einer Tasche, eine neue Kugel taucht auf, oder Kugeln, die nicht press liegen, starten gleichzeitig. Er wird protokolliert, aber nicht für die Übung bewertet.

**Unvollständiger Stoß**:
Ein Stoß, der beim Ende des Videos noch läuft. Er wird protokolliert, aber nicht bewertet.
