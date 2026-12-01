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

**Ereignis**:
Etwas, das während eines Stoßes an bestimmten Kugeln passiert: Stoßbeginn, Kugel-Kugel-Kontakt, Bandenkontakt, Kugel fällt in eine Tasche.
_Vermeiden_: Hit, Event

**Versetzen**:
Eine Kugel wird bewegt, während etwas sie die ganze Zeit berührt, meist eine Hand, etwa beim Aufbau oder bei Ball in Hand. Versetzen ist nie ein Stoß.
_Vermeiden_: Teleport, Reposition

**Press**:
Zwei Kugeln liegen so, dass sie sich berühren. Wird eine davon gestoßen, dürfen beide zugleich losrollen.

## Zustand eines Stoßes

**Gestörter Stoß**:
Ein Stoß, bei dem etwas Unvorhergesehenes passiert: eine Kugel verschwindet außerhalb einer Tasche, eine neue Kugel taucht auf, oder Kugeln, die nicht press liegen, starten gleichzeitig. Er wird protokolliert, aber nicht für die Übung bewertet.

**Unvollständiger Stoß**:
Ein Stoß, der beim Ende des Videos noch läuft. Er wird protokolliert, aber nicht bewertet.
