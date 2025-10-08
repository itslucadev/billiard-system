## Modular pipeline entrypoint

Run the new modular pipeline:

```bash
python -m main_pipeline
```

Configure via `settings/config.yaml`.

CLI overrides:

```bash
python -m main_pipeline --video path/to/video.mp4 --detector yolo --tracker deepsort --save-video --start 120
```
# 📌 Projektname: [Noch festzulegen] – Automatisches Billard-Scoring-System

## 🏆 Projektbeschreibung
Dieses Projekt entwickelt ein KI-gestütztes Objekterkennungssystem zur **automatischen Erkennung von Billardspielen**.
Es ermöglicht das **automatische Score-Tracking** und unterstützt in Zukunft **Schiedsrichterentscheidungen** durch die Identifikation von Fouls.

## 🎯 Ziele des Projekts
1. **Erkennung von Billard-Objekten** (Bälle, Cue, Taschen, Tisch)
2. **Tracking von Ballbewegungen** und Simulation der Spielphysik
3. **Spielanalyse & Regelvalidierung** (z. B. Foulerkennung, Punkteberechnung)
4. **Realtime-Optimierung & Performance-Steigerung**

---

## 🚀 Technologie-Stack
- **Programmiersprache**: Python (für Objekterkennung & KI)
- **Bibliotheken**: OpenCV (Bildverarbeitung), weitere KI-Modelle (später festgelegt)
- **Architektur**: Lokales Echtzeitprogramm ohne Backend

---

## 📦 Installation & Setup
*Hinweis: Das Projekt befindet sich noch in einer frühen Entwicklungsphase.*

### 1️⃣ Abhängigkeiten installieren
pip install opencv-python numpy
Weitere Pakete werden mit der Entwicklung ergänzt.

---

## 🔍 Projektstruktur
📂 /src       - Quellcode für Objekterkennung & Tracking
📂 /models    - Mögliche KI-Modelle zur Objekterkennung
📂 /data      - Test-Videos und Trainingsdaten
📄 main.py    - Hauptprogramm

---

## 🏓 Hauptfunktionen
✅ **Erkennung des Billardtisches & der Taschen**
✅ **Tracking der Kugeln & Cue-Erkennung**
✅ **Simulation der Ballbewegungen & Kollisionen**
🔜 **Erkennung von Fouls & Regelverstöße**
🔜 **Gewinnerermittlung & Score-Tracking**

---

## ⚠ Herausforderungen & offene Probleme
- **Schlechte Beleuchtung & Reflexionen auf den Kugeln**
- **Überlappende Objekte erschweren Tracking**
- **Hohe Rechenlast für Echtzeitverarbeitung**
- **Perspektivenkorrektur für verschiedene Kamera-Winkel**

---

## 📜 Lizenz
🔒 **Das Projekt ist nicht Open Source** und wird in Zusammenarbeit mit der Universität entwickelt.
Die genaue Lizenz wird später festgelegt.

---

## 📌 Weiterführende Informationen
Siehe die Bachelorarbeit für genauere **technische Details** und den Entwicklungsplan.
