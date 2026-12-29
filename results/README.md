# Ergebnisse

- `benchmarks/`: JSON-Ergebnisse der 8x8-Benchmarks (feste Anker, Taktiksuite gegen Stockfish, Seed 1234).
  - `baseline-aggressive-it0110.json`: Basis-Checkpoint `chess-aggressive-it0110-g003520` (Gesamtnote 0,2175).
  - `strategic-best-it0004-1797945874.json`: `chess-strategic-it0004-g000128` (0,2175).
  - `strategic-latest-1797946014.json`: Zwischenstand `chess-strategic-it0058-g001856` (0,1725).
  - `strategic-best-it0110-1797948759.json`: `chess-strategic-it0110-g003520` (0,1800).
  - `strategic-best-current-1797945876.json`: früherer Lauf desselben Checkpoints `chess-strategic-it0004-g000128` (0,2175).
  - `strategic-best-it2500-1798007124.json`: aktueller Bestwert `chess-strategic-it2500-g080000` (Gesamtnote 0,2675, Untergrenze 0,1451; Taktik Top-3 28,6 %, Patzerquote 28,6 %).
- `data/summary.json`: Zusammenfassung der drei analysierten 8x8-Mensch-Partien (72 Stellungen: 58 Training, 14 Holdout) mit Vorher/Nachher-Werten der Feedback-Updates sowie der Benchmark-Kennzahlen.

Details und Einordnung stehen in der Projekt-README.
