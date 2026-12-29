# Ausgewählte Checkpoints

Nach dem Entpacken des [Release-Archivs](https://github.com/017pixel/tiny-chess-ai/releases/tag/v0.1.0) enthält dieser Ordner zehn ausgewählte Checkpoints aus dem Tiny-Chess-AI-Projekt. Alle Dateien liegen im projektüblichen `.pt`-Format (PyTorch `state_dict` plus Metadaten) und lassen sich mit `tinychess.cli` bzw. dem Web-Dashboard laden. Prüfsummen, Metriken und Herkunft stehen in [`manifest.json`](manifest.json).

| Ordner | Inhalt |
|---|---|
| `chess-strategic/` | 8x8-Modell „Strategisch & Taktisch“: `it0001` (32 Partien), `it0004` (128, früher Meilenstein), `it0110` (3.520), `it1860` (59.520, früherer stabiler Bestwert), `it2500` (80.000, aktueller stabiler Bestwert, Benchmark-Gesamtnote 0,2675) |
| `chess-aggressive/` | 8x8-Basislauf „Aggressiv & Sieg“: `it0110` (3.520 Partien, Warm-Start-Basis und Rollback-Version) |
| `tiny-4x4/` | Bestwerte der vier abgeschlossenen 4x4-Läufe (`classic`, `aggressive`, `positional`, `win_only`) |
