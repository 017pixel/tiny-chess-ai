# Tiny Chess AI

Wie lernt eine KI Schach durch Selbstspiel? Dieses Projekt vergleicht PPO-Training auf einem kompakten 4×4-Brett und im Standardschach. Im lokalen Dashboard kannst du Partien nachspielen, Lernkurven vergleichen und gegen eigene Modellstände antreten.

## Schnellstart

Für Linux und Python 3.12. Der kurze Probelauf trainiert auf der CPU. Für längere Läufe sind die mitgelieferten Profile auf CUDA ausgelegt.

```bash
git clone https://github.com/017pixel/tiny-chess-ai.git
cd tiny-chess-ai
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
tinychess train --config configs/primary.json --device cpu --run-id demo --max-iterations 1 --games-per-iter 4 --parallel-games 2
tinychess serve --host 127.0.0.1 --port 8765
```

Öffne [das Dashboard](http://127.0.0.1:8765). Es kann Training steuern und hat keine öffentliche Anmeldung. Lass es auf localhost. Mit Strg+C beendest du den Webserver. Für die Tests im Projektordner `python -m pytest` ausführen.

## Vorgefertigte Modelle

Das [Modellarchiv der Version 0.1.0](https://github.com/017pixel/tiny-chess-ai/releases/download/v0.1.0/tiny-chess-models-v0.1.0.tar.gz) ist optional. Lege es für einen neuen 8×8-Lauf im frisch geklonten Projektordner ab. Prüfe zuerst die Datei mit der Prüfsumme aus dem Release.

```bash
sha256sum -c SHA256SUMS
tar -xzf tiny-chess-models-v0.1.0.tar.gz
mkdir -p data/runs/chess-aggressive/checkpoints
cp -n models/chess-aggressive/*.pt data/runs/chess-aggressive/checkpoints/
```

Das Profil `configs/chess_strategic.json` verwendet diesen Basisstand. Die einzelnen Gewichte enthalten keine Laufdatenbank. Das Dashboard zeigt die lokal registrierten Trainingsläufe. Stockfish ist für die Engine-Analyse erforderlich.

## Startstellung und Regelwerk

Gespielt wird auf 4x4 (Felder a bis d, Reihen 1 bis 4). Jede Seite hat König, Dame, Turm, Springer und vier Bauern, also 8 Figuren auf 16 Feldern.

```
4  n r q k
3  p p p p
2  P P P P
1  N R Q K
   a b c d
```

- Weiß beginnt, Schwarz spiegelt die Grundreihe.
- Normale Zugregeln für König, Dame, Turm, Springer und Bauer.
- Keine Rochade, kein en passant, kein Doppelschritt (auf 4x4 nicht möglich).
- Bauer promotet auf der letzten Reihe wahlweise zu Dame, Turm, Springer oder Läufer.
- Schachmatt gewinnt, Patt ist remis. Remis außerdem bei dreifacher Stellung, 50 Zügen ohne Bauernzug oder Schlag, König gegen König und nach 200 Halbzügen.

### Warum NRQK und nicht RQKN?

Die im Plan zuerst angedachte Reihenfolge RQKN (Turm, Dame, König, Springer) ist für Weiß **Matt in 1**: `c2xd3#`. Ein voll besetztes 4x4-Brett ist extrem taktisch; mehrere Reihenfolgen sind in wenigen Zügen entschieden. Systematische Suche über alle 24 Permutationen von K, Q, R, N:

| Reihenfolge (a1 bis d1) | Ergebnis der Startstellung |
|---|---|
| RQKN, NKQR, KNRQ, QKNR, QRNK, RNKQ | Matt in 1 für Weiß |
| KRNQ, QKRN, QNRK, NRKQ | Matt in 2 |
| KQNR, RNQK | Matt in 3 |
| KNQR, QNKR, RKQN, RKNQ, NQKR | Matt in 4 |
| KQRN, KRQN, QRKN, RQNK, NKRQ, NQRK, NRQK | kein erzwungenes Matt bis Tiefe 6 bis 11 innerhalb des Suchbudgets |

Die Startstellung NRQK (Springer, Turm, Dame, König) ist nicht in flacher Suche gelöst und wird deshalb für alle Läufe verwendet. Die Regeln und die Startaufstellung stehen zentral in `tinychess/rules.py`.

## Schach 8x8 (Standard-Schach)

Der zweite Modus spielt echtes Schach auf 8x8 über die Bibliothek `python-chess`. Es gelten alle Regeln: Rochade (auch die lange), en passant, Bauernumwandlung in Dame, Turm, Läufer oder Springer, Schach, Schachmatt, Patt, 50-/75-Züge-Regel, dreifache/fünffache Stellungswiederholung und unzureichendes Material. Im Training wird eine Partie zusätzlich nach 200 Halbzügen als Remis abgebrochen (`ply_cap`), damit einzelne Lernpartien nicht endlos laufen; im Spielmodus gegen den Menschen gibt es diesen Deckel nicht.

Das 8x8-Modell startet ohne 4x4-Checkpoints. Aktiver, verifizierter Kandidat ist `chess-potential-s101` (Potenzial-Shaping-Profil `chess_potential`, Live-Konfiguration `configs/chess_potential_live.json`); er wurde vom früheren Beststand `chess-strategic-it13120-g419840` warm gestartet. Der alte Lauf `chess-strategic` bleibt samt Service-Unit `tinychess-trainer-chess-strategic.service` für Rollback erhalten und ist gestoppt; `chess-aggressive` bleibt ebenfalls erhalten. Ein einzelner Live-Dienst steuert weiterhin höchstens einen registrierten 8x8-Trainer (HTTP 409 für einen zweiten Start über das Dashboard); isolierte Experimente können als getrennte CLI-Läufe mit eigenen `data_dir`-Pfaden parallel trainieren. Details und Messwerte stehen in `docs/HILLCLIMB_2026-12-31.md`; die Offline-Diagnose zu Reward-/Credit-Audit, taktischem Start-Curriculum, neuen Lichess-Splits und Battles steht in `docs/RESEARCH_FOLLOWUP_2027-01-01.md`.

- **Netz:** 64 Kanäle, 4 Residualblöcke, 20 Eingabeebenen (12 Figuren, 4 Rochaderechte, en passant, Zugseite, Halbzugzähler, Wiederholung). Die Policy gibt 64 × 64 × 5 = 20.480 maskierte Aktionen aus (Von-Feld, Nach-Feld, Umwandlung), dazu ein Value-Kopf.
- **Gegner im Training:** 35 % Selbstspiel, 35 % ältere eingefrorene Versionen, 30 % Zufall oder Materialgier.
- **Prüfung:** feste Anker Zufall, Materialgier, Minimax T2 und Minimax T3 (Alpha-Beta mit Material- und Stellungsbewertung), getrennte Auswertung nach Farbe und Elo. Geprüft wird alle 10 Runden mit 30/30/10/5 Partien je Anker; Duelle zwischen gespeicherten Versionen laufen wie beim 4x4 über das Dashboard.
- **Reward-Shaping:** Ergebnis +1 Sieg, −1 Niederlage, 0 Remis. Das strategische Profil `chess_strategic` bewertet zusätzlich die Änderung einer relativen Stellungsbewertung (Material, Figurenstellung, Königssicherheit, Beweglichkeit, Entwicklung, Bauernstruktur, Figurensicherheit „en prise“ sowie begrenzte verifizierte Motive: Gabeln, Fesselungen, Tempochecks, Schach). Die Rohformung ist auf ±2,5 begrenzt; α sinkt über 150.000 Partien von 0,30 auf 0,03, der Sieg dominiert also. Eine Dame für einen Bauern zu verlieren wird stark negativ bewertet, soundsofte Opfer bleiben möglich; es gibt keine Eröffnungsbibliothek und keine künstlichen Bonus-Schleifen. Das alte Profil `chess_aggressive` bleibt für Baseline-Vergleiche unverändert.
- **PPO:** Lernrate 0,0003, 3 Epochen pro Batch, Entropie-Koeffizient 0,025 → 0,004 über 80.000 Partien. Die neue Version startet vom erhaltenen Basis-Checkpoint (Warm Start), um nicht bei zufälligen Gewichten zu beginnen.
- **Beste Version:** „Beste Version“ wechselt nur bei einem stabilen Vorsprung: konservative Wilson-Untergrenze der gewichteten Ankerwertung (`eval_composite_lb`) muss den bisherigen Bestwert um `eval_best_margin` (0,005) übertreffen und mindestens 30 Prüfpartien umfassen. Aktueller stabiler Bestwert ist `chess-strategic-it2500-g080000` (80.000 Partien, Composite 0,2267, Untergrenze 0,1589); Prüfungen zuvor: `it1860` (59.520 Partien, 0,2392/0,1468) und `it0110` (3.520 Partien, 0,2483/0,1397). Neuere Checkpoints können schlechter sein; die stabilen Bestwerte und Meilensteine bleiben durch die Retention erhalten.
- **Menschliches Feedback:** Abgeschlossene Partien Mensch gegen eine gespeicherte 8x8-Version werden vollständig gespeichert (Version, Farbe, Züge, FEN-Stellungen, Ergebnis, Abbruchgrund) und zwischen Trainingsrunden mit Stockfish (Tiefe 8, 0,08 s pro Stellung) analysiert. Jeder menschliche Zug wird gegen den verifizierten besten Zug eingeordnet (bester Zug, gut, Ungenauigkeit, Fehler, Patzer) und mit Stellungsphase und Mustern (Fesselung, Gabel, Schach, en prise, verpasster Schlag/Matt usw.) versehen. Nur verifizierte bessere Züge fließen in ein getrenntes, begrenztes überwachtes Stütz-Update ein (maximal 64 Stellungen, höchstens 5–6 Schritte, Lernrate 0,0008, höheres Gewicht für Fehler und wiederkehrende Muster, Holdout jede 5. Stellung). Dieses Update wird nie in PPO-Rollouts gemischt; bei Verschlechterung des Trainingsfehlers oder deutlich schlechterem Holdout wird der Snapshot zurückgerollt. 4x4-Partien werden gespeichert, aber ohne aktiven 4x4-Lauf nicht analysiert. Die Ein-Spiel-Wirkung ist messbar, aber bewusst begrenzt; der Holdout zeigt, ob sie auf ungesehenen Stellungen trägt.
- **Trainingstempo und Überwachung:** Der Live-Lauf nutzt 8 CUDA-Rollout-Worker mit Shared-Memory-Gewichten, 32 Partien je Worker, 256 Partien pro Runde und Checkpoint alle 10 Runden; im Hill-Climb wurden zusätzlich zwei Kandidaten parallel auf CPU-Workern trainiert (Details in `docs/HILLCLIMB_2026-12-31.md`).

## Projektstruktur

```
tinychess/
  rules.py         Regeln, legale Züge, Schach/Matt, Remis, Replay, Notation
  encoding.py      Stellungs- und Zugkodierung (15 Ebenen, 1280 Aktionen)
  rewards.py       Reward-Profile und Zero-Sum-Returns
  agents.py        Zufall, Materialgier, Alpha-Beta-Minimax
  solver.py        Referenzlöser der Startstellung
  network.py       Kleines Residualnetz mit Policy- und Value-Kopf
  selfplay.py      Gebündelte Selbstspiel-Partien und MatchRunner
  ppo.py           PPO-Update mit Maskierung
  evaluate.py      Prüfung gegen feste Anker, Elo, Duelle
  storage.py       SQLite-Schema und Abfragen
  trainer.py       Trainingsschleife, Checkpoints, Prüfungen, Duelle
  cli.py           Kommandozeile
  web/app.py       FastAPI-Backend, REST und SSE
  web/static/      Eckige, schlanke Desktop-Weboberfläche (HTML/CSS/JS)
  chess8/          Standard-Schach 8x8: Regeln, Encoding, Netz, Agenten, Selbstspiel, Rewards, Referenz (Stockfish), menschliches Feedback, Benchmark, Trainer
  services.py      Start/Stopp/Status der Trainerdienste für die Oberfläche
configs/           Konfigurationen für classic, aggressive, positional, win_only, chess_aggressive, chess_strategic
tests/             Regeln, Encoding, Rewards, Netz, Storage, Trainer, Web-API (4x4 und 8x8)
deploy/            systemd-User-Units
models/            Ausgewählte Checkpoints (8x8, Basis-Checkpoint, 4x4-Bestwerte) und manifest.json
results/           Benchmark-JSONs und Zusammenfassung der menschlichen Feedback-Updates
data/              Laufzeitdaten (SQLite, Checkpoints, Backups) – nicht im Git-Repo
```

## Kommandos

Immer aus dem Projektverzeichnis starten (Python 3.12):

```bash
python3 -m tinychess.cli train --config configs/primary.json
python3 -m tinychess.cli train --config configs/chess_strategic.json --run-id chess-strategic
python3 -m tinychess.cli train --config configs/chess_aggressive.json --run-id chess-aggressive
python3 -m tinychess.cli benchmark-chess --run-id chess-strategic
python3 -m tinychess.cli benchmark-chess --run-id chess-aggressive --label baseline
python3 -m tinychess.cli status
python3 -m tinychess.cli profiles
python3 -m tinychess.cli eval --run-id tinychess-classic
python3 -m tinychess.cli duel --checkpoint-a <id> --checkpoint-b <id> --games 100
python3 -m tinychess.cli solve --time-limit 60 --run-id tinychess-classic
python3 -m tinychess.cli solver-compare --run-id tinychess-classic
python3 -m tinychess.cli serve --port 8765
python3 -m tinychess.cli backup
python3 -m tinychess.cli benchmark --games 256 --parallel 64
python3 -m pytest -q
```

`train` wählt über `game_type` in der Config automatisch den 4x4- oder 8x8-Trainer. Ein vorhandener Lauf wird am letzten Checkpoint fortgesetzt; ungecheckpointte Reste des letzten Iterationsblocks werden verworfen. `--fresh` startet mit derselben Run-ID neu. `Tiny Chess` ist Standard, `Schach 8x8` setzt `"game_type": "chess"`.

## Training

- **Verfahren:** PPO mit Maskierung ungültiger Züge, 4 Epochen pro Batch, Early Stop bei zu großer KL. Partien sind kurz, deshalb werden exakte Monte-Carlo-Returns in Negamax-Form verwendet: `G_t = r_t - G_{t+1}`.
- **Parallelität:** 64 Partien gleichzeitig, das Netz entscheidet für alle offenen Bretter in einem GPU-Batch, die Python-Engine führt die Züge aus. Die T4 ist deutlich unterlastet; die CPU-Schleife ist der Engpass.
- **Netz:** 3 Residualblöcke mit 64 Kanälen, ~0,7 Mio. Parameter, 15 Eingabeebenen, 1280 maskierte Aktions-Logits, linearer Value-Kopf.
- **Gegner:** 25 % Selbstspiel, 60 % eingefrorene ältere Checkpoints (Pool), 15 % Zufall oder Materialgier.
- **Prüfung:** feste Anker (Zufall, Materialgier, Minimax Tiefe 2 und 4), getrennte Auswertung nach Farbe, Elo relativ zum Anker, 95-%-Intervall. Direkte Duelle zwischen Checkpoints werden über das Dashboard als Auftrag an den Trainer gegeben.

### Reward-Shaping

Der Reward ist nullsummig. Jede Seite bekommt für ihre eigenen Züge:

`Reward = Ergebnis (+1 Sieg, -1 Niederlage, 0 Remis) + α × (geschlagenes Material − verlorenes Material + Umwandlungsgewinn + weitere Boni) / 21`

Die `α`-Spanne sinkt über die ersten 50.000 Partien (z. B. von 0,5 auf 0,1), damit früh dichtes Signal vorhanden ist und spät der Sieg dominiert. Der Dashboard-Balken „Reward-Shaping“ zeigt die mittleren Beiträge pro Partie aus Sicht von Weiß.

| Profil | Charakter | Gewichte (capture, promotion, check, center, advance, repeat) | α |
|---|---|---|---|
| `classic` | Ausgewogen | 1.0, 1.0, 0.15, 0.15, 0.1, 0.0 | 0.5 → 0.1 |
| `aggressive` | Schlagjäger | 2.0, 1.0, 0.5, 0.1, 0.2, 0.0 | 0.8 → 0.2 |
| `positional` | Stellungsspiel | 1.0, 1.2, 0.2, 0.6, 0.5, -0.05 | 0.6 → 0.15 |
| `win_only` | Nur Ergebnis (Kontrolle) | 0, 0, 0, 0, 0, 0 | 0 |
| `chess_aggressive` | Schach 8x8: Aggressiv & Sieg (Basis, erhalten) | 1.4, 0.8, 0.35, 0.15, 0.1, -0.05 | 0.45 → 0.05 |
| `chess_strategic` | Schach 8x8: Strategisch & Taktisch (aktiv) | strategische Gewichte: material 1,0 · placement 1,4 · king_safety 1,2 · mobility 1,0 · development 1,2 · pawn_structure 1,0 · hanging 1,0 · tactics 0,5 · promotion 0,8 · check 0,04 · repeat −0,05 | 0.30 → 0.03 |

Eigene Profile lassen sich in `tinychess/rewards.py` ergänzen oder pro Lauf über `reward_overrides` in der Config anpassen. Das Dashboard zeigt die Zusammensetzung live (nur die im Profil aktiven Komponenten) und pro Partie im Playback.

## Web-Dashboard

Die Oberfläche ist eckig, flach, kontrastreich und für Desktop gebaut; auf kleinen Bildschirmen greift eine einspaltige Ansicht mit unterer Navigation. Es gibt keine Verläufe, keine Emojis und keine sichtbaren Scrollbalken. Erklärungen sind aus den sichtbaren Flächen in `i`-Buttons verlagert: Ein Klick/Tap öffnet ein einziges global fixiertes Popover, das auf Mobilgeräten als lesbare, scrollbare Schale am unteren Rand erscheint; Esc, Außenklick oder Scrollen schließt es. Lange Zusatzinfos stehen in eingeklappten `<details>`-Bereichen.

- **Modus und Modellverwaltung:** Oben schaltet man zwischen **Tiny 4x4** und **Schach 8x8** um. Der Button **Modelle** öffnet eine Übersicht aller Modelle mit Status, Partienzahl und Runde. Dort lassen sich alle Trainingsläufe starten, pausieren, fortsetzen und stoppen; die Steuerung ruft die systemd-Dienste auf. Gespeicherte Versionen bleiben auch bei gestopptem Training erhalten und sind im Spielmodus nutzbar. Für den aktuell angezeigten Lauf stehen Pause/Fortsetzen und Starten zusätzlich oben rechts sowie im Live-Bereich bereit.
- **Spielen:** Selbst gegen eine gespeicherte Version der KI spielen, im 4x4- oder 8x8-Modus. Version über die Checkpoint-Suche wählen (Standard ist die neueste gespeicherte Version, die Liste zeigt neueste zuerst; ältere Versionen findet man über die Suche), Farbe (Weiß oder Schwarz) und Spielweise (Stark = bester Zug, Variabler = mehr Abwechslung) wählen und starten. Das Brett ist anklickbar (bei Schwarz gedreht, eigene Figuren unten): eigene Figur wählen, markiertes Zielfeld anklicken, bei Umwandlung die Figur wählen. Im 8x8-Modus prüft der Server alle Schachregeln inklusive Rochade, en passant und Umwandlung; die KI antwortet mit dem gewählten Checkpoint, „Zug zurück“ nimmt den letzten eigenen Zug samt KI-Antwort zurück. Ergebnisse („Du gewinnst!“, „Die KI gewinnt.“, „Remis.“) und Zugtabelle stehen direkt daneben. Die Partie wird vollständig gespeichert (inkl. Version, Farbe, Zügen, FEN-Stellungen, Ergebnis) und zählt nicht als PPO-Lernpartie; beendete 8x8-Partien erscheinen mit Feedback-Status im Live-Bereich, 4x4-Partien werden gespeichert, aber ohne aktiven 4x4-Lauf nicht analysiert.
- **Live:** Erklärtexte sind in `i`-Popovern und standardmäßig eingeklappten Details untergebracht („So funktioniert das Training“, „Werte & α“, „Letzte Updates, Fehlerbilder & Muster“). Die Beispielpartie läuft immer komplett vom ersten Zug bis zum Ergebnis durch; neue Trainingsrunden unterbrechen sie nicht. Das Tempo lässt sich unter dem Brett in fünf Stufen von 1× bis 5× umschalten, Standard ist 2×. Am Ende erscheint ein Ergebnis-Screen („Weiß gewinnt“, „Schwarz gewinnt“ oder „Remis“ mit Grund) und die nächste Partie startet nach 2 Sekunden automatisch. Rechts stehen die aktuelle Aktivität („Die KI sammelt Erfahrung“, „Die KI lernt aus den Partien“, „Prüfung läuft“), Pause/Fortsetzen und Stoppen, die Zahlen der Runde, die Ergebnisverteilung mit Anzahl und die beste gespeicherte Version mit Gesamtnote. Ein Pause-Banner zeigt den Zustand deutlich an; der frühere Layoutfehler durch eine kollidierende CSS-Klasse ist behoben.
- **Lernkurve:** Umschaltbar zwischen Siegquote, Elo und Reward. Eine Legende in Kartenform zeigt Farbe, Strichart, Symbol, Bedeutung und aktuellen Wert jedes Testgegners; ein Klick hebt eine Linie hervor. Die Erklärung zu Kennzahl und Achsen liegt im `i`-Popover neben der Überschrift. Die trainierte KI ist nie als Linie dargestellt, nur die festen Testgegner.
- **Reward-Shaping:** Balken zeigen, wie sich die Belohnung pro Partie aus Ergebnis und Zwischenboni zusammensetzt; α, Profilbeschreibung und Gewichte stehen im eingeklappten Bereich „Werte & α“.
- **Menschliches Feedback:** Eigener Bereich mit Anzahl gespeicherter/analysierter/wartender Partien, Trainingsstellungen, genutzten Stellungen, Holdout, Updates sowie Vorher/Nachher-Werten für Trainings- und Holdout-Fehler und Top-1. Die letzten Updates, Fehlerbilder und Muster sind einklappbar; die Erklärungen zu Ablauf und Holdout liegen in `i`-Popovern.
- **Verlauf:** Im 4x4-Modus der Referenzlöser in Alltagssprache („Weiß kann immer gewinnen, Matt in 8 Zügen“) und die Liste der gespeicherten Versionen; im 8x8-Modus entfällt der Löser, die Versionsliste funktioniert gleich. Die Liste lädt seitenweise (20 pro Seite) per Scroll-Sentinel nach, sodass auch Hunderte Versionen flüssig bleiben. Der beste Checkpoint steht oben und bleibt erhalten.
- **Partien:** Filterleiste, eine große ausgewählte Partie mit Ergebnisbanner, Erklärung des Ergebnisses, Belohnungs-Aufschlüsselung, Zugtabelle und Steuerung (Erste/Zurück/Weiter/Letzte, Autoplay, Tempo, Sprung zu Schlag/Schach/Matt). Darunter eine symmetrische Tabelle aller gespeicherten Partien mit Nachladen. Die Version wählt man über ein Such-Modal.
- **Vergleich:** Zwei gleich große Versionskarten (Tauschen-Button dazwischen), Testvergleich als Tabelle mit Gesamtnote, Siegquoten, Siegen/Remis/Niederlagen und Vorsprung B, ein Duell-Bereich mit klarem Ergebnis sowie die Fortschrittskurve mit Markierungen A und B. Erklärungen liegen in `i`-Popovern. Gespeicherte Versionen werden in einem suchbaren Modal gewählt (Filter: Bester, Meilensteine, Startversion, freie Suche nach Partienzahl oder Runde); es schließt per Auswahl, Esc, Klick auf den Hintergrund oder „Schließen“.
- **Dialoge & mobile Bedienung:** Modelle- und Versions-Modals sind auf kleinen Bildschirmen scrollbare Bottom-Sheets mit Safe-Area-Abstand; ihre Listen scrollen intern, ohne die Seite oder den Dialog anzuschneiden. `i`-Popovern sind global fixiert und auf Mobiles als lesbare, scrollbare Schale am unteren Rand erreichbar. Geprüft wurden 390×844, 360×800, 320×700 sowie 1440×900 ohne horizontales Überlaufen.
- **Checkpoint-Suche:** `/api/runs/<id>/checkpoints?scope=picker&q=...&limit=30&offset=0` liefert Treffer seitenweise; der Verlauf nutzt denselben Endpunkt mit `scope=important|all`. `/api/live` bleibt dadurch klein (ca. 100 KB statt mehrerer hundert KB) und wird nur bei neuen Ergebnissen nachgeladen.
- Live-Daten kommen über SSE (`/api/stream`). Stellungen werden serverseitig rekonstruiert; der Browser enthält keine Schachregeln.
- Spielmodus-API: `POST /api/play/new` startet eine Partie (`run_id`, `checkpoint_id`, `human_color` 0/1, `style` best|varied), `GET /api/play/{session_id}` liefert den Stand, `POST /api/play/move` prüft den menschlichen Zug und lässt die KI antworten, `POST /api/play/undo` nimmt den letzten eigenen Zug zurück. Modelle werden im Webprozess auf der CPU geladen und gecacht; 4x4- und 8x8-Checkpoints nutzen getrennte Netzklassen.
- Modellverwaltung: `GET /api/models` liefert alle Läufe mit Dienststatus, `POST /api/runs/<id>/start|stop|pause|resume` steuert den jeweiligen Trainerdienst bzw. die Pause-Marke. Ein gestoppter Lauf bleibt vollständig spielbar; starten setzt am letzten Checkpoint fort. Der Start eines zweiten 8x8-Laufs bei bereits aktivem 8x8-Training wird mit HTTP 409 abgelehnt.
- Menschliches Feedback: `GET /api/human-games` (inkl. Zusammenfassung), `GET /api/human-games/{id}` (Partie, Stellungen, letzte Updates), `POST /api/human-games/{id}/requeue` (Analyse erneut einreihen); beendete Spielmodus-Antworten enthalten `human_game`/`human_game_id`. Die Analyse läuft im aktiven Trainer zwischen den Runden, getrennt von PPO; `configs/chess_aggressive.json` und `configs/chess_strategic.json` bleiben als Rollback-Konfigurationen erhalten, `configs/chess_potential_live.json` ist die aktive Live-Konfiguration des verifizierten Hill-Climb-Kandidaten.

## Daten und Betrieb

SQLite (`data/tinychess.sqlite3`, WAL) speichert Runs, Checkpoints, Metriken, Prüfungsergebnisse, Partien (Zugliste, Agenten, Ergebnis, Reward-Aufschlüsselung), Live-Status, Steuerung, Duell-Aufträge und Löserergebnisse. Checkpoints liegen als `.pt` unter `data/runs/<run>/checkpoints/`. Der Trainer legt alle 24 Stunden einen SQLite-Snapshot unter `data/backups/` ab.

**Retention und Speicher:** Nach jedem neuen Checkpoint werden alte periodische Gewichte automatisch archiviert: erhalten bleiben der beste Checkpoint, alle Meilensteine, Initial- und Feedback-Checkpoints, der neueste Stand, die letzten fünf periodischen Stände, fest gepinnte Benchmark-/Historien-Checkpoints sowie feste Stufen alle 100 Runden (8x8) bzw. 500 Runden (4x4). Archivierte Zeilen bleiben mit `archived=1` für Lernkurve und Prüfungshistorie in der DB, werden aber nicht mehr angeboten und ihre `.pt`-Dateien werden gelöscht. Von den automatischen SQLite-Snapshots bleiben die zwei neuesten; benannte Sicherungen wie `tinychess-pre-strategic-20261222.sqlite3` werden nicht angetastet.

Die optionalen systemd-Vorlagen in `deploy/` erwarten eine Installation in `~/tiny-chess-ai` mit `.venv`. Passe die Pfade vor der Nutzung an. Für den Schnellstart sind keine Dienste nötig.

## GitHub-Repository und ausgewählte Modelle

Öffentliches Repository: https://github.com/017pixel/tiny-chess-ai

Enthalten sind Quellcode, Tests, Configs, Deploy-Units, diese Doku, ausgewählte Benchmark-Ergebnisse (`results/benchmarks/`), die Zusammenfassung der Feedback-Updates (`results/data/summary.json`) sowie im separaten Release-Archiv zehn ausgewählte Checkpoints (`models/`, ca. 283 MB) mit Prüfsummen und Metadaten in `models/manifest.json`:

| Ordner | Checkpoints |
|---|---|
| `models/chess-strategic/` | `it0001` (32 Partien, erste gespeicherte Version), `it0004` (128, früher Meilenstein), `it0110` (3.520), `it1860` (59.520, früherer stabiler Bestwert), **`it2500` (80.000, aktueller stabiler Bestwert)** |
| `models/chess-aggressive/` | `it0110` (3.520, Basis-Checkpoint und Rollback-Version) |
| `models/tiny-4x4/` | je Bestwert der vier abgeschlossenen 4x4-Läufe (`classic`, `aggressive`, `positional`, `win_only`) |

Die ausgewählten Versionen decken Start, frühe Meilensteine, frühere Bestwerte und den aktuellen Bestwert ab; die Retention-Regeln erhalten diese Stufen auch künftig. Die SQLite-Datenbank und die vollständigen Laufdaten unter `data/` sind wegen ihrer Größe nicht Teil des Repos (`.gitignore`) und werden auf dem Forschungsserver weitergeführt.

## Ergebnisse

### 8x8-Schach

Der Lauf `chess-strategic` wurde vom erhaltenen Basis-Checkpoint des Laufs `chess-aggressive` (Checkpoint `it0110`, 3.520 Partien) warm gestartet und lernt mit dem strategischen Reward-Profil sowie getrenntem menschlichem Feedback. Er steht bei Runde 3829 und 122.528 Partien; der Trainingsprozess ist derzeit pausiert. Der Basis-Lauf, seine Bestwerte und die 4x4-Bestwerte bleiben erhalten.

**Benchmark (gleiche Bedingungen, feste Anker, 14 ungesehene Taktikstellungen gegen Stockfish, Seed 1234):**

| Checkpoint | Gesamtnote | Anker random / greedy / Minimax T2 / T3 | Taktik Top-1 / Top-3 | mittlerer CP-Verlust | Patzerquote | Dame-für-Bauer-Patzer |
|---|---|---|---|---|---|---|
| Basis `chess-aggressive-it0110` (3.520 Partien) | 0,2175 | 0,45 / 0,375 / 0,1875 / 0,0 | 0 / 14 · 0 % (Top-3 0 %) | 1.720,6 | 21,4 % | 0 |
| `chess-strategic-it0110` (3.520 Partien, früherer Bestwert) | 0,1800 | 0,575 / 0,3 / 0,0625 / 0,0 | 2 / 14 · 14,3 % (Top-3 28,6 %) | 1.595,4 | 35,7 % | 0 |
| `chess-strategic-it2500` (80.000 Partien, aktueller stabiler Bestwert) | **0,2675** | **0,70 / 0,425 / 0,1875 / 0,0** | 0 / 14 · 0 % (Top-3 28,6 %) | 1.745,1 | 28,6 % | 0 |

Der aktuelle Bestwert `chess-strategic-it2500` liegt im Benchmark um 0,05 über der Basis (0,2675 vs. 0,2175), mit besserer Bilanz gegen Zufall (0,70 vs. 0,45) und Materialgier (0,425 vs. 0,375), gleicher Minimax-T2-Quote und weiterhin schwachen Taktikwerten (kein Top-1-Treffer, 28,6 % Top-3, 28,6 % Patzer, keine Dame-für-Bauer-Patzer). Die taktische Stärke ist also noch klar ausbaufähig. Zwischenstände: `it0004` kam auf 0,2175 (Gesamtnote gleichauf mit der Basis), `it0058` auf 0,1725. Alle Benchmark-Ergebnisse stehen unter `results/benchmarks/` (Kopie; im Betrieb unter `data/benchmarks/`).

**Menschliches Feedback:** Drei echte abgeschlossene 8x8-Partien wurden Stockfish-analysiert und als drei getrennte, begrenzte Updates eingearbeitet (insgesamt 72 Stellungen: 58 Trainingsstellungen, 14 Holdout-Stellungen, 5–7 Schritte je Update). Die Trainingsfehler sanken deutlich (3,68 → 1,22, 4,32 → 1,41 und 3,98 → 0,64), die Trainings-Top-1 stieg auf 84 %, 86 % bzw. 91 %. Der Holdout-Fehler stieg in den ersten beiden Updates leicht (4,26 → 4,86 und 4,34 → 4,79), sank beim dritten Update (3,93 → 3,43), und die Holdout-Top-1 verbesserte sich auf 39 % bzw. 29 %. Wegen der kleinen Holdout-Stichprobe (3–7 Stellungen je Partie) ist die Generalisierung weiterhin nicht gesichert. Neun ältere 4x4-Partien bleiben gespeichert, aber ohne aktiven 4x4-Lauf unanalysiert.

### Tiny Chess 4x4 (abgeschlossen)

**Die Startstellung NRQK ist gelöst:** Der Referenzlöser (Alpha-Beta mit Transpositionstabelle) findet in 42 Sekunden auf Tiefe 15 ein erzwungenes Matt in 8 Zügen für Weiß. Bester Zug ist `b2c3`, die 15-halbzügige Hauptvariante endet mit `b3c4q#` und wurde per Replay geprüft. Die Suche brauchte 1.060.707 Knoten. Damit ist das Spielwertziel bekannt: Weiß gewinnt bei perfektem Spiel; ein perfekter Agent muss als Weiß gewinnen und als Schwarz maximalen Widerstand leisten.

**Beste Checkpoints im Vergleich** (volle Prüfung, Score aus Sicht der KI, Farbtausch je Partie; Stand etwa 42.000 bis 50.000 Partien je Lauf):

| Lauf | Checkpoint | Zufall | Materialgier | Minimax T2 | Minimax T4 | Prüfwert |
|---|---|---|---|---|---|---|
| `classic` | 50.176 Partien | 92 % | 96 % | 50 % | 50 % | 0,680 |
| `positional` | 24.576 Partien | 83 % | 100 % | 100 % | 40 % | 0,804 |
| `aggressive` | 18.432 Partien | 78 % | 89 % | 51 % | 56 % | 0,665 |
| `win_only` | 18.432 Partien | 88 % | 98 % | 75 % | 45 % | 0,741 |

**Beobachtungen zum Reward-Shaping:**

- `positional` (Zentrum, Bauernvorstoß, Schach) ist der stärkste Lauf: Es gewinnt alle 200 Partien gegen Materialgier und alle 100 Partien gegen Minimax T2, auch als Schwarz. Die Partien sind kurz, die Entropie fällt schnell.
- `classic` ist der ausgewogene Allrounder und gewinnt als Weiß praktisch immer, verliert als Schwarz gegen die Anker erwartungsgemäß.
- `aggressive` (doppelte Capture-, hohe Schachboni) spielt den besten Wert gegen Minimax T4, ist aber unruhiger und hat mehr Remis-Phasen.
- `win_only` gewinnt als Einziges fast sicher den Löserzug `b2c3` (96 % am Start), spielt dafür lange passiv auf Remis. Die geformten Läufe bevorzugen an den früheren besten Checkpoints `d2c3` (63 bis 80 %), das sofort mehr Shaping einbringt, aber nicht der Löserzug ist; spätere Checkpoints wandern ebenfalls Richtung `b2c3`.
- Die Lernkurve ist nicht stationär: Einzelne Eröffnungszüge kippen die Prüfwerte (z. B. gewinnt `classic` bei Runde 120 als Weiß plötzlich keine Partie gegen T2, während Greedy bei 99 % bleibt). Das Dashboard hält deshalb den besten Checkpoint fest und zeigt aktuelle und beste Prüfung getrennt.

## Grenzen

- Der `win_only`-Lauf ist die Kontrolle für die Wirkung des Reward-Shapings; die Vergleichsläufe teilen sich eine GPU und laufen mit kleinerem Batch (32 parallel, 128 Partien pro Runde) als `classic` (64 parallel, 256 pro Runde).
- Prüfungen gegen Minimax T4 laufen wegen der Suchkosten mit 40 Partien pro vollem Durchgang; die anderen Anker mit 100 bis 200 Partien.
- Der Modus „Mensch gegen KI“ speichert vollständige Partien und führt sie getrennt vom PPO-Training als begrenztes Stockfish-verifiziertes Feedback zu. Die Wirkung einzelner Partien ist wegen kleiner Holdouts (jede 5. Stellung) statistisch schwach belegt; das Dashboard zeigt die Vorher/Nachher-Werte offen an.
- Der Vergleich im Dashboard gilt Checkpoints desselben Runs; verschiedene Runs werden über die Laufauswahl betrachtet.
