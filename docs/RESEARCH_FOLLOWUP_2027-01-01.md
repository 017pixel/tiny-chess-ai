# TinyChess-Forschungs-Follow-up 01.01.2027: Taktik, Credit-Audit und saubere Holdouts

Status: Offline-Diagnose, Tests und Plan vorbereitet. Auf ausdrücklichen
Folgeauftrag wurde die Web-App auf der Tailscale-Adresse
`https://benjaminsserver.tail6494b7.ts.net:8765/` mit dem aktuellen Stand
neu gestartet und der Arbeitsstand auf GitHub gesichert. Es wurde kein
neuer Trainingsprozess gestartet; der Live-Trainer
`tinychess-trainer-chess-potential.service` lief währenddessen unverändert
weiter und wurde nicht neu gestartet.

## 1. Rahmen und Ausgangslage

Der letzte Hill-Climb-Kandidat `chess-potential-s101-it2050-g524800`
(Partien 524.800, Checkpoint-SHA256
`9acf51d983ada591833504a626dfe1a3356193760ec81f96627e01d407cb74b0`)
verbesserte die einfachen Anker deutlich, blieb aber taktisch schwach:
alte 64er-Diagnostik Top-1 8/64, Top-3 14/64, Patzerquote 84,4 %, keine
Siege gegen Minimax T2/T3. Diese 64er-Liste ist nach wiederholter
Auswertung nur noch Diagnostik, keine blinde finale Holdout-Menge.

Die bestehende Live-Instanz belegt die GPU und die CPU-Rollout-Kapazität.
Eine störungsfreie Trainingsreserve wurde nicht freigegeben; deshalb sind
die Kandidaten-Configs und die Offline-Werkzeuge vorbereitet, aber nicht
gestartet.

## 2. Reward-/Credit-Audit

### 2.1 Potenzial, Vorzeichen und Discount

Das Profil `chess_potential` verwendet ein begrenztes Potenzial
`Phi_W(s) = M * tanh(raw(s) / M)` mit `M = 2.5` (Begrenzung **vor** der
Differenz) und den Komponenten Material, Platzierung, Königssicherheit,
Mobilität, Entwicklung, Bauernstruktur und legale SEE-Hängung. Die
Gewichte für Capture, Check, Taktikmotive und Repeat sind null;
`component_names` enthält für dieses Profil nur die Potenzial-Komponenten.

Für einen Zug von Spieler `i` (Weiß oder Schwarz) gilt mit
`Phi_i = +Phi_W` für Weiß und `Phi_i = -Phi_W` für Schwarz:

```
F_i(s, s') = alpha * (gamma * Phi_i(s') - Phi_i(s))
```

Dabei ist `alpha` der Trainingsfaktor (`alpha_at(games)`), und `gamma` ist
derselbe Halbzug-Discount wie in Returns und GAE. Aus Sicht des Spielers,
der am Zug ist (`Phi_stm`), wechselt nach dem Zug die Seite, also
`Phi_i(s') = -Phi_stm(s')`; damit wird daraus
`F = alpha * (-gamma * Phi_stm(s') - Phi_stm(s))`. Das ist die
Side-to-move-Form, die bei einem Ein-Halbzug-Bellman
`r - gamma * V(next)` äquivalent ist. Pro vollem Zug (zwei Halbzüge)
entspricht das dem Discount `gamma^2`; der Code verwendet durchgehend
den Halbzug-Discount `gamma` (Live-Konfiguration `gamma = 1.0`, wo beide
zusammenfallen).

Terminalzustände haben `Phi = 0` (Matt, Patt, Materialknappheit, 50/75
Züge, Wiederholung). Bei einer künstlichen Ply-Cap-Kürzung wird die
Episode nicht als terminal behandelt: mit `bootstrap_truncation` nutzt die
letzte Transition das normale `gamma * Phi(s') - Phi(s)` und der
Bootstrap-Wert wird mit dem Vorzeichen der dann am Zug befindlichen Seite
in die Negamax-/GAE-Rechnung eingesetzt. ohne Bootstrap gilt der
Terminalrand null.

Negamax-/GAE-Rechnung im Code:

```
G_t   = r_t - gamma * G_{t+1}
delta = r_t - gamma * V(s_{t+1}) - V(s_t)
A_t   = delta_t - gamma * lambda * A_{t+1}
```

Die Tests in `tests/test_research_followup.py` prüfen reale Sequenzen für
Weiß und Schwarz, `gamma = 1.0` und `0.9`, Matt (beide Farben), Patt,
dreifache Wiederholung, Materialknappheit und 50-Züge-Regel. In allen
Fällen gilt am Start `G_0 = -alpha * Phi_W(s_0) + (-gamma)^t * outcome`
und die Potentialsumme ist pfadunabhängig. Ein Knight-Shuffle-Zyklus
(gleiche Stellung nach 4 Halbzügen) liefert bei `gamma = 1` exakt 0
Shaping-Return; erst die dritte Wiederholung wird terminal. Ein
Ply-Cap-Test prüft, dass derselbe Bootstrap-Wert nach gerader Halbzugzahl
mit positivem und nach ungerader Halbzugzahl mit negativem Vorzeichen in
den Weiß-Return eingeht.

### 2.2 FEN- und SEE-Prüfungen

Geprüft wurden unter anderem:

| Prüf-FEN / Sequenz | Befund |
|---|---|
| `8/8/4k3/3N4/2P5/8/8/K7 w - - 0 1` | Schwarzer König bedroht den Springer geometrisch, aber `Kxd5` ist wegen des c4-Bauern illegal; keine Hängung |
| `4k3/4b3/8/2Q5/8/8/8/K3R3 w - - 0 1` | Gefesselter Läufer greift die Dame nur scheinbar an; `_loose_material(Weiß)=0`, Schwarz verliert den Läufer |
| `4k3/2n5/8/3q4/4P3/8/8/4K3 w - - 0 1` | Legales SEE mit Gegenschlag: Bauer schlägt Dame (9), Springer schlägt zurück (1), Netto-Hängung 8 |
| `r1bqkbnr/p1ppQ3/np4pp/5P2/8/PPP5/3P1PPP/RNB1KBNR b KQkq - 0 8` | Schach mit Gegenschach: `Qxe7+` ist legal, Schach bleibt erhalten; Potenzial bleibt endlich und farbsymmetrisch |
| `4k3/8/8/8/8/8/4q3/4K3 w - - 0 1` | Schachstellung mit legalem Königsschlag; Notation der Hängung korrekt |
| `8/8/8/4Q3/8/K7/8/1k6 w - - 0 1` | Matt-in-1: Terminalpotenzial null, Gewinnreward geht an den ziehenden Weiß |
| `8/P7/8/8/8/8/8/k6K w - - 0 1` | Alle vier Unterumwandlungen sind legal und eindeutig kodiert; Damenumwandlung hat höheres Potenzial als Springerumwandlung |

Die Hängungsbewertung nutzt legale Gefangennahmen und eine begrenzte
SEE-Rechnung (maximal sechs Gegenschläge, `board.is_legal` filtert Fesseln
und illegale Königszüge). Sie ist bewusst eine begrenzte statische
Heuristik: Zwischenzüge, Schach-Entgegnungen und mehrzügige Opferfolgen
werden nicht als Motiv belohnt und können von der statischen SEE nicht
vollständig modelliert werden. Es gibt keine unbedingten Capture-, Check-,
Pin- oder Repeat-Boni; ein Opferzug kann negatives Shaping erhalten, wird
aber nicht hart blockiert. Bei `gamma = 1` hängt der Gesamtreturn einer
beendeten Partie ohnehin nur vom Ergebnis und `Phi(s_0)` ab, nicht vom
Opferpfad.

### 2.3 Raw- vs. Clip-Logwerte und Off-Policy-Schutz

PPO berechnet das Verhältnis `ratio = exp(new_logprob - old_logprob)`
immer aus den **rohen** Log-Wahrscheinlichkeiten. Der Clip greift nur in
der Surrogate-Zielfunktion; `approx_kl = (ratio - 1) - log_ratio` und
`clip_frac = mean(|ratio - 1| > clip_eps)` werden auf dem ungeclippten
Log-Verhältnis gemessen. Ein Test mit absichtlich um `log(2)` verschobenen
alten Log-Wahrscheinlichkeiten prüft `ratio = 2`, `clip_frac = 1`,
`approx_kl = 1 - log(2)`, endliche Gradientennorm und unveränderte
Batch-Felder.

Der Trainer verwendet pro Iteration einen frisch gesammelten Batch; es
gibt keinen Replay-Puffer und keine Wiederverwendung alter Rollouts. Ein
Zwei-Iterationen-Test vergleicht die Digest-Werte der gesammelten Batches
mit den an `ppo_update` übergebenen Batches und stellt sicher, dass jede
Iteration genau einen neuen Batch verarbeitet.

### 2.4 PPO-Monitoring erweitert

`ppo.py` und `trainer.py` erfassen jetzt zusätzlich zu Policy-Loss,
Value-Loss, Entropie, approx-KL und Clip-Fraction:

- `grad_norm` (Norm vor dem Gradienten-Clipping),
- `return_mean`, `return_std`,
- `advantage_mean`, `advantage_std` (vor der Normalisierung),
- `log_ratio_mean`, `log_ratio_max_abs` (rohe Log-Ratio-Diagnostik),
- `samples_per_sec` (bereits vorhanden, nun zusammen mit `plies_per_sec`).

Die Werte landen in `metrics.extra_json`; die Live-Konfiguration wurde
nicht verändert oder neu gestartet. Es wurden keine Hyperparameter-Sweeps
gestartet.

## 3. Taktisches Start-Curriculum (Plan und Offline-Modul)

### 3.1 Modul

`tinychess/chess8/tactical_curriculum.py` implementiert:

- Laden und Validieren von Trainings- und Entwicklungs-Pools im
  JSONL(.gz)-Format; Deduplizierung über kanonische FEN.
- Stufe 0 (elementar): synthetische Endspiele/Matt-in-1/Rückschläge plus
  Train-Split-Motive `mate_in_1`, `hanging_piece`, `endgame`.
- Stufe 1 (schwerer): `mate_in_2`, `fork`, `pin_skewer`,
  `sacrifice_deflection` und ruhige/strategische Kontrollen (`control`).
- Adaptive Startverteilung: 70 % reguläre Vollpartien mit
  deterministischem Farbtausch (Paarung über `games_played // 2`) und
  30 % taktische Starts; taktische Starts setzen den Lernenden auf die
  am Zug befindliche Löserseite. Gegnerantworten in Mehrzugaufgaben
  entstehen ausschließlich durch den normalen PPO-Gegnermix (Snapshot-Pool,
  Greedy/Minimax2-Anteile), nie durch einen vorgegebenen Lösungshinweis.
- Entwicklungs-Gate: Zwei aufeinanderfolgende Dev-Checks mit
  Solve-Rate > 80 % heben die Stufe an; eine Rate < 50 % setzt
  `reinforce_old` und erhöht den Anteil der einfachen Vorgängerstufe.
  Normale Vollpartien bleiben immer die Mehrheit (maximal 30 % taktische
  Starts). Der Dev-Check nutzt nur den Trainings-/Dev-Split, nie die finale
  Holdout-Menge und keine Engine-Inferenz im neuronalen Pfad.
- Persistenter Zustand (`stage_index`, `consecutive_success`,
  `reinforce_old`, Historie) wird in den Metriken gespeichert und beim
  Resume wiederhergestellt.
- Optionaler separater Ablationszweig mit Engine-/Tablebase-gestützten
  Trainingslabels ist nur als spätere, klar ausgewiesene Variante geplant;
  die Hauptvariante bleibt reines PPO mit echten Positionsergebnissen als
  Return, ohne Stockfish-Labels im Training und ohne Engine im neural-only
  Eval.

### 3.2 Matched Control und Curriculum-Variante

Beide Configs starten vom selben eingefrorenen Gewichtsstand
`it2050-g524800`, mit demselben Seed `20270101`, derselben Partienzahl
(`max_iterations = 800`, 256 Partien je Iteration = 204.800 Partien),
denselben PPO-Hyperparametern, derselben Bewertungsfrequenz und demselben
Gegnermix (`baseline_prob = 0.35`, `self_play_prob = 0.30`). Der einzige
Unterschied ist die Startverteilung:

- `configs/research/control_potential_524k.json`: 100 % reguläre
  Vollpartien mit Farbtausch, Potenzial-Shaping, kein taktisches
  Start-Curriculum.
- `configs/research/curriculum_potential_524k.json`: 70 % reguläre
  Vollpartien mit Farbtausch, 30 % adaptive taktische/Endspiel-Starts.

Getrennte `data_dir`-Pfade und spätere getrennte Run-IDs:
`research-control-524k-20270101` bzw.
`research-curriculum-524k-20270101`. Die Configs sind **nicht gestartet**.
Ein Startbefehl (erst nach Freigabe und freier, störungsfreier
Rechenkapazität) wäre:

```bash
python3 -m tinychess.cli train --config configs/research/control_potential_524k.json \
  --run-id research-control-524k-20270101
python3 -m tinychess.cli train --config configs/research/curriculum_potential_524k.json \
  --run-id research-curriculum-524k-20270101
```

Vor dem Start müssen die Artefakte aus Abschnitt 4 erzeugt sein; der
Curriculum-Lauf bricht sonst mit fehlender Datei ab. `human_feedback` ist
in beiden Research-Configs ausgeschaltet, damit kein externer
Stockfish-Feedbackpfad die Kontrolle verfälscht.

## 4. Saubere Daten und neue Tests

### 4.1 Lichess-Puzzle-Splits

Quelle: <https://database.lichess.org/#puzzles>, Datei
`lichess_db_puzzle.csv.zst`, Snapshot 2026-12-01, Lizenz
**CC0 1.0 Universal (public domain dedication)**. Verarbeitet mit
`scripts/research_build_puzzle_splits.py` (Seed 20270101).

Filter: Rating 600 bis 2000, Popularität >= 95, mindestens 2000
Partien. Aus 6.217.718 CSV-Zeilen blieben nach Filter, Legalitätsprüfung
und Diagnostik-Guards **485.738** gültige Puzzles. Die Datei ist
311.006.374 Bytes (297 MiB) groß; Quell-Hash
`5ca83388981ff2f480ebc2e18f532bef820ec89312ec0583cd5c19a9d52ef12a`;
alle Artefakt-Hashes stehen in
`data/research/followup-20270101/metadata.json`.

Gruppierung und Split:

- Kanonische FEN enthält Stellung, Seite, Rochaderechte und
  En-passant-Feld; Halbzug-/Vollzugzähler werden ignoriert.
- Spiegelung (Farbe + Rank) und Figurenplatzierung sind Teil desselben
  Gruppen-Schlüssels; zusätzlich werden alle Stellungen der Lösungslinie
  sowie die normalisierte Quell-Game-ID aus `GameUrl` verbunden.
- Union-Find-Komponenten erhalten einen deterministischen Gruppen-Hash;
  der Split wird per SHA-256 aus Seed und Gruppen-Hash gezogen
  (80 % Train, 10 % Dev, 10 % Final).
- Guards entfernen alle bekannten 64er-Diagnostik-Positionen, die
  14er-Dev-Taktik, die 32 Evaluationseröffnungen und die bisherigen
  Curriculum-Starts inklusive Spiegelungen/Platzierungen/Quellspielen.
- Die Lichess-FEN wird vor dem ersten Gegnerzug interpretiert:
  `Moves[0]` wird ausgeführt, erst die daraus entstehende Stellung ist die
  Solver-Stellung (`fen_after_setup`); `user_moves` sind die ungeraden
  Moves-Einträge.

Ergebnis (vollständiger Lauf):

| Artefakt | Inhalt | Hash (SHA256) |
|---|---|---|
| Split-Manifest `manifests/split_manifest.jsonl.gz` | 485.738 Puzzles mit Split, Gruppe, Motiv, Schwierigkeit, Phase, Farbe | `97178433df7bc904cfe540faf5ade0825f16b2e870e0026a861aa613f46a2d8c` |
| Finale Holdout `artifacts/final_holdout.json` | 640 Positionen (512 taktisch + 128 Kontrollen), eingefroren, nicht ausgewertet | `6191da236d95d54b1b4e72862aadd77b59d81a12d6b79a9f43b755a8602e3e44` |
| Dev-Pool `artifacts/dev_pool.jsonl.gz` | 2000 Positionen für Entwicklung/Diagnose | `0824c88e207f6c5e0a54876a271980c833e2abfb7f2332a520776aa8a1b5d82f` |
| Train-Curriculum-Pool `artifacts/train_curriculum_pool.jsonl.gz` | 6000 Positionen aus dem Train-Split | `e1c586038d4c2622660326907b3b0afa34ff73d6f7c2509cdb6799f06abdb16a` |

Split-Größen des gefilterten Pools: Train 387.977, Dev 49.024, Final
48.737. Die finale Holdout enthält 640 Positionen: 512 taktische
(`fork` 84, `mate_in_1` 84, `mate_in_2` 84, `hanging_piece` 84,
`pin_skewer` 76, `sacrifice_deflection` 72, `endgame` 28) und 128
nicht-taktische Kontrollen; Difficulty lower/upper 322/318; Phase
opening/middlegame/endgame 224/226/190; Farbe Weiß/Schwarz 320/320.
Der Train-Pool verteilt sich auf 2035 elementare (Stufe 0, inklusive
synthetischer Starts) und 3996 schwerere Starts (Stufe 1); der Dev-Pool
enthält 2000 Puzzles. Die finale Holdout ist als `frozen: true` markiert
und wurde weder für Training, Curriculum-Auswahl noch Checkpoint-Selektion
verwendet. Eine Auswertung auf der finalen Holdout ist nur einmalig für
einen ausgewählten, eingefrorenen Kandidaten vorgesehen.
`scripts/research_validate_splits.py` bestätigte alle Hashes, Zählungen,
Legalität der Setup-/Lösungszüge, Split-Zuordnung und Gruppen-Disjunktheit
(`"ok": true, "errors": []`).

### 4.2 Evaluationsprotokoll

`tinychess/chess8/puzzle_eval.py` und `scripts/research_eval_puzzles.py`
implementieren eine deterministische, neural-only Bewertung:

- Stockfish 16 (`/usr/games/stockfish`) als Eval-Oracle mit festen
  Einstellungen (`Threads=1`, `MultiPV=1`, feste Tiefe oder festes
  Knotenbudget; Default Tiefe 12). Stockfish liefert keine Züge an das
  Modell, sondern nur Bewertung von CP-Verlust, Mattfällen und
  äquivalenten Alternativzügen.
- Top-1: deterministischer maskierter Argmax am Solverzug.
- Top-3: erwarteter Lösungszug oder ein Stockfish-äquivalenter Zug
  (CP-Verlust <= 50 oder erzwungenes Matt bleibt erhalten) unter den
  Top-3.
- Ganze Lösungssequenz: Top-1 an jedem Solverzug der veröffentlichten
  Linie; alternative gleichwertige Züge werden über den Oracle akzeptiert;
  Gegnerantworten folgen der veröffentlichten Linie. Zusätzlich wird die
  exakte Linie getrennt ausgewiesen.
- CP-Verlust: `max(0, best_cp - candidate_cp)` aus fester Oracle-Tiefe;
  Median und Mittel getrennt für Nicht-Matt-Fälle.
- Mattfall: Stellung mit erzwungenem Matt für die Solverseite; ein Zug,
  der kein Matt mehr erzwingt, zählt als `mate_miss` (getrennt von der
  Patzerquote).
- Patzer: Nicht-Matt-Stellung mit CP-Verlust > 200 (oder Zug ins
  erzwungene Gegnermatt); Quote nur über Nicht-Matt-Stellungen.
- Illegale Züge: werden durch Maske und harte Prüfung ausgeschlossen und
  als Zähler ausgewiesen (Ziel 0).
- Berichterstattung je Bucket (Motiv, Schwierigkeit, Phase, Farbe) mit
  rohen Zählern und Quoten sowie gepaarten Bootstrap-95-%-CIs über
  identische Puzzle-IDs.

Ein Smoke-Lauf des Harness auf 4 Dev-Positionen mit Tiefe 8 lief
fehlerfrei (Output `/tmp/opencode/puzzle_smoke.json`, nicht als Ergebnis
gedacht). Die finale Holdout wurde nicht ausgewertet.

### 4.3 Vorab codifizierte Erfolgshypothese

Bezugspunkt ist der eingefrorene Kandidat `it2050-g524800` auf der
**neuen finalen Holdout** (640 Positionen, 512 taktische + 128
nicht-taktische Kontrollen). Ein neuer Kandidat gilt nur dann als
Fortschritt, wenn alle folgenden Bedingungen erfüllt sind; andernfalls
wird der Punkt als nicht erreicht berichtet:

1. Top-1 mindestens +10 Prozentpunkte besser als `it2050` (praktisches
   Ziel) und gepaartes 95-%-CI der Differenz vollständig > 0.
2. Patzerquote mindestens 10 Prozentpunkte niedriger; gepaartes 95-%-CI
   der Differenz vollständig < 0.
3. Top-3 und ganze Lösungssequenz nicht schlechter: Punktdifferenz >= 0
   und untere 95-%-CI nicht unter -5 Prozentpunkte
   (Nichtunterlegenheitsmarge).
4. Random und Materialgier: höchstens 5 Prozentpunkte Regression im
   gepaarten Score gegenüber `it2050`; untere 95-%-CI nicht unter -5
   Prozentpunkte.
5. Minimax T2: mindestens ein reproduzierbarer Sieg und Score oberhalb
   des bisherigen etwa 7 %; mit 200 Partien und einem zweiten vorab
   festgelegten Seed als Replikation zu prüfen.
6. Minimax T3: mindestens auf dem bisherigen Niveau (Score >= 0,10 in
   100 Partien; keine Verschlechterung der gepaarten Bilanz).

Die Bedingungen sind eine Hypothese, kein gemessenes Ergebnis. Es wurde
kein Kandidat anhand der finalen Holdout ausgewählt.

### 4.4 Battles

`scripts/research_battles.py` führt gepaarte, rein neuronale Duelle mit
den festen 32 Eröffnungspaaren, Farbtausch, `max_plies = 200`, ohne Suche
und ohne Epsilon aus. Standardzahlen: Random 300, Materialgier 300,
Minimax T2 200, Minimax T3 100; direkte Duelle gegen gespeicherte
Checkpoints (z. B. `it2050` und `it13120`) mit 200 Partien. Jeder Eintrag
enthält W/D/L, `win_rate = W/N`, `score = (W + 0.5D)/N`,
`ply_cap_draws`, `real_draws` und die konservativen 95-%-CIs getrennt.
Ein Smoke-Lauf mit je 2 Partien und Cap 4 prüfte nur die Ausgabe; die
echten Battles wurden nicht gestartet. Es werden ausschließlich relative
Anker-/Duell-Elo-Werte berichtet, keine menschliche oder FIDE-Elo.

## 5. Tests, Host und Live-Schutz

- Neue Audit-/Forschungs-Tests:
  `tests/test_research_followup.py` (15 Tests) decken Potenzial-Telescoping,
  Terminalfälle, Ply-Cap-Bootstrap-Vorzeichen, SEE/FEN-Fälle,
  Raw-vs-Clip-Logratio, Gradienten-/Return-Monitoring, frischen
  On-Policy-Batch, Win%-/Score-/Real-Draw-Trennung, Curriculum-Gates,
  Dev-Evaluator, Collector-Farbtausch sowie Puzzle-Eval-/Split-Helfer ab.
- Vollständige Suite: **73 passed** (58 bestehende + 15 neue Tests; nur
  die bekannten NVML-Warnungen). `python3 -m compileall -q tinychess
  scripts tests` und `git diff --check` sind sauber.
  `scripts/research_validate_splits.py` validiert alle erzeugten Splits
  und Curriculum-Pools mit `ok: true`.
- Host: Titan (`benjaminsserver`), 2x Intel Xeon Gold 6150 (72 logische
  CPUs), 188 GiB RAM, NVIDIA Tesla T4 mit 16,7 GB, Python 3.12.3,
  Torch 2.10.0+cu128; NVML-Warnung wegen bekanntem Treiber-/Library-
  Mismatch, CUDA funktioniert.
- Live-Dienst `tinychess-trainer-chess-potential.service`: aktiv und
  unverändert; `tinychess-trainer-chess-strategic.service`: inaktiv als
  Rollback; `tinychess-web.service`: aktiv, HTTP 200 auf
  `127.0.0.1:8765` und über
  `https://benjaminsserver.tail6494b7.ts.net:8765/`. Für die
  Tailscale-Live-Version wurde ausschließlich der Webdienst neu gestartet;
  der Trainerprozess behielt dieselbe PID und wurde nicht unterbrochen.
  Keine Live-DB-Schreibung durch dieses Follow-up.

## 6. Reproduktion

```bash
# 1. Puzzle-Split neu erzeugen (Quelle extern herunterladen, z.B. nach /tmp/opencode/lichess)
python3 scripts/research_build_puzzle_splits.py \
  --source /tmp/opencode/lichess/lichess_db_puzzle.csv.zst \
  --out-dir data/research/followup-20270101 \
  --seed 20270101 --min-rating 600 --max-rating 2000 \
  --min-popularity 95 --min-plays 2000 \
  --final-size 640 --dev-size 2000 --train-size 6000

# 2. Artefakte validieren, Offline-Audit und Tests
python3 scripts/research_validate_splits.py --out-dir data/research/followup-20270101
python3 -m pytest -q tests/test_research_followup.py
python3 -m pytest -q

# 3. Dev-Diagnose des Evaluationsharness (niemals final für Tuning)
python3 scripts/research_eval_puzzles.py \
  --dataset data/research/followup-20270101/artifacts/dev_pool.jsonl.gz \
  --purpose dev --limit 100 --oracle-depth 12 \
  --checkpoint baseline=data/candidates/potential-s101/runs/chess-potential-s101/checkpoints/chess-potential-s101-it2050-g524800.pt \
  --checkpoint candidate=<checkpoint.pt> \
  --output results/research-20270101/dev-eval.json

# 4. Einmalige finale Bewertung eines eingefrorenen Kandidaten
python3 scripts/research_eval_puzzles.py \
  --dataset data/research/followup-20270101/artifacts/final_holdout.json \
  --purpose final --oracle-depth 12 \
  --checkpoint it2050=data/candidates/potential-s101/runs/chess-potential-s101/checkpoints/chess-potential-s101-it2050-g524800.pt \
  --checkpoint candidate=<checkpoint.pt> \
  --output results/research-20270101/final-eval.json

# 5. Battles
python3 scripts/research_battles.py \
  --checkpoint candidate=<checkpoint.pt> \
  --duel it2050=data/candidates/potential-s101/runs/chess-potential-s101/checkpoints/chess-potential-s101-it2050-g524800.pt \
  --duel it13120=data/runs/chess-strategic/checkpoints/chess-strategic-it13120-g419840.pt \
  --games-random 300 --games-greedy 300 \
  --games-minimax2 200 --games-minimax3 100 --duel-games 200 \
  --output results/research-20270101/battles.json
```

## 7. Offene Punkte

- Kein neuer Trainingslauf gestartet; die Research-Configs warten auf
  ausdrückliche Freigabe und eine störungsfreie Rechenreserve.
- Finale Holdout ist eingefroren und unausgewertet; die einmalige
  Endbewertung erfolgt erst für einen nach festen Dev-/Ankerkriterien
  ausgewählten Kandidaten.
- Die eigentliche taktische Verbesserung ist noch nicht trainiert oder
  belegt. Der Engpass bleibt die neuronale Taktik, insbesondere
  Matt-in-2, Minimax T2/T3 und die Patzerquote.
- SEE bleibt eine begrenzte statische Heuristik (maximal sechs
  Gegenschläge, keine Zwischenzug-Suche); eine spätere Verbesserung müsste
  als eigene Ablation gegen die Potenzial-Baseline getestet werden.
- Der Arbeitsstand wurde auf ausdrücklichen Folgeauftrag auf `main` auf
  GitHub gesichert. Der Trainer läuft weiter mit dem bereits geladenen
  Code und wurde nicht neu gestartet; neue Defaults sind
  abwärtskompatibel. Der Webdienst läuft mit dem aktuellen Stand auf der
  Tailscale-Adresse.

## 8. Quellen

- PPO: <https://arxiv.org/abs/1707.06347>
- Potential-based shaping (Ng, Harada, Russell 1999):
  <https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf>
- Mehr-Agenten-Shaping: <https://arxiv.org/abs/1401.3907>
- GAE: <https://arxiv.org/abs/1506.02438>
- AlphaZero-artiges Training von Puzzle-Starts (Zahavy et al.):
  <https://arxiv.org/abs/2308.09175>
- Reverse Curriculum (Florensa et al.):
  <https://proceedings.mlr.press/v78/florensa17a.html>
- Lichess Puzzle-Datenbank: <https://database.lichess.org/>
- Searchless Chess: <https://github.com/google-deepmind/searchless_chess>
- Fastchess (gepaarte Tests): <https://github.com/Disservin/fastchess>
