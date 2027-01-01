# TinyChess AI 8x8: 12-Stunden-Hill-Climb am 31.12.2026

Host: `benjaminsserver` (Titan), Projekt `/home/bbecker/tini_chess_ai`, Repo
`017pixel/tiny-chess-ai`, Start 31.12.2026 12:02 UTC, hartes Ende
01.01.2027 00:02 UTC. Kein GitHub-Push, keine Datenlöschung, keine
Änderung an anderen Diensten.

## 1. Baseline (vor Änderungen)

- Git: `main` bei `dd5cbdf`, Arbeitsbaum sauber.
- Live-Dienst: `tinychess-trainer-chess-strategic.service` (User-Unit,
  `/usr/bin/python3 -m tinychess.cli train --config configs/chess_strategic.json
  --run-id chess-strategic`), seit 30.12.2026 16:39 UTC, zuletzt ca. 6,5 bis
  8,0 Spiele/s auf einer CPU-Hauptlast mit CUDA-Inferenz.
- Web: `tinychess-web.service` auf `127.0.0.1:8765`, HTTP 200.
- Lauf `chess-strategic`: 437.088 Partien, Iteration 13.659, 4x4-Läufe
  (`tinychess-classic/-aggressive/-winonly/-positional`, je 500 Partien) und
  `chess-aggressive` (40.256 Partien) sowie 4x4- und 8x8-Historie erhalten.
- Stabiler Bestwert in der DB: `chess-strategic-it13120-g419840`
  (Iteration 13.120, 419.840 Partien, `eval_composite=0.33`,
  `eval_composite_lb=0.20974`). Letzter Stand bei Pause:
  `chess-strategic-it13659-g437088`. README nannte noch `it2500` als Bestwert;
  die DB war aktueller.
- Letzte 200 Trainingsrunden (vor Pause): 7,08 Spiele/s, 85,1 % Remis,
  3,9 % Weiß-Siege, 11,1 % Schwarz-Siege, mittlere Partielänge 164,1 Halbzüge,
  Entropie 1,125, approx. KL 0,043, Clip-Anteil 0,168, Value-Loss 0,034,
  Alpha 0,03.
- Abschlüsse über den ganzen Lauf: 234.627 Ply-Cap (53,7 %), 94.904 Matt,
  59.073 unzureichendes Material, 26.688 Patt, 21.723 Dreifachwiederholung,
  73 Fünfzig-Züge-Regel. Die hohe Ply-Cap- und Remisquote war ein zentraler
  Befund.
- Checkpoints und DB vor Eingriff gesichert:
  `data/backups/pre-hillclimb-20261231-120359.sqlite3` (konsistenter
  SQLite-Backup, 1,83 GB) und `data/backups/hillclimb-20261231/` (it13120,
  it13600, it13659, it2500, aggressive-it0110, resume_state).
- Der Live-Trainer wurde am Checkpoint geordnet gestoppt, damit GPU und
  Evaluierung fair und exklusiv genutzt werden. Die Webapp blieb erreichbar.
  Rollback: `systemctl --user start tinychess-trainer-chess-strategic.service`.

### Direkte Anker-Turniere (gepaarte Eröffnungen, Farbtausch, 200 Halbzüge)

| A gegen B | Partien | A-Score (95-%-Wilson) | A-Siege/Remis/Niederlagen | mittlere Halbzüge |
|---|---:|---:|---:|---:|
| Zufall gegen Materialgier | 1536 | 0,3568 [0,3332, 0,3811] | 1 / 1094 / 441 | 150,8 |
| Zufall gegen Minimax T2 | 128 | 0,000 | 0 / 0 / 128 | 46,1 |
| Materialgier gegen Minimax T2 | 128 | 0,0234 [0,0080, 0,0666] | 0 / 6 / 122 | 49,4 |
| Minimax T2 gegen Minimax T3 | 32 | 0,0469 [0,0109, 0,1800] | 0 / 3 / 29 | 62,8 |

Damit ist die Ankerreihenfolge klar: Zufall < Materialgier < Minimax T2 <
Minimax T3. Zufall verliert deutlich gegen Materialgier (rund 106 relative
Elo-Punkte Abstand); die höhere Zufalls-Linie im Dashboard ist nur dadurch
bedingt, dass jede Elo-Linie relativ zu einem anderen, unterschiedlich
starken Anker berechnet wird. Die UI erklärt das jetzt ausdrücklich und
nennt die Linie „Elo relativ".

### Bestehender Checkpoint auf neuer gepaarter Evaluierung

`chess-strategic-it13120` (bisheriger DB-Bestwert), 32 feste Eröffnungen,
300/300/50/10 Partien, Seed 20261231, 200 Halbzüge, feste Zugwahl:

| Gegner | Partien | S / R / N | Score | 95-%-Intervall | relatives Elo (95-%-Intervall) |
|---|---:|---:|---:|---:|---:|
| Zufall | 300 | 78 / 221 / 1 | 0,6283 | [0,5723, 0,6811] | +91 [+51, +132] |
| Materialgier | 300 | 4 / 256 / 40 | 0,4400 | [0,3849, 0,4966] | −42 [−81, −2] |
| Minimax T2 | 50 | 0 / 2 / 48 | 0,0200 | [0,0000, 0,1050] | −676 [−798, −372] |
| Minimax T3 | 10 | 0 / 0 / 10 | 0,0000 | [0,0000, 0,2775] | −511 [−511, −166] |

Gesamtnote 0,2103 (konservative Untergrenze 0,1821). Dev-Taktik (14
Stellungen, Stockfish Tiefe 8): Top-1 1/14, Top-3 1/14, mittlerer
CP-Verlust 441,9, Patzerquote 42,9 %. Unabhängiges 64er-Holdout (nur
Baseline-Messung, nicht zur Auswahl verwendet): Top-1 7/64 (10,9 %),
Top-3 26,6 %, Patzerquote 84,4 %.

Hinweis: Die alten README-Zahlen (it2500, 14 Taktikstellungen, andere
Partienzahlen) sind historische Werte unter anderem Testprotokoll und nicht
mit dieser gepaarten Messung identisch. Die neue Messung zeigt, dass der
Live-Bestwert gegen Zufall klar über 50 % liegt, gegen Materialgier aber
unter 50 % (95-%-Obergrenze 0,4966) und gegen Minimax T2 fast immer verliert.

## 2. Gefundene und behobene Probleme

1. **Reward-Breakdown vs. Training:** `reward_from_features` klippte den
   gesamten Rohreward auf ±2,5, gab aber ungeklippte Komponenten zurück.
   Jetzt werden die Komponenten proportional zum geklippten Reward
   attributiert; `sum(net) == reward_white` gilt exakt. `raw_net` bleibt
   getrennt für Diagnose sichtbar.
2. **Falsche „hängende" Figuren:** `_loose_material` nutzte geometrische
   Angreifer/Verteidiger inklusive König und gefesselter Figuren. Jetzt
   werden legale Schlagzüge mit begrenzter SEE-ähnlicher Austauschrechnung
   verwendet. Tests: verteidigter Springer neben dem König und gefesselter
   Läufer, der die Dame „angreift", erzeugen keine falsche Drohung.
3. **Belohnungsdesign:** Neues Profil `chess_potential` mit begrenztem
   Potenzial Φ (Material 1/3,2/3,3/5/9, Stellung, Königssicherheit,
   Beweglichkeit, Entwicklung, Bauernstruktur, SEE-geprüfte
   Figurensicherheit). Φ wird vor der Differenz per `2,5*tanh(...)` auf
   ±2,5 begrenzt; Endzustände haben Φ=0; Abschlag/Signale werden mit
   alternierender Negamax-Perspektive verbucht. Altes `chess_strategic`
   bleibt erhalten.
4. **GAE und Trunkierung:** Optionales alternierendes GAE(λ=0,95) mit
   Bootstrap nur bei Ply-Cap-Trunkierung (nicht bei echtem Matt/Remis),
   exakte Monte-Carlo-Returns bleiben Default für alte Läufe. Tests prüfen
   Vorzeichen, Bootstrap-Unterschied und Potential-Invarianz.
5. **MatchRunner/Policy:** Stiller Fallback auf `legal[0]` entfernt;
   illegale oder maskierte Aktionen brechen mit Fehler ab. Sampling nutzt
   in Evaluierungen einen deterministischen Generator; Seeds werden
   tatsächlich verwendet. Checkpoint-Duelle sind deterministisch (argmax)
   auf denselben gepaarten Eröffnungen.
6. **Evaluation:** Feste 32 Eröffnungen mit Farbtausch, feste Seeds pro
   Anker unabhängig von der Iteration, 95-%-Intervalle als konservative
   Hülle aus gepaartem Bootstrap über Eröffnungspaare und Wilson.
   Abschlussarten (inkl. Ply-Cap) werden separat gespeichert und im
   Dashboard angezeigt.
7. **Reproduzierbarkeit:** Python-, NumPy-, Torch- und Collector-RNG werden
   beim Checkpoint gespeichert und beim Resume wiederhergestellt.
8. **Menschliches Feedback:** Begrenztes Neben-Update bleibt erhalten;
   zusätzlich zum Holdout innerhalb einer Partie gibt es einen strengeren
   Holdout aus anderen Partien desselben Laufs (Rollback bei Verschlechterung).
9. **Performance:** Die alte Stellungsbewertung war der Flaschenhals
   (Profilierung: ca. 4,7 s von 6,4 s für 32 Partien in
   `apply_move_to_env`/`position_parts`, GPU-Forward nur ca. 0,6 s). Die
   SEE-basierte Bewertung ist schneller; ein Multi-Prozess-Rollout-Pool mit
   8 GPU-Workern, Shared-Memory-Gewichten und 256 Partien pro Runde hebt den
   Durchsatz auf ca. 22 bis 27 Spiele/s inklusive PPO-Update (ca. 1.900 bis
   2.450 Trainingssamples/s, ca. 2.800 bis 3.200 Halbzüge/s). Ein aktiver
   8x8-Trainer bleibt erhalten.
10. **Curriculum-Startstellungen im Web-Playback:** Partien aus
    Trainings-Endspielen/Mattstellungen starten nicht von der Grundstellung.
    Die Start-FEN wird jetzt im Reward-Breakdown gespeichert und das
    Web-Playback startet von dort; ein Test prüft die API-Wiedergabe einer
    Matt-in-1-Trainingspartie.
11. **Snapshot-Batching im Rollout:** Gegner-Snapshots wurden pro Partie als
    eigene `policy_id` geführt. Dadurch lief jede Snapshot-Partie als eigener
    Forward-Pass mit Batch-Größe 1. Jetzt werden alle Partien mit demselben
    Snapshot-Label gemeinsam gebatcht (`snapshot:<label>`); ein Test prüft die
    Gruppierung. Im Rollout-Benchmark stieg der Sammeldurchsatz mit 8
    GPU-Workern dadurch von ca. 16–23 auf 27–46 Spiele/s.
12. **PPO-Speicher und parallele CUDA-Caches:** Die Legal-Action-Maske wurde
    bisher als volles `n × 20480`-Bool-Tensor auf CPU und GPU materialisiert
    (bei ca. 24.000 Samples rund 570 MB pro Prozess). Jetzt bleibt sie gepackt
    (`uint8`, 8× kleiner) und wird nur pro Minibatch auf dem Gerät entpackt;
    nach jedem PPO-Update wird der CUDA-Cache freigegeben. Das senkt den
    GPU-Speicherbedarf paralleler Trainer deutlich und vermeidet OOM beim
    gleichzeitigen Betrieb mehrerer Kandidaten.
13. **Resume-Kontinuität:** Beim Resume wurden der Curriculum-Stage und die
    letzten Evaluationswerte nicht wiederhergestellt; außerdem schlug die
    RNG-Wiederherstellung unter CUDA fehl, weil `torch.load(map_location=
    "cuda")` die gespeicherten CPU-RNG-Bytetensoren auf die GPU verschob.
    Beides ist behoben (RNG-Tensoren werden vor dem Setzen auf CPU bewegt;
    Curriculum-Stage und letzte Eval-Scores kommen aus der DB). Tests decken
    den CUDA-RNG-Fall ab.
14. **Parallele Kandidatenläufe:** Statt eines einzelnen Trainers laufen
    jetzt drei unabhängige Kandidaten gleichzeitig auf getrennten DBs/Checkpoint-
    Pfaden: Hauptlauf `chess-potential-s101` (8 CUDA-Worker),
    Win-only-Kontrolle `chess-winonly-s101` (8 CPU-Worker) und Seed-202
    `chess-potential-s202` (8 CPU-Worker). 16 CPU-Worker je Kontrolllauf
    wurden getestet, verursachten aber CPU-/Bandbreitenkonkurrenz und senkten
    den Gesamtdurchsatz von ca. 41 auf 33 Spiele/s; 8 CPU-Worker je Lauf sind
    der stabile Kompromiss. Der Hauptlauf bleibt auf der GPU, die beiden
    anderen Läufe nutzen die freien CPU-Threads.

### Messumgebung und Performance

Titan: 72 logische CPUs, 188 GiB RAM, Tesla T4 mit 16,7 GB sichtbarem
Speicher über PyTorch/CUDA (Start: 320 GB frei auf `/`). `nvidia-smi` meldete
wegen eines NVML-Versionsmismatches (Kernelmodul 580.196.07, Nutzerbibliothek
580.196.11) einen Fehler; CUDA in PyTorch funktionierte. Treiber, Lüfter,
Temperatur oder Taktung wurden nicht verändert. Während des Rollout-Pools:
ca. 6 GB GPU-Speicher belegt, ca. 1,5 GB RSS je Worker, ca. 19 bis 20 GB
Host-RAM gesamt, ca. 4 CPU-Kerne ausgelastet. Ein aktiver 8x8-Trainer.

| Messung | Vorher (Live-Lauf, letzte 200 Runden) | Nachher (Pilot 1, inkl. PPO) |
|---|---:|---:|
| Spiele/s | 7,1 | 25 bis 27 |
| Trainingssamples/s | ca. 700 | 2.100 bis 2.450 |
| Halbzüge/s (alle Züge) | ca. 1.160 | ca. 2.900 bis 3.200 |
| Profil-Hotspot | `position_parts`/`_loose_material` ca. 4,7 s von 6,4 s für 32 Partien | SEE-basierte Bewertung ca. 0,22 ms/Aufruf; Multi-Prozess-Rollout |
| PPO-Update | im 1-Prozess-Pfad | ca. 4 bis 6 s je 256 Partien (2 bis 3 Epochen) |

### Parallelisierungs-Benchmarks (31.12.2026, isolierte Rollout-Probe)

Gemessen mit `scripts/hillclimb_bench_rollout.py` bzw. dem gleichwertigen
Rollout-Pool, ohne PPO-Update, 256 bzw. 512 Partien je Messrunde, 32
Parallelpartien je Worker, Seed 101, feste GPU-freie bzw. CUDA-Worker. Die
Werte sind Sammelraten (Spiele/s), keine Gesamttrainingsrate inkl. PPO.

| Konfiguration | Runde 1 | Runde 2 (eingeschwungen) | Hinweis |
|---|---:|---:|---|
| 8 CUDA-Worker, 256 Partien/Worker-Runde, 32 parallel | 27,3 | **46,1** | GPU-Standard für den Hauptlauf; ca. 2,3 GB GPU-Speicher im Probeaufbau |
| 16 CUDA-Worker, 256 Partien/Runde, 16 parallel/Worker | 19,3 | 32,1 | schlechter als 8 Worker, weil die Batchgröße pro Worker halbiert wird |
| 16 CUDA-Worker, 512 Partien/Runde, 32 parallel/Worker | 34,5 | 54,2 | etwas höher, aber PPO-Batchgröße verdoppelt sich; nicht für faire Vergleiche gewählt |
| 8 CPU-Worker, 256 Partien/Runde, 32 parallel | 12,4 | **14,3** | nach Snapshot-Batchung |
| 16 CPU-Worker, 256 Partien/Runde, 16 parallel/Worker | 15,6 | **18,8** | einzeln schneller, in zwei parallelen Kontrollläufen aber kontraproduktiv |

Im Mehrprozessbetrieb mit drei Kandidaten (Hauptlauf 8 CUDA-Worker plus
Win-only und Seed 202 je 8 CPU-Worker) wurden mit 16 CPU-Workern je
Kontrolllauf ca. 33 Spiele/s Gesamtdurchsatz gemessen; mit 8 CPU-Workern je
Kontrolllauf stieg der Durchsatz auf ca. 35–41 Spiele/s (je nach
Curriculum-/Partielänge), bei einem Load Average von ca. 17–19 auf 72
logischen CPUs und ohne GPU-OOM. Die GPU hatte mit allen drei Läufen noch ca. 11 GB von 16,7 GB
frei. Die Aufteilung ist damit: 8 CUDA-Worker für den Hauptlauf, je 8
CPU-Worker für die beiden Kontroll-/Seed-Läufe; alle schreiben in getrennte
DBs und Checkpoint-Verzeichnisse.

## 3. Literatur und Einordnung

- PPO (Schulman et al. 2017, arXiv:1707.06347): geclipptes Surrogatziel,
  mehrere Minibatch-Epochen, Value-Loss und Entropiebonus; wir behalten
  Clip ε=0,2, KL-Frühstopp und maskierte Policy bei.
- GAE (Schulman et al. 2015/2016, arXiv:1506.02438): Bias-Varianz-Ausgleich
  zwischen TD(λ=0) und Monte-Carlo (λ=1); für Zwei-Spieler-Negamax mit
  alternierendem Vorzeichen umgesetzt.
- Invalid Action Masking (Huang & Ontañón 2020, arXiv:2006.14171):
  Maskierung vor Softmax ist ein gültiger Policy-Gradient; Entscheidend ist,
  dass Sampling und PPO-Update dieselbe maskierte Verteilung nutzen.
  „Naives" Maskieren nur beim Sampling kann KL explodieren lassen.
- Potentialbasiertes Shaping (Ng, Harada & Russell 1999, ICML; arXiv:2208.09570):
  F = γΦ(s') − Φ(s) erhält optimale Policies, sofern Φ an Terminalzuständen
  verschwindet; wir begrenzen Φ vor der Differenz und testen die
  Negamax-Invarianz.
- AlphaZero (Silver et al. 2018, Science 362:1140–1144, DOI
  10.1126/science.aar6404): Policy/Value-Netz plus MCTS-Selbstspiel, keine
  PPO-Methode; die Arbeit motiviert Selbstspiel und Gegnerstärke, wird aber
  nicht eins zu eins übernommen. Unser neural-only Benchmark enthält keine
  Suche.
- ChessBench / Searchless Chess (Ruoss et al., NeurIPS 2024,
  arXiv:2402.04494): 10 Mio. Lichess-Partien, Stockfish-16-Labels (50 ms),
  Transformer bis 270 M Parameter, überwachtes Lernen; zeigt den enormen
  Daten-/Compute-Bedarf von Stockfish-Distillation und dient nur als
  Einordnung, nicht als PPO-Ersatz.
- LMRL Gym (Abdulhai et al., ICML 2025, arXiv:2311.18232): PPO für
  Multi-Turn-Sprachmodelle u. a. auf Text-Schach und Endspielen; Online-PPO
  kann dort instabil sein, Endspiele sind leichter als volles Schach; andere
  Aktionsraumbedingungen als unser 8x8-Netz.
- Reconnaissance Blind Chess (Bertram et al. 2022, arXiv:2208.02029):
  Supervised Pretraining plus PPO-Selbstspiel gegen frühere Versionen ohne
  Suche, aber unvollständige Information; kein direkter Beleg für
  Standard-Schach-Stärke.
- Stockfish SEE/Suche: SEE wird in Stockfish zur Zugordnung und
  Pruning-Entscheidung genutzt (u. a. `see_ge` in `search.cpp`); Stockfish 16
  nutzt NNUE. Wir verwenden Stockfish nur als externen Prüf-/Benchmarkanker
  und optional für menschliches Feedback, nicht als Spieler im neural-only
  Benchmark.
- Lizenz/Trennung: Die 64 unabhängigen Holdout-Taktikstellungen stammen aus
  der Lichess-Puzzledatenbank (CC0 1.0, Snapshot Dezember 2026) und sind von
  Entwicklungstests, Trainingscurriculum und Evaluierungseröffnungen
  getrennt. Das finale Holdout wird nicht zur Kandidatenauswahl verwendet.

## 4. Kandidaten, Trainingsläufe und Ergebnisse

Alle Kandidaten starten von denselben Gewichten
(`chess-strategic-it13120-g419840.pt`), spielen 200 Halbzüge, nutzen dieselbe
Architektur (64 Kanäle, 4 Blöcke), denselben Rollout-Pool (8 Worker, 32
Partien je Worker, 256 Partien je Runde), dasselbe Curriculum und GAE(0,95)
mit Trunkierungs-Bootstrap. Die einzige gewollte Abweichung der
Win-only-Kontrolle ist das Reward-Profil (`win_only` statt
`chess_potential`).

### Pilotvergleiche (je 15.360 Partien, gepaarte Evaluierung 300/300/50/10)

| Lauf | Einstellungen | Zufall | Materialgier | Minimax T2 | T3 | Gesamtnote | Dev-Top-1 | Dev-Patzer |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline it13120 | altes Profil | 0,628 [0,572; 0,681] | 0,440 [0,385; 0,497] | 0,020 | 0,000 | 0,210 | 1/14 | 42,9 % |
| Pilot 1 | LR 2e-4, 2 Epochen, KL-Ziel 0,03 | **0,705 [0,651; 0,754]** | 0,460 [0,405; 0,517] | 0,010 | 0,050 | **0,239** | **2/14** | **35,7 %** |
| Pilot 2 | LR 5e-4, 3 Epochen, KL-Ziel 0,04 | 0,658 [0,603; 0,710] | **0,467 [0,411; 0,523]** | **0,030** | 0,000 | 0,224 | 1/14 | 35,7 % |

Pilot 1 verbesserte den Zufalls-Score signifikant (gepaarte 95-%-Intervalle
überlappen nicht), senkte die Ply-Cap-Quote von 53 % auf 33 %, erhöhte die
Mattquote von 26 % auf 43 % und verbesserte die Dev-Taktik leicht. Gegen
Materialgier blieb der Zugewinn mit +0,02 noch klein. Pilot 2 mit höherer
Lernrate war beim Zufalls-Score schwächer, bei Materialgier und mittlerem
CP-Verlust (388 gegenüber 412) leicht besser; deshalb lief der Hauptlauf mit
den stabileren Pilot-1-Einstellungen.

Hinweis zur Fairness: Der Hauptlauf nutzt 8 CUDA-Worker, die beiden anderen
Läufe je 8 CPU-Worker (identische PPO-Hyperparameter, gleiches Curriculum,
gleiche Poolgröße). Das ist eine bewusste Ressourcenaufteilung auf einem
T4-Host; Vergleiche erfolgen deshalb zusätzlich bei gleichen Partienzahlen
und über gepaarte Duelle, nicht über identische Wanduhrzeiten.

### Endstände der drei parallelen Läufe

| Lauf | letzter Checkpoint | Partien (Checkpoint / DB) | Iterationen | mittlere Spiele/s | letzte Entropie |
|---|---|---:|---:|---:|---:|
| `chess-potential-s101` (Haupt, GPU) | `it2230-g570880` (verifizierter Kandidat: `it2050-g524800`) | 570.880 / 571.648 | 2.230 / 2.233 | 18,37 | 0,687 |
| `chess-potential-s202` (Seed 202, CPU) | `it1020-g261120` | 261.120 / 261.888 | 1.020 / 1.023 | 8,88 | 0,888 |
| `chess-winonly-s101` (Win-only, CPU) | `it1090-g279040` | 279.040 / 281.088 | 1.090 / 1.098 | 9,56 | 0,524 |

Die Läufe wurden am 31.12.2026 gegen 22:31 UTC beendet. Wegen eines
Signal-/Worker-Respawn-Problems beim Stopp über die `timeout`-Wrapper lagen
die letzten vollständig gespeicherten Checkpoints 768, 768 bzw. 2.048 Partien
vor dem letzten DB-Zähler; alle Bewertungen und Migrationen verwenden die
gespeicherten Checkpoints. Der Live-Dienst nutzt jetzt `KillMode=mixed`, damit
ein späterer Systemd-Stopp nur den Hauptprozess signalisiert und die Worker
sauber über den Pool beendet werden. Die durchschnittlichen Spiele/s sind
inklusive PPO-Updates, Evaluationen und Konkurrenz der drei parallelen Läufe
sowie Pausen während der Umbauten; in der eingeschwungenen Phase erreichte
der Hauptlauf solo-ähnlich ca. 19–20 Spiele/s, die CPU-Kontrollen je ca.
8,5–10 Spiele/s (Gesamt ca. 37–40 Spiele/s).

### Lernkurve des Hauptlaufs (externe gepaarte Prüfung 300/300/50/10)

32 feste Eröffnungen, Seed 20261231, 200 Halbzüge, feste Zugwahl. Zufall und
Materialgier: Score mit 95-%-Intervall (konservative Hülle aus gepaartem
Bootstrap über Eröffnungspaare und Wilson); T2/T3: 50 bzw. 10 Partien.

| Checkpoint | Partien | Zufall | Materialgier | Minimax T2 | T3 | Gesamtnote | LB | Dev-Top-1 | Dev-Patzer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `it13120` | 419.840 (vorher) | 0,628 [0,572; 0,681] | 0,440 [0,385; 0,497] | 0,020 | 0,000 | 0,210 | 0,182 | 1/14 | 42,9 % |
| `it0250-g064000` | 64.000 | 0,697 [0,642; 0,746] | 0,507 [0,450; 0,563] | 0,010 | 0,000 | 0,234 | 0,209 | 3/14 | 21,4 % |
| `it0391-g100096` | 100.096 | 0,727 [0,674; 0,774] | 0,522 [0,465; 0,578] | 0,040 | 0,000 | 0,251 | 0,220 | 5/14 | 21,4 % |
| `it0586-g150016` | 150.016 | 0,762 [0,710; 0,806] | 0,542 [0,485; 0,597] | 0,050 | 0,000 | 0,265 | 0,231 | 2/14 | 28,6 % |
| `it0782-g200192` | 200.192 | 0,762 [0,710; 0,806] | 0,593 [0,537; 0,647] | 0,060 | 0,000 | 0,281 | 0,247 | 2/14 | 21,4 % |
| `it1172-g300032` | 300.032 | 0,778 [0,728; 0,822] | 0,657 [0,601; 0,708] | 0,050 | 0,000 | 0,296 | 0,263 | 0/14 | 28,6 % |
| `it1563-g400128` | 400.128 | 0,812 [0,764; 0,852] | 0,747 [0,695; 0,793] | 0,050 | 0,050 | 0,338 | 0,291 | 2/14 | 35,7 % |
| `it1954-g500224` | 500.224 | 0,827 [0,780; 0,865] | 0,795 [0,746; 0,837] | 0,070 | 0,000 | 0,344 | 0,311 | 2/14 | 28,6 % |
| `it2230-g570880` | 570.880 | 0,828 [0,782; 0,867] | 0,800 [0,751; 0,841] | 0,040 | 0,000 | 0,336 | 0,308 | 2/14 | 35,7 % |
| **`it2050-g524800` (final)** | **524.800** | **0,830 [0,783; 0,868]** | **0,807 [0,758; 0,847]** | **0,070** | **0,100** | **0,377** | **0,315** | **2/14** | **35,7 %** |

W/D/L des finalen Checkpoints `it2050-g524800`: Zufall 199/100/1, Materialgier
186/112/2, Minimax T2 0/7/43, Minimax T3 0/2/8. Die Ply-Cap-Quote sank gegen
Zufall von 53 % (Baseline) auf 1,3 %, die Mattquote stieg von 26,3 % auf
66,7 %; gegen Materialgier stieg der Score von 0,440 auf 0,807.

### Direkte Duelle (32 Eröffnungen, Farbtausch, deterministische Zugwahl)

| A gegen B | Partien | Score A | 95-%-Intervall | W/D/L A | mittlere Halbzüge |
|---|---:|---:|---:|---:|---:|
| `it0391-g100096` gegen Baseline `it13120` | 200 | 0,595 | [0,526; 0,661] | 46/146/8 | 143,7 |
| `it0586-g150016` gegen Baseline `it13120` | 200 | 0,613 | [0,544; 0,677] | 51/143/6 | 132,8 |
| `it0782-g200192` gegen Baseline `it13120` | 200 | 0,648 | [0,579; 0,710] | 68/123/9 | 131,6 |
| `it1563-g400128` gegen Baseline `it13120` | 200 | 0,775 | [0,712; 0,827] | 110/90/0 | 127,1 |
| `it1954-g500224` gegen Baseline `it13120` | 200 | 0,795 | [0,734; 0,845] | 125/68/7 | 123,6 |
| **`it2050-g524800` gegen Baseline `it13120`** | **200** | **0,720** | **[0,654; 0,778]** | **95/98/7** | **116,5** |
| `it2230-g570880` gegen Baseline `it13120` | 200 | 0,743 | [0,678; 0,798] | 106/85/9 | 107,7 |
| `it2050-g524800` gegen `it1954-g500224` | 400 | **0,565** | [0,516; 0,613] | 82/288/30 | 137,2 |
| `it2050-g524800` gegen `it2230-g570880` | 400 | 0,509 | [0,460; 0,557] | 50/307/43 | 146,9 |
| `it0782-g200192` gegen `it1172-g300032` | 200 | 0,388 | [0,323; 0,457] | 0/155/45 | 135,5 |
| `seed202-it1020-g261120` gegen Baseline | 200 | 0,645 | [0,577; 0,708] | 61/136/3 | 128,3 |
| `winonly-it1090-g279040` gegen Baseline | 200 | 0,750 | [0,686; 0,805] | 103/94/3 | 123,8 |

Die Einzelduelle gegen die Baseline schwanken (200 Partien), zeigen aber
über alle späten Checkpoints klar >0,5; der direkte Vergleich der späten
Hauptkandidaten bevorzugt `it2050-g524800` gegen 500k signifikant und ist
gegen 570k ausgeglichen. Die Auswahl folgte dem vorab festgelegten Kriterium
Gesamtnote/LB auf den festen Ankern, nicht dem Holdout.

### Endvergleich der Kandidaten und unabhängiges Holdout

| Kandidat | Partien | Zufall | Materialgier | T2 | T3 | Gesamtnote | LB | Duell gegen Baseline | Dev-Top-1 / CP-Verlust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `it13120` | 419.840 | 0,628 | 0,440 | 0,020 | 0,000 | 0,210 | 0,182 | — | 1/14 / 441,9 |
| **`it2050-g524800` (final)** | 524.800 | 0,830 | 0,807 | 0,070 | 0,100 | **0,377** | **0,315** | **0,720 [0,654; 0,778]** | 2/14 / 3138 |
| `it2230-g570880` | 570.880 | 0,828 | 0,800 | 0,040 | 0,000 | 0,336 | 0,308 | 0,743 [0,678; 0,798] | 2/14 / 3165 |
| `chess-potential-s202` Endstand | 261.120 | 0,757 | 0,680 | 0,110 | 0,000 | 0,317 | 0,277 | 0,645 [0,577; 0,708] | 2/14 / 1739 |
| `chess-winonly-s101` Endstand | 279.040 | 0,837 | 0,685 | 0,020 | 0,050 | 0,318 | 0,276 | 0,750 [0,686; 0,805] | 0/14 / 1730 |

**Unabhängiges 64er-Holdout (Lichess CC0, 8 Kategorien à 8, nie im
Training/Curriculum/Auswahl):** Baseline `it13120` Top-1 7/64 (10,9 %),
Top-3 17/64 (26,6 %), mittlerer CP-Verlust 7159,9, Patzerquote 84,4 %,
Lösungsquote 7/64 (10,9 %). Finaler Kandidat `it2050-g524800`: Top-1 8/64
(12,5 %), Top-3 14/64 (21,9 %), mittlerer CP-Verlust 6795,9, Patzerquote
84,4 %, Lösungsquote 10/64 (15,6 %). Der Holdout zeigt damit **keinen
belastbaren Taktik-Gewinn** (Top-1 +1 Stellung, Top-3 −3 Stellungen,
CP-Verlust leicht besser); die Verbesserung liegt klar in den Anker-Scores
und direkten Duellen, nicht in allgemeiner tiefen Taktik. Auch die
14er-Dev-Taktik ist mit einem einzelnen verpassten Matt stark verrauscht
(deshalb wurde sie nicht zur Selektion verwendet).

## 5. Parallelisierung und Effizienz (Ergebnis)

- Der Rollout-Pool läuft mit 8 CUDA-Workern für den Hauptlauf und je 8
  CPU-Workern für Win-only/Seed 202. Die GPU- und CPU-Pfade sind getrennte
  Prozesse mit Shared-Memory-Gewichten; der GPU-Speicher blieb mit ca. 10–11 GB
  frei von 16,7 GB stets sicher, Host-RAM ca. 39 GB von 188 GB belegt.
- Snapshot-Batching (Bugfix 11) hob den Sammel-Durchsatz des 8-GPU-Worker-
  Pools von ca. 16–23 auf 27–46 Spiele/s (isoliert, 256 Partien/Runde);
  gepackte PPO-Masken + CUDA-Cache-Freigabe (Fix 12) senkten den Speicher-
  bedarf und machten drei gleichzeitige Trainer auf einer T4 möglich.
- 16 GPU-Worker mit 256 Partien/Runde waren wegen halbierter Batchgröße
  langsamer (32 statt 46 Spiele/s Sammelrate); 16 CPU-Worker je Kontrolle
  senkten den Gesamtdurchsatz durch Bandbreitenkonkurrenz von ca. 41 auf
  33 Spiele/s und wurden auf 8 je Kontrolle zurückgenommen.
- Die drei Läufe zusammen erreichten ca. 37–40 Spiele/s in der stabilen Phase
  (Haupt ~19–20, Kontrollen je ~8,5–10) bei Load Average ~17–19 auf 72
  logischen CPUs; das ist gegenüber dem alten Live-Lauf (ca. 7 Spiele/s) und
  einem einzelnen Trainer (~18–25 Spiele/s) deutlich mehr paralleler
  Durchsatz. Die Kontrollen sind wegen CPU-Rollout langsamer als der
  GPU-Hauptlauf; Vergleiche wurden daher bei gleichen Partienzahlen und über
  gepaarte Duelle gemacht.

## 6. Live-Übernahme, Rollback und Betrieb

- Vor Migration wurde die Live-DB konsistent gesichert:
  `data/backups/pre-hillclimb-migration-20261231-2240.sqlite3` (1,84 GB) sowie
  die alten Units unter `data/backups/hillclimb-20261231/units-pre-switch/`.
- Der Kandidatenlauf `chess-potential-s101` wurde mit
  `--max-iteration 2050` in die Live-DB kopiert: 220 Checkpoint-Metadaten,
  2.050 Metriken, 224 Evaluierungen, 2.000 letzte Partien; alle aktiven
  Checkpoint-Dateien vorhanden (`missing_active_checkpoint_files: []`). Der
  alte Live-Lauf `chess-strategic` (437.088 Partien) und alle 4x4-Läufe
  blieben unverändert in der DB erhalten.
- Neuer Dienst:
  `~/.config/systemd/user/tinychess-trainer-chess-potential.service`
  (Template auch unter `deploy/tinychess-trainer-chess-potential.service`),
  Konfiguration `configs/chess_potential_live.json` mit `data_dir: "data"`,
  Run-ID `chess-potential-s101`. Der Dienst läuft seit 22:40 UTC mit
  8 CUDA-Workern und setzt das Training am Kandidaten-Checkpoint fort
  (zuletzt 22:41 UTC: Iteration 2.052, 525.312 Partien, GPU frei 12,5 GB).
  Da der ausgewählte Checkpoint `it2050` nicht der letzte des Quelllaufs war,
  wurde ohne `resume_state.pt` fortgesetzt: Gewichte und Checkpoint sind
  identisch, AdamW-Zustand/RNG starten mit deterministischem Seed neu (kein
  Gewichtsverlust, aber kein exakt fortgesetzter Optimizer-Zustand).
- Web: `tinychess-web.service` wurde mit dem neuen Code (inkl. UI-Fixes)
  neu gestartet, HTTP 200 auf `127.0.0.1:8765`; `/api/live` zeigt
  `chess-potential-s101` running, `/api/models` meldet den Dienst als
  verfügbar/aktiv; T3-Browser-Snapshot des Dashboards geprüft (Titel
  „Potenzial-Shaping“, 525.056 Partien, beste Version `it2050-g524800`).
- Rollback: `systemctl --user stop tinychess-trainer-chess-potential.service`
  und `systemctl --user start tinychess-trainer-chess-strategic.service`
  (alte Unit unverändert); optional alte Live-DB aus
  `data/backups/pre-hillclimb-migration-20261231-2240.sqlite3` zurückkopieren.
  Die Kandidaten-DBs unter `data/candidates/` und alle Checkpoints bleiben
  erhalten.

## 7. Reproduktion, Tests und offene Punkte

**Training (aus `/home/bbecker/tini_chess_ai`):**
```bash
python3 -m tinychess.cli train --config configs/chess_potential.json --run-id chess-potential-s101
python3 -m tinychess.cli train --config configs/chess_potential_seed202.json --run-id chess-potential-s202
python3 -m tinychess.cli train --config configs/chess_winonly_control.json --run-id chess-winonly-s101
# Live-Dienst (Fortsetzung des verifizierten Kandidaten in der Live-DB):
python3 -m tinychess.cli train --config configs/chess_potential_live.json --run-id chess-potential-s101
```
Die Konfigurationen sind bis auf Seed/Reward-Profil und Worker-Gerät
(`rollout_device`: `auto` beim Hauptlauf, `cpu` bei den Kontrollen) gleich;
alle drei starten von `data/runs/chess-strategic/checkpoints/chess-strategic-it13120-g419840.pt`.
Der Trainings-Stopp erfolgt über `SIGTERM` an den Python-Prozess (nicht an
einen `timeout`-Wrapper); der Live-Dienst nutzt `KillMode=mixed`.

**Evaluierung und Benchmarks:**
```bash
# Finaler Kandidat inkl. unabhängigem Holdout und Duell gegen Baseline:
python3 scripts/hillclimb_eval.py \
  --checkpoint data/candidates/potential-s101/runs/chess-potential-s101/checkpoints/chess-potential-s101-it2050-g524800.pt \
  --label main-it2050-524800 --games-random 300 --games-greedy 300 \
  --games-minimax2 50 --games-minimax3 10 --tactics both \
  --duel-checkpoint data/runs/chess-strategic/checkpoints/chess-strategic-it13120-g419840.pt \
  --duel-games 200 --output results/hillclimb-20261231/eval-main-it2050-g524800.json
python3 scripts/hillclimb_bench_rollout.py --checkpoint data/candidates/potential-s101/runs/chess-potential-s101/checkpoints/chess-potential-s101-it2050-g524800.pt \
  --workers 8 --device cuda --games 256 --iters 2 --output /tmp/opencode/bench.json
python3 scripts/hillclimb_migrate_run.py --source-data data/candidates/potential-s101 \
  --target-data data --run-id chess-potential-s101 --max-iteration 2050
python3 -m pytest -q
git diff --check
```
Evaluierungsartefakte liegen unter `results/hillclimb-20261231/`
(`eval-*.json`, `holdout-*.json`, `duel-*.json`, `anchor-*.json`,
`baseline-live-db.json`, `pilot1-training-summary.json`).

**Tests/Prüfung:** vollständige Suite zuletzt **58 passed** (nur
NVML-Warnungen wegen des bekannten Treiber/Library-Mismatches), `compileall`
sauber, `git diff --check` sauber; Live-Migration ausgeführt und mit
`missing_active_checkpoint_files: []` verifiziert; Live-API/UI nach Neustart
geprüft. Zum Abschluss der Hill-Climb-Phase war noch kein Commit/Push angelegt; der Stand wurde später auf ausdrücklichen Folgeauftrag auf GitHub gesichert.

**Grenzen und offene Punkte:**
- Keine menschliche/FIDE-Elo- oder Stärkeaussage; „Elo relativ“ bezieht sich
  nur auf die festen Anker (Zufall, Materialgier, Minimax T2/T3).
- Minimax T2/T3 bleiben schwach (final 0,070 bzw. 0,100, 0 Siege; T3 nur
  2 Remis); gegen T2/T3 ist das Modell weiterhin klar unterlegen.
- Der unabhängige 64er-Taktik-Holdout verbesserte sich nicht belastbar
  (Top-3 sogar 14/64 statt 17/64); Dev-Taktik ist mit 14 Stellungen stark
  verrauscht und wurde nicht zur Auswahl verwendet. Kein Stockfish-/
  Value-Pretraining, keine Suche im Benchmark.
- Der Live-Lauf startet am ausgewählten älteren Checkpoint ohne
  Optimizer-Zustand/RNG-Kontinuität (siehe oben); die Kandidatenläufe sind
  beendet, ihre DBs/Checkpoints vollständig erhalten.
- Die Live-Webapp läuft auf `127.0.0.1:8765`; der neue Trainer ist der
  einzige aktive 8x8-Trainer, der alte strategische Dienst bleibt als
  Rollback inaktiv. Die drei parallelen Läufe nutzten unterschiedliche
  Geräte (GPU vs. CPU) bei identischen Hyperparametern; Random-Seed-Effekte
  zwischen Seed 101 und 202 sind sichtbar und in den Tabellen ausgewiesen.
- Offen für eine Folgeetappe: Taktik-Holdout gezielt verbessern (z. B.
  getrennte Supervision/Stockfish-Labels nur als klar ausgewiesene Ablation,
  mehr Matts/Endspiele im Curriculum, größere Netze oder Suche), sowie
  regelmäßige externe Holdout-Messungen ohne Rückfluss in die Selektion.
