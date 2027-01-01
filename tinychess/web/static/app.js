'use strict';

/* ==========================================================================
   Tiny Chess AI — dashboard frontend
   Angular, flat, desktop-first. Plain-language labels + info tooltips.
   ========================================================================== */

const TABS = [
  { id: 'live', label: 'Live', icon: 'activity' },
  { id: 'play', label: 'Spielen', icon: 'playcircle' },
  { id: 'history', label: 'Verlauf', icon: 'timeline' },
  { id: 'games', label: 'Partien', icon: 'list' },
  { id: 'compare', label: 'Vergleich', icon: 'compare' },
];

const ICONS = {
  activity: '<polyline points="3 12 7 12 10 4 14 20 17 12 21 12"/>',
  timeline: '<line x1="6" y1="4" x2="6" y2="20"/><circle cx="6" cy="7" r="1.7"/><circle cx="6" cy="12" r="1.7"/><circle cx="6" cy="17" r="1.7"/><line x1="11" y1="7" x2="20" y2="7"/><line x1="11" y1="12" x2="20" y2="12"/><line x1="11" y1="17" x2="20" y2="17"/>',
  playcircle: '<circle cx="12" cy="12" r="9"/><polygon points="10 8 16 12 10 16 10 8" fill="currentColor" stroke="none"/>',
  list: '<line x1="8" y1="6" x2="20" y2="6"/><line x1="8" y1="12" x2="20" y2="12"/><line x1="8" y1="18" x2="20" y2="18"/><circle cx="4" cy="6" r="1.2" fill="currentColor" stroke="none"/><circle cx="4" cy="12" r="1.2" fill="currentColor" stroke="none"/><circle cx="4" cy="18" r="1.2" fill="currentColor" stroke="none"/>',
  undo: '<polyline points="9 14 4 9 9 4"/><path d="M20 20v-7a4 4 0 0 0-4-4H4"/>',
  compare: '<rect x="3" y="5" width="7" height="14" rx="1.5"/><rect x="14" y="5" width="7" height="14" rx="1.5"/><line x1="12" y1="3" x2="12" y2="21"/>',
  play: '<polygon points="7 4 20 12 7 20 7 4" fill="currentColor" stroke="none"/>',
  pause: '<rect x="6" y="4" width="4" height="16" rx="1" fill="currentColor" stroke="none"/><rect x="14" y="4" width="4" height="16" rx="1" fill="currentColor" stroke="none"/>',
  prev: '<polygon points="15 5 8 12 15 19 15 5" fill="currentColor" stroke="none"/><line x1="6" y1="5" x2="6" y2="19"/>',
  next: '<polygon points="9 5 16 12 9 19 9 5" fill="currentColor" stroke="none"/><line x1="18" y1="5" x2="18" y2="19"/>',
  first: '<line x1="5" y1="5" x2="5" y2="19"/><polygon points="18 5 8 12 18 19 18 5" fill="currentColor" stroke="none"/>',
  last: '<line x1="19" y1="5" x2="19" y2="19"/><polygon points="6 5 16 12 6 19 6 5" fill="currentColor" stroke="none"/>',
  chevron: '<polyline points="6 9 12 15 18 9"/>',
  chevLeft: '<polyline points="15 5 9 12 15 19"/>',
  chevRight: '<polyline points="9 5 15 12 9 19"/>',
  refresh: '<polyline points="22 4 22 10 16 10"/><path d="M19.5 15a8 8 0 1 1-2-8.3L22 10"/>',
  swap: '<polyline points="17 2 21 6 17 10"/><line x1="3" y1="6" x2="21" y2="6"/><polyline points="7 14 3 18 7 22"/><line x1="21" y1="18" x2="3" y2="18"/>',
  skip: '<polyline points="5 5 12 12 5 19"/><polyline points="12 5 19 12 12 19"/>',
  layers: '<polygon points="12 3 3 8 12 13 21 8 12 3"/><polyline points="3 12 12 17 21 12"/><polyline points="3 16 12 21 21 16"/>',
};

function icon(name, size) {
  const s = size || 18;
  return `<svg width="${s}" height="${s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ''}</svg>`;
}

function esc(value) {
  return String(value == null ? '' : value)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function runGameType(run) {
  if (!run) return 'tiny';
  const gt = run.game_type || (run.config && run.config.game_type);
  return gt === 'chess' ? 'chess' : 'tiny';
}
function gameType() {
  return state.data && (state.data.game_type || runGameType(state.data.run)) === 'chess' ? 'chess' : 'tiny';
}
function runDisplayName(run, profLabels) {
  if (!run) return '';
  if (runGameType(run) === 'chess') return 'Schach 8x8';
  const label = (profLabels && profLabels[run.reward_profile]) || run.reward_label || run.reward_profile || run.name || run.id;
  return 'Tiny 4x4 · ' + label;
}

/* ==========================================================================
   Formatting & wording
   ========================================================================== */

const nf0 = new Intl.NumberFormat('de-DE', { maximumFractionDigits: 0 });
function fmtInt(v) { if (v == null || !isFinite(v)) return '—'; if (Math.abs(v) < 1e-9) v = 0; return nf0.format(v); }
function fmtNum(v, d) {
  if (v == null || !isFinite(v)) return '—';
  if (Math.abs(v) < 1e-12) v = 0;
  const digits = d == null ? 1 : d;
  return Number(v).toLocaleString('de-DE', { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
function fmtPct(v, digits) {
  if (v == null || !isFinite(v)) return '—';
  if (Math.abs(v) < 1e-12) v = 0;
  const d = digits == null ? 1 : digits;
  return (v * 100).toLocaleString('de-DE', { minimumFractionDigits: d, maximumFractionDigits: d }) + ' %';
}
function fmtPp(v) {
  if (v == null || !isFinite(v)) return '—';
  if (Math.abs(v) < 1e-12) v = 0;
  const s = Math.abs(v * 100).toLocaleString('de-DE', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  return (v > 0 ? '+' : v < 0 ? '−' : '') + s + ' pp';
}
function fmtSigned(v, digits) {
  if (v == null || !isFinite(v)) return '—';
  if (Math.abs(v) < 1e-12) v = 0;
  const d = digits == null ? 2 : digits;
  const s = Math.abs(Number(v)).toLocaleString('de-DE', { minimumFractionDigits: d, maximumFractionDigits: d });
  return (v > 0 ? '+' : v < 0 ? '−' : '') + s;
}
function fmtRate(v) {
  if (v == null || !isFinite(v)) return '—';
  return Number(v).toLocaleString('de-DE', { maximumSignificantDigits: 2 });
}
function fmtDate(ts) {
  if (!ts) return '—';
  return new Date(ts * 1000).toLocaleString('de-DE', { day: '2-digit', month: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit' });
}

const TERM_LABELS = {
  checkmate: 'Schachmatt', stalemate: 'Patt', fifty_move: '50-Züge-Regel',
  seventyfive_move: '75-Züge-Regel', threefold: 'Dreifache Stellung',
  fivefold: 'Fünffache Stellung', insufficient: 'Zu wenig Material', ply_cap: 'Zugdeckel',
};
const TERM_DESC = {
  checkmate: 'Schachmatt: Der König ist angegriffen und kann nicht mehr entkommen.',
  stalemate: 'Patt: Kein legaler Zug mehr, aber kein Schach. Deshalb Remis.',
  threefold: 'Dieselbe Stellung kam dreimal vor. Deshalb Remis.',
  fifty_move: '50 Züge lang gab es keinen Bauernzug und keinen Schlag. Deshalb Remis.',
  seventyfive_move: '75 Züge lang gab es keinen Bauernzug und keinen Schlag. Deshalb Remis.',
  fivefold: 'Dieselbe Stellung kam fünfmal vor. Deshalb Remis.',
  insufficient: 'Es ist nicht genug Material für ein Schachmatt auf dem Brett. Deshalb Remis.',
  ply_cap: 'Die maximale Zugzahl des Trainingslaufs wurde erreicht. Deshalb Remis.',
};
const RESULT_LABELS = { '1-0': 'Weiß gewinnt', '0-1': 'Schwarz gewinnt', '1/2-1/2': 'Remis' };
function termLabel(t) { return TERM_LABELS[t] || t || '—'; }
function termSentence(t) { return TERM_DESC[t] || termLabel(t); }
function resultLabel(r) { return RESULT_LABELS[r] || r || '—'; }
function resultDot(r) { return r === '1-0' ? 'white' : r === '0-1' ? 'black' : 'draw'; }

function agentName(a) {
  if (!a) return '—';
  if (a === 'learner') return 'KI (Lernmodell)';
  if (a.startsWith('snapshot-it')) return `Alte KI-Version (Runde ${a.slice('snapshot-it'.length)})`;
  if (a === 'random') return 'Zufallsgegner';
  if (a === 'greedy') return 'Materialgier-Gegner';
  return a;
}

const ANCHOR_ORDER_TINY = ['random', 'greedy', 'minimax_d2', 'minimax_d4'];
const ANCHOR_ORDER_CHESS = ['random', 'greedy', 'minimax_d2', 'minimax_d3'];
const ANCHORS = {
  random: { label: 'Zufall', desc: 'spielt zufällige Züge', color: '#75808f', dash: '5 4', marker: 'circle' },
  greedy: { label: 'Materialgier', desc: 'nimmt Figuren, ohne vorauszuplanen', color: '#aeb8c4', dash: '', marker: 'square' },
  minimax_d2: { label: 'Minimax T2', desc: 'rechnet 2 Züge voraus', color: '#e7e2d7', dash: '', marker: 'triangle' },
  minimax_d3: { label: 'Minimax T3', desc: 'rechnet 3 Züge voraus', color: '#e2b45c', dash: '', marker: 'diamond' },
  minimax_d4: { label: 'Minimax T4', desc: 'rechnet 4 Züge voraus', color: '#e2b45c', dash: '', marker: 'diamond' },
};
const ANCHOR_WEIGHTS_TINY = { random: 0.1, greedy: 0.3, minimax_d2: 0.3, minimax_d4: 0.3 };
const ANCHOR_WEIGHTS_CHESS = { random: 0.15, greedy: 0.25, minimax_d2: 0.3, minimax_d3: 0.3 };
function anchorDefs() {
  const d = state.data;
  if (d && Array.isArray(d.anchors) && d.anchors.length) return d.anchors;
  const order = gameType() === 'chess' ? ANCHOR_ORDER_CHESS : ANCHOR_ORDER_TINY;
  return order.map(id => ({ id, label: (ANCHORS[id] || {}).label || id }));
}
function anchorOrder() { return anchorDefs().map(a => a.id); }
function anchorLabel(id) {
  const found = anchorDefs().find(a => a.id === id);
  return (found && found.label) || (ANCHORS[id] && ANCHORS[id].label) || id;
}
function anchorMeta(id) {
  const base = ANCHORS[id] || { label: id, desc: '', color: '#9aa3ae', dash: '', marker: 'circle' };
  return Object.assign({}, base, { label: anchorLabel(id) });
}
function anchorWeight(id) {
  const found = anchorDefs().find(a => a.id === id);
  if (found && found.weight != null) return found.weight;
  return (gameType() === 'chess' ? ANCHOR_WEIGHTS_CHESS : ANCHOR_WEIGHTS_TINY)[id] || 0;
}

const REWARD_LABELS = {
  outcome: 'Ergebnis (Sieg/Niederlage)',
  material: 'Material (relativ, Änderung)',
  placement: 'Figurenstellung',
  king_safety: 'Königssicherheit',
  mobility: 'Beweglichkeit',
  development: 'Entwicklung',
  pawn_structure: 'Bauernstruktur',
  hanging: 'Figurensicherheit (legale Drohungen/SEE)',
  tactics: 'Taktik (Gabel/Fesselung/Tempocheck)',
  capture: 'Material (Figur geschlagen)',
  promotion: 'Umwandlung',
  check: 'Schach',
  center: 'Zentrum',
  advance: 'Bauernvorstoß',
  repeat: 'Wiederholung',
};
const REWARD_SHORT = {
  outcome: 'Ergebnis', material: 'Material', placement: 'Stellung', king_safety: 'Königssicherheit',
  mobility: 'Beweglichkeit', development: 'Entwicklung', pawn_structure: 'Bauernstruktur',
  hanging: 'Figurensicherheit', tactics: 'Taktik', capture: 'Schlag', promotion: 'Umwandlung',
  check: 'Schach', center: 'Zentrum', advance: 'Bauernvorstoß', repeat: 'Wiederholung',
};
const REWARD_ORDER = [
  'outcome', 'material', 'placement', 'king_safety', 'mobility', 'development',
  'pawn_structure', 'hanging', 'tactics', 'promotion', 'check', 'repeat', 'capture', 'center', 'advance',
];
function rewardComponentKeys(parts, weights) {
  const present = Object.keys(parts || {});
  const weighted = weights ? Object.keys(weights).filter(k => Number(weights[k]) !== 0) : present;
  const keys = weighted.includes('outcome') ? weighted : ['outcome'].concat(weighted);
  return REWARD_ORDER.filter(k => keys.includes(k)).concat(keys.filter(k => !REWARD_ORDER.includes(k)));
}

/* Plain-language explanations shown in the (i) tooltips. */
const INFO = {
  partien: 'Alle Lernpartien, die die KI in diesem Lauf gespielt hat. Testpartien gegen die Prüfungsgegner und Duelle werden nicht mitgezählt.',
  partien_pro_s: 'Wie viele Lernpartien die KI pro Sekunde spielt. Mehr parallele Partien und kurze Partien erhöhen den Wert.',
  parallel: 'So viele Partien laufen gleichzeitig. Mehr Partien bedeuten mehr Erfahrung pro Sekunde, brauchen aber auch mehr Rechenleistung.',
  zuege: 'Durchschnittliche Partielänge in Zügen. Jeder Zug einer Seite zählt einzeln. Wenige Züge können bedeuten, dass die KI schnell gewinnt oder verliert.',
  runde: 'Eine Trainingsrunde sammelt eine feste Anzahl neuer Lernpartien (z. B. 256) und passt danach das neuronale Netz einmal an.',
  ergebnisse: 'Ergebnisse der Lernpartien aus der aktuellen Trainingsrunde. Weiß hat durch den ersten Zug meist Vorteile, deshalb ist ein hoher Weiß-Anteil normal. Die KI spielt hier meist gegen sich selbst oder ältere Versionen.',
  shaping_alpha: 'α (Alpha) bestimmt, wie stark die kleinen Zwischenboni im Vergleich zum Sieg zählen. Es sinkt im Training, damit am Ende der Sieg entscheidet.',
  entropie: 'Misst, wie viel die KI noch ausprobiert. Hoch = viele verschiedene Züge werden getestet. Niedrig = die KI ist sich bei ihren Zügen sehr sicher.',
  beste_version: 'Die gespeicherte Version mit der stabil besten Gesamtnote (konservative Untergrenze statt einer einzelnen Prüfung). Neuere Versionen können schlechter sein, diese bleibt erhalten. Prozent = Siegquote (Remis zählt halb), S/R/N = Siege, Remis, Niederlagen gegen den genannten Testgegner.',
  gesamtnode: 'Gewichteter Durchschnitt der Siegquoten gegen die vier Testgegner. Schach 8x8: Zufall 15 %, Materialgier 25 %, Minimax T2 30 %, Minimax T3 30 %. 4x4: Zufall 10 %, Materialgier 30 %, Minimax T2 30 %, Minimax T4 30 %. 100 % wäre perfekt.',
  testgegner: 'Feste Testgegner, die sich nie verändern: Zufall spielt zufällige Züge, Materialgier nimmt Figuren ohne Vorausplanung, Minimax rechnet eine feste Zahl Züge voraus. 8x8 spielt aus 32 festen Eröffnungsstellungen mit Farbtausch und festen Seeds. Die Anker haben unterschiedliche Stärke: Zufall < Materialgier < Minimax T2 < T3.',
  evals_lesen: 'Prozent = Siegquote (ein Remis zählt halb, 0,5 für jede Seite). S = Siege, R = Remis, N = Niederlagen. 8x8 spielt gepaarte Eröffnungen mit Farbtausch; das 95-%-Intervall berücksichtigt die Paarung. Ply-Cap-Partien (200 Halbzüge) zählen als Remis und werden separat ausgewiesen.',
  checkpoints: 'Ein Checkpoint ist ein gespeicherter Zwischenstand der KI: alle Gewichte des neuronalen Netzes nach einer bestimmten Anzahl Partien. Man kann ihn später prüfen, weiterspielen lassen oder mit anderen Versionen vergleichen.',
  startstellung: 'Startaufstellung von Tiny Chess: Auf der Grundreihe stehen Springer, Turm, Dame und König (von links nach rechts), davor vier Bauern. Schwarz steht gespiegelt.',
  startstellung_chess: 'Startaufstellung von Standard-Schach: Alle Figuren stehen auf ihren üblichen Feldern. Weiß beginnt, gespielt wird auf 8 mal 8 Feldern mit allen Regeln inklusive Rochade, en passant und Umwandlung.',
  solver: 'Ein starkes Computerprogramm (Alpha-Beta-Suche) hat die Startstellung durchgerechnet. So wissen wir, welches Ergebnis bei perfektem Spiel herauskommt und welcher Zug optimal ist.',
  reward_all: 'Die Belohnung (Reward) besteht aus dem Ergebnis (Sieg +1, Niederlage −1, Remis 0) und begrenzten Zwischenboni. Das Potenzial-Profil bewertet eine begrenzte Stellungsfunktion (Material, Stellung, Königssicherheit, Beweglichkeit, Entwicklung, Bauernstruktur, SEE-geprüfte Figurensicherheit) und bildet die Differenz vor dem Training; die Rohwerte und der tatsächlich verwendete, begrenzte Reward stehen getrennt in der Partieanzeige. α regelt den Bonusanteil und sinkt im Training. Das ältere strategische Profil bleibt als Vergleich erhalten.',
  reward_game: 'Belohnung, die die KI für diese Partie bekommen hat (Sicht Weiß). Positiv ist gut für Weiß, negativ schlecht. Setzt sich aus Ergebnis und Zwischenboni zusammen; α ist der aktuelle Bonus-Faktor.',
  duel: 'In einem Duell spielen zwei gespeicherte Versionen direkt gegeneinander: 100 Partien aus denselben festen Eröffnungen mit Farbtausch, festen Seeds und bester Zugwahl (argmax). So siehst du reproduzierbar, welche Version gerade stärker ist.',
  compare_table: 'Siegquote gegen feste Testgegner. Höher ist besser: 100 % = gewinnt immer, 50 % = ausgeglichen, 0 % = verliert immer. „Vorsprung B“ ist der Unterschied: positiv heißt Version B ist besser.',
  compare_progress: 'Die Gesamtnote im Laufe des Trainings. Die gestrichelten Linien A und B zeigen, wo die beiden ausgewählten Versionen auf der Kurve liegen.',
  play_style: 'Stark: Die KI spielt immer den wahrscheinlichsten Zug (bester Zug laut Modell). Variabler: Sie wählt Züge nach Wahrscheinlichkeit und streut selten einen Zufallszug ein, damit mehr Abwechslung entsteht.',
  play_help: 'Klicke zuerst auf eine deiner Figuren und dann auf ein markiertes Zielfeld. Goldene Punkte sind freie Felder, goldene Rahmen sind Schlagfelder. Bei einer Umwandlung wählst du die neue Figur.',
  live_board: 'Eine echte Partie aus der aktuellen Trainingsrunde. Die KI (Lernmodell) spielt gegen sich selbst, eine ältere Version oder einen einfachen Testgegner. Die Partie läuft automatisch bis zum Ergebnis.',
  chart: 'Die trainierte KI wird regelmäßig gegen dieselben festen Testgegner geprüft. Jede Linie steht für einen Testgegner, nicht für die KI selbst. So siehst du, ob die KI mit der Zeit besser wird.',
  live_page: 'Aktiver Trainingslauf mit Reward-Profil und Startaufstellung. Ein Lauf wird oben gewechselt; gespeicherte Versionen bleiben erhalten.',
  live_speed: 'Abspieltempo der Beispielpartie: 1× bis 5×, Standard 2×. Nach Partieende startet die nächste nach 2 Sekunden automatisch.',
  human_feedback: 'Abgeschlossene Partien Mensch gegen eine gespeicherte KI-Version. Schach-8x8-Partien werden vollständig gespeichert und mit Stockfish begrenzt analysiert (Tiefe 8, 0,08 s pro Stellung). Verifizierte bessere Züge fließen in ein getrenntes, begrenztes Stütz-Update ein: höchstens 64 Stellungen, 6 Schritte, Lernrate 0,0008, höheres Gewicht für Fehler und wiederkehrende Taktikmuster, Holdout jede 5. Stellung. Dieses Update wird nicht in PPO-Rollouts gemischt. Ein Spiel wirkt messbar, aber begrenzt; der Holdout-Wert zeigt, ob die Verbesserung auf ungesehenen Stellungen trägt. 4x4-Partien werden gespeichert, aber ohne aktiven 4x4-Lauf nicht analysiert.',
  human_update: 'Vorher/Nachher-Vergleich des Vorhersagefehlers (NLL). Trainingsfehler sinkt, wenn die Policy die verifizierten Züge besser vorhersagt. Der Holdout-Fehler misst ungesehene Stellungen derselben Partie, zusätzlich ein stärkerer Holdout aus anderen Partien; verschlechtert sich einer deutlich, wird das Update zurückgerollt. Niedriger ist besser.',
  human_play: 'Die Partie wird vollständig mit Version, Farbe, Zügen, Stellungen und Ergebnis gespeichert. Bei Schach 8x8 analysiert der aktive Trainer sie zwischen zwei Runden mit Stockfish und nutzt die besseren Züge für ein kleines, begrenztes Feedback-Update. Die Partie selbst zählt nicht als PPO-Lernpartie.',
  models_modal: 'Starte, pausiere oder stoppe einen Trainingslauf. Gespeicherte Versionen bleiben immer erhalten und lassen sich im Spielmodus nutzen, auch wenn das Training steht. Es läuft höchstens ein 8x8-Modell gleichzeitig; die 4x4-Läufe sind gestoppt und können hier gestartet werden.',
  replay_title: 'Nach welcher gespeicherten Version sollen die Partien gefiltert werden? Neueste zuerst; ältere Versionen findest du über die Suche oder Schnellfilter.',
  play_page: 'Gegen eine gespeicherte KI-Version spielen. Die Partie zählt nicht zum PPO-Training, wird aber für menschliches Feedback gespeichert. Klicke auf deine Figur und dann auf ein markiertes Zielfeld; goldene Punkte sind Felder, goldene Rahmen Schlagfelder.',
  play_setup: 'Version, Farbe und Spielweise wählen. Standard ist die neueste gespeicherte Version; über die Versionssuche erreichst du alle älteren und den besten Checkpoint. Stark spielt immer den wahrscheinlichsten Zug, Variabler streut selten andere Züge ein.',
  compare_page: 'Zwei gespeicherte Versionen direkt vergleichen: Siegquoten gegen dieselben festen Testgegner, direkte Duelle und die Gesamtnote über die Trainingszeit.',
  compare_table_help: 'Siegquote gegen feste Testgegner. 100 % heißt jede Partie gewonnen, 50 % ausgeglichen, 0 % jede Partie verloren; Remis zählt halb. Jede Version spielt gleich viele Partien als Weiß und als Schwarz. Vorsprung B ist die Differenz B minus A.',
  duel_help: 'Ein Duell spielt 100 Partien direkt zwischen Version A und B aus denselben festen Eröffnungen, je 50-mal Weiß und Schwarz, mit fester Zugwahl (argmax) und festen Seeds. Das Ergebnis erscheint automatisch zwischen zwei Trainingsrunden.',
  progress_help: 'Die Kurve zeigt die Gesamtnote (gewichteter Durchschnitt der Testgegner) über die Trainingszeit. Gestrichelte Linien A und B markieren die ausgewählten Versionen.',
  solver_help: 'Ein starkes Computerprogramm (Alpha-Beta-Suche) hat die Startstellung durchgerechnet. So wissen wir, welches Ergebnis bei perfektem Spiel herauskommt und welcher Zug optimal ist. Die Box zeigt Ergebnis, Mattlänge, besten Zug und Rechenaufwand; die Hauptvariante steht unter Details.',
  history_help: 'Jede Version ist ein gespeicherter Zwischenstand der KI nach einer bestimmten Partienzahl. Die Balken zeigen die Siegquote genau dieser Version gegen die Testgegner. Der Bestwert bleibt erhalten, auch wenn spätere Versionen schlechter sind. Die Liste lädt seitenweise nach.',
  reward_alpha: 'Bonus-Faktor α in dieser Partie: 1 = Zwischenboni zählen voll, 0 = nur das Ergebnis zählt.',
};

/* ==========================================================================
   State
   ========================================================================== */

const state = {
  data: null, loading: true, refreshing: null, error: null,
  runId: localStorage.getItem('tc.run') || null,
  tab: TABS.some(t => t.id === (location.hash || '').replace('#', '')) ? location.hash.replace('#', '') : (TABS.some(t => t.id === localStorage.getItem('tc.tab')) ? localStorage.getItem('tc.tab') : 'live'),
  tick: null, lastTickKey: '', refreshTimer: null,
  dropdowns: {}, dropdownSeq: 0,
  chartMetric: ['score', 'elo', 'reward'].includes(localStorage.getItem('tc.chartMetric')) ? localStorage.getItem('tc.chartMetric') : 'score',
  chartFocus: null,
  liveBoard: {
    games: [], cache: new Map(), currentId: null, index: 0, detail: null, ply: 0, playing: true,
    speedIdx: 1, speedMs: 450, lastAdvance: 0, holdUntil: 0, loadToken: 0, error: null, seen: [],
  },
  history: {
    loadedRun: null, loading: false, filter: 'important', items: [], total: 0, counts: { important: null, all: null },
    loadingMore: false, error: null, token: 0,
  },
  games: {
    loadedRun: null, list: [], total: 0, loadingList: false, loadingDetail: false,
    filters: { result: '', color: '', kind: '', checkpoint: '' }, checkpointLabel: 'Alle Versionen',
    selectedId: null, detail: null, detailToken: 0, ply: 0, playing: false, speed: 700, lastAdvance: 0, error: null, pendingSelectId: null,
  },
  compare: {
    a: null, b: null, aMeta: null, bMeta: null, data: null, dataKey: null, loading: false, token: 0, error: null,
    duelPollId: null, duelTimer: null, duelLive: null, duelStarting: false, duelError: null,
  },
  picker: {
    open: false, target: null, side: null, query: '', items: [], total: 0, offset: 0, limit: 30,
    loading: false, token: 0, error: null, selectedId: null, latestId: null,
  },
  play: {
    runId: null, initialized: false, autoLatest: false, checkpointId: null, checkpointLabel: 'Version auswählen',
    checkpointMeta: null, humanColor: 0, style: 'best', session: null, busy: false, loading: false,
    error: null, selectedSq: null, pendingPromo: null,
  },
  modelsModal: { open: false, data: null, loading: false, error: null, busy: null, fetching: false },
  controlBusy: false,
  es: null, esRunId: null,
};

let historyObserver = null;
let pickerSearchTimer = null;

const els = {
  header: document.getElementById('app-header'),
  view: document.getElementById('app-view'),
  bottom: document.getElementById('bottom-nav'),
  modal: document.getElementById('modal-root'),
  infoPop: document.getElementById('info-pop'),
  toast: document.getElementById('toast'),
  tooltip: document.getElementById('chart-tooltip'),
};

let toastTimer = null;
function showToast(text) {
  els.toast.textContent = text;
  els.toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove('show'), 3000);
}

async function api(url, opts) {
  let res;
  try {
    res = await fetch(url, Object.assign({ headers: { Accept: 'application/json' } }, opts || {}));
  } catch (e) {
    throw new Error('Keine Verbindung zum Server.');
  }
  if (!res.ok) {
    let msg = `Fehler ${res.status}`;
    try { const j = await res.json(); if (j.detail) msg = typeof j.detail === 'string' ? j.detail : msg; } catch (e) { /* ignore */ }
    throw new Error(msg);
  }
  return res.json();
}

function info(text, opts) {
  const o = opts || {};
  const title = o.title ? ` data-info-title="${esc(o.title)}"` : '';
  return `<button type="button" class="info" aria-label="${esc(o.title || 'Erklärung')}" aria-expanded="false" data-info-text="${esc(text)}"${title}>i</button>`;
}

let activeInfo = null;
function closeInfoPop() {
  if (!activeInfo) return;
  activeInfo.classList.remove('open');
  activeInfo.setAttribute('aria-expanded', 'false');
  activeInfo = null;
  if (els.infoPop) els.infoPop.classList.remove('show');
}
function showInfoPopContent(el) {
  if (!els.infoPop) return;
  const title = el.dataset.infoTitle || '';
  const text = el.dataset.infoText || '';
  els.infoPop.innerHTML = `${title ? `<strong>${esc(title)}</strong>` : ''}<span>${esc(text)}</span>`;
}
function positionInfoPop() {
  if (!activeInfo || !els.infoPop || window.innerWidth <= 560) return;
  const r = activeInfo.getBoundingClientRect();
  const pr = els.infoPop.getBoundingClientRect();
  const vw = window.innerWidth, vh = window.innerHeight;
  let left = r.left + r.width / 2 - pr.width / 2;
  left = Math.max(12, Math.min(vw - pr.width - 12, left));
  let top = r.top - pr.height - 10;
  if (top < 12) top = Math.min(vh - pr.height - 12, r.bottom + 10);
  els.infoPop.style.left = `${left}px`;
  els.infoPop.style.top = `${top}px`;
}
function openInfoPop(el) {
  if (!els.infoPop) return;
  if (activeInfo && activeInfo !== el) {
    activeInfo.classList.remove('open');
    activeInfo.setAttribute('aria-expanded', 'false');
  }
  activeInfo = el;
  el.classList.add('open');
  el.setAttribute('aria-expanded', 'true');
  showInfoPopContent(el);
  if (window.innerWidth <= 560) { els.infoPop.style.left = ''; els.infoPop.style.top = ''; }
  els.infoPop.classList.add('show');
  requestAnimationFrame(positionInfoPop);
}

/* ==========================================================================
   Checkpoint naming
   ========================================================================== */

function maxMilestone(cp) {
  if (cp && cp.milestones && cp.milestones.length) return Math.max.apply(null, cp.milestones);
  return cp ? cp.games_played : 0;
}
function cpTitle(cp) {
  if (!cp) return '—';
  if (cp.kind === 'initial') return 'Startversion (0 Partien)';
  if (cp.kind === 'milestone') return `Meilenstein ${fmtInt(maxMilestone(cp))} Partien`;
  return `Version nach ${fmtInt(cp.games_played)} Partien`;
}
function cpFilterLabel(cp) {
  if (!cp) return 'Alle Versionen';
  if (cp.is_best) return `Bester Checkpoint (${fmtInt(cp.games_played)} Partien)`;
  return cpTitle(cp);
}
function cpPlayLabel(cp) {
  if (!cp) return 'Version auswählen';
  const latest = state.data && state.data.latest_checkpoint;
  if (latest && latest.id === cp.id) return `Neueste Version (${fmtInt(cp.games_played)} Partien)`;
  if (cp.is_best) return `Bester Checkpoint (${fmtInt(cp.games_played)} Partien)`;
  return cpTitle(cp);
}
function cpMeta(cp) {
  if (!cp) return '';
  let s = `Runde ${fmtInt(cp.iteration)} · ${fmtDate(cp.created_at)}`;
  if (cp.eval_composite != null) s += ` · Gesamtnote ${fmtPct(cp.eval_composite, 0)}`;
  return s;
}

/* ==========================================================================
   Dropdowns (short lists only; checkpoints use the modal picker)
   ========================================================================== */

function dropdown(opts) {
  const id = 'dd' + (++state.dropdownSeq);
  state.dropdowns[id] = { onChange: opts.onChange || (() => {}) };
  const options = opts.options || [];
  const value = opts.value == null ? '' : String(opts.value);
  const current = options.find(o => String(o.value) === value) || null;
  return `<div class="dropdown ${opts.full ? 'full' : ''} ${opts.alignRight ? 'align-right' : ''}" data-dropdown="${id}">
    <button type="button" class="select-btn" aria-haspopup="listbox" aria-expanded="false" aria-label="${esc(opts.ariaLabel || 'Auswahl')}">
      <span class="sel-label">${esc(current ? current.label : (opts.placeholder || 'Auswählen'))}</span>${icon('chevron')}
    </button>
    <div class="dropdown-menu" role="listbox">
      ${options.map(o => {
        const sel = String(o.value) === value;
        return `<button type="button" role="option" data-value="${esc(o.value)}" aria-selected="${sel}" class="${sel ? 'selected' : ''}">
          <span>${esc(o.label)}</span>${o.sub ? `<span class="opt-sub">${esc(o.sub)}</span>` : ''}
        </button>`;
      }).join('')}
    </div>
  </div>`;
}
function closeDropdowns(except) {
  document.querySelectorAll('.dropdown.open').forEach(el => {
    if (el !== except) {
      el.classList.remove('open');
      const b = el.querySelector('.select-btn');
      if (b) b.setAttribute('aria-expanded', 'false');
    }
  });
}
function closeInfos(except) {
  if (activeInfo && activeInfo !== except) closeInfoPop();
}

/* ==========================================================================
   Board
   ========================================================================== */

const PIECE_GLYPHS = { P: '♟', N: '♞', R: '♜', Q: '♛', K: '♚', B: '♝' };
const INITIAL_BOARD = ['N', 'R', 'Q', 'K', 'P', 'P', 'P', 'P', 'p', 'p', 'p', 'p', 'n', 'r', 'q', 'k'];
const INITIAL_BOARD_8 = [
  'R', 'N', 'B', 'Q', 'K', 'B', 'N', 'R',
  'P', 'P', 'P', 'P', 'P', 'P', 'P', 'P',
  '', '', '', '', '', '', '', '',
  '', '', '', '', '', '', '', '',
  '', '', '', '', '', '', '', '',
  '', '', '', '', '', '', '', '',
  'p', 'p', 'p', 'p', 'p', 'p', 'p', 'p',
  'r', 'n', 'b', 'q', 'k', 'b', 'n', 'r',
];
function initialBoardForMode() { return gameType() === 'chess' ? INITIAL_BOARD_8 : INITIAL_BOARD; }

const PIECE_NAMES = { P: 'Bauer', N: 'Springer', R: 'Turm', Q: 'Dame', K: 'König', B: 'Läufer' };
function boardHTML(board, lastMove, opts) {
  const o = opts || {};
  const pieces = board && (board.length === 16 || board.length === 64) ? board : initialBoardForMode();
  if (pieces.length === 64) return board8HTML(pieces, lastMove, o);
  const interactive = !!o.interactive;
  const targets = interactive && o.targets ? o.targets : null;
  let checkSq = -1;
  if (o.check) {
    const king = o.turn === 0 ? 'K' : 'k';
    checkSq = pieces.indexOf(king);
  }
  let html = '';
  const ranks = o.flip ? [0, 1, 2, 3] : [3, 2, 1, 0];
  const files = o.flip ? [3, 2, 1, 0] : [0, 1, 2, 3];
  const bottomRank = o.flip ? 3 : 0;
  const leftFile = o.flip ? 3 : 0;
  for (const rank of ranks) {
    for (const file of files) {
      const sq = rank * 4 + file;
      const p = pieces[sq] || '';
      const light = (rank + file) % 2 === 1;
      const cls = ['sq', light ? 'light' : 'dark'];
      if (lastMove && (lastMove.from === sq || lastMove.to === sq)) cls.push('last');
      if (sq === checkSq) cls.push('check');
      if (interactive) cls.push('interactive');
      if (interactive && o.selectedSq === sq) cls.push('selected');
      if (targets && targets.has(sq)) cls.push(p ? 'target-capture' : 'target-empty');
      let coords = '';
      if (rank === bottomRank) coords += `<span class="coord file">${'abcd'[file]}</span>`;
      if (file === leftFile) coords += `<span class="coord rank">${rank + 1}</span>`;
      let piece = '';
      if (p) {
        const glyph = PIECE_GLYPHS[p.toUpperCase()] || '';
        const white = p === p.toUpperCase();
        piece = `<span class="piece ${white ? 'white' : 'black'}" aria-hidden="true">${glyph}</span>`;
      }
      if (interactive) {
        const sqName = `${'abcd'[file]}${rank + 1}`;
        const pname = p ? `${p === p.toUpperCase() ? 'weißer' : 'schwarzer'} ${PIECE_NAMES[p.toUpperCase()] || 'Stein'}` : 'leer';
        html += `<button type="button" class="${cls.join(' ')}" data-action="play-square" data-sq="${sq}" aria-label="Feld ${sqName}, ${pname}">${coords}${piece}</button>`;
      } else {
        html += `<div class="${cls.join(' ')}">${coords}${piece}</div>`;
      }
    }
  }
  if (interactive) return `<div class="board" role="group" aria-label="${esc(o.label || 'Schachbrett 4 mal 4, interaktiv')}">${html}</div>`;
  return `<div class="board" role="img" aria-label="${esc(o.label || 'Schachbrett 4 mal 4')}">${html}</div>`;
}

function board8HTML(pieces, lastMove, opts) {
  const o = opts || {};
  const interactive = !!o.interactive;
  const targets = interactive && o.targets ? o.targets : null;
  let checkSq = -1;
  if (o.check) {
    const king = o.turn === 0 ? 'K' : 'k';
    checkSq = pieces.indexOf(king);
  }
  let html = '';
  const ranks = o.flip ? [0, 1, 2, 3, 4, 5, 6, 7] : [7, 6, 5, 4, 3, 2, 1, 0];
  const files = o.flip ? [7, 6, 5, 4, 3, 2, 1, 0] : [0, 1, 2, 3, 4, 5, 6, 7];
  const bottomRank = o.flip ? 7 : 0;
  const leftFile = o.flip ? 7 : 0;
  for (const rank of ranks) {
    for (const file of files) {
      const sq = rank * 8 + file;
      const p = pieces[sq] || '';
      const light = (rank + file) % 2 === 1;
      const cls = ['sq', light ? 'light' : 'dark'];
      if (lastMove && (lastMove.from === sq || lastMove.to === sq)) cls.push('last');
      if (sq === checkSq) cls.push('check');
      if (interactive) cls.push('interactive');
      if (interactive && o.selectedSq === sq) cls.push('selected');
      if (targets && targets.has(sq)) cls.push(p ? 'target-capture' : 'target-empty');
      let coords = '';
      if (rank === bottomRank) coords += `<span class="coord file">${'abcdefgh'[file]}</span>`;
      if (file === leftFile) coords += `<span class="coord rank">${rank + 1}</span>`;
      let piece = '';
      if (p) {
        const glyph = PIECE_GLYPHS[p.toUpperCase()] || '';
        const white = p === p.toUpperCase();
        piece = `<span class="piece ${white ? 'white' : 'black'}" aria-hidden="true">${glyph}</span>`;
      }
      if (interactive) {
        const sqName = `${'abcdefgh'[file]}${rank + 1}`;
        const pname = p ? `${p === p.toUpperCase() ? 'weißer' : 'schwarzer'} ${PIECE_NAMES[p.toUpperCase()] || 'Stein'}` : 'leer';
        html += `<button type="button" class="${cls.join(' ')}" data-action="play-square" data-sq="${sq}" aria-label="Feld ${sqName}, ${pname}">${coords}${piece}</button>`;
      } else {
        html += `<div class="${cls.join(' ')}">${coords}${piece}</div>`;
      }
    }
  }
  if (interactive) return `<div class="board board8" role="group" aria-label="${esc(o.label || 'Schachbrett 8 mal 8, interaktiv')}">${html}</div>`;
  return `<div class="board board8" role="img" aria-label="${esc(o.label || 'Schachbrett 8 mal 8')}">${html}</div>`;
}

function boardFromDetail(detail, ply) {
  const states = detail.states || [];
  const maxPly = states.length - 1;
  const p = Math.max(0, Math.min(ply, maxPly));
  return { states, maxPly, ply: p, st: states[p], lm: states[p] ? states[p].last_move : null };
}

function endedBoardHTML(detail, detailPly, opts) {
  const o = opts || {};
  const b = boardFromDetail(detail, detailPly);
  const g = detail.game;
  const ended = b.ply >= b.maxPly;
  let html = boardHTML(b.st.board, b.lm, { check: b.st.check, turn: b.st.turn, label: b.lm ? `Stellung nach ${b.lm.notation}` : 'Startstellung' });
  if (ended && o.overlay) {
    const remis = g.result === '1/2-1/2';
    html += `<div class="board-result" role="status">
      <div class="br-kicker">Partie beendet</div>
      <div class="br-result ${remis ? 'remis' : ''}">${esc(resultLabel(g.result))}</div>
      <div class="br-sub">${esc(termSentence(g.termination))}</div>
      ${o.overlayButtons ? `<div class="br-count" id="live-countdown"></div>
      <div class="br-actions">
        <button type="button" class="btn primary" data-action="live-next-game">Nächste Partie</button>
        <button type="button" class="btn" data-action="live-replay">Nochmal</button>
      </div>` : ''}
    </div>`;
  }
  return html;
}

/* ==========================================================================
   Charts
   ========================================================================== */

function niceStep(range, count) {
  const raw = range / Math.max(1, count);
  if (!isFinite(raw) || raw <= 0) return 1;
  const pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const n = raw / pow;
  const step = n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10;
  return step * pow;
}
function niceTicks(min, max, count) {
  const step = niceStep(max - min, count);
  const out = [];
  const start = Math.ceil((min - 1e-9) / step) * step;
  for (let v = start; v <= max + 1e-9; v += step) { const t = Math.round(v / step) * step; out.push(Math.abs(t) < 1e-9 ? 0 : t); }
  return out;
}
function markerSVG(shape, x, y, color, r) {
  const s = r || 3.6;
  if (shape === 'square') return `<rect x="${(x - s).toFixed(1)}" y="${(y - s).toFixed(1)}" width="${(2 * s).toFixed(1)}" height="${(2 * s).toFixed(1)}" fill="${color}" stroke="#13171c" stroke-width="1"/>`;
  if (shape === 'triangle') return `<polygon points="${x.toFixed(1)},${(y - s * 1.3).toFixed(1)} ${(x - s * 1.2).toFixed(1)},${(y + s).toFixed(1)} ${(x + s * 1.2).toFixed(1)},${(y + s).toFixed(1)}" fill="${color}" stroke="#13171c" stroke-width="1"/>`;
  if (shape === 'diamond') return `<polygon points="${x.toFixed(1)},${(y - s * 1.35).toFixed(1)} ${(x + s * 1.15).toFixed(1)},${y.toFixed(1)} ${x.toFixed(1)},${(y + s * 1.35).toFixed(1)} ${(x - s * 1.15).toFixed(1)},${y.toFixed(1)}" fill="${color}" stroke="#13171c" stroke-width="1"/>`;
  return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${s.toFixed(1)}" fill="${color}" stroke="#13171c" stroke-width="1"/>`;
}
function hideTooltip(hoverLine) {
  if (hoverLine) hoverLine.setAttribute('visibility', 'hidden');
  if (els.tooltip) els.tooltip.style.display = 'none';
}

function drawChart(containerId, cfg) {
  const container = document.getElementById(containerId);
  if (!container) return;
  const series = (cfg.series || []).map(s => ({
    ...s,
    points: (s.points || []).filter(p => p && isFinite(p[0]) && isFinite(p[1])).sort((a, b) => a[0] - b[0]),
  })).filter(s => s.points.length);
  if (!series.length) {
    container.innerHTML = `<div class="chart-empty">${esc(cfg.emptyText || 'Noch keine Daten.')}</div>`;
    return;
  }
  const allX = series.flatMap(s => s.points.map(p => p[0]));
  const allY = series.flatMap(s => s.points.map(p => p[1]));
  let xMin = Math.min(...allX), xMax = Math.max(...allX);
  if (xMin === xMax) { xMin -= 1; xMax += 1; } else { const pad = (xMax - xMin) * 0.03; xMin -= pad; xMax += pad; }
  if (xMin < 0 || Math.abs(xMin) < 1e-9) xMin = 0;
  let yMin, yMax;
  if (cfg.yMin != null) yMin = cfg.yMin; else { yMin = Math.min(...allY); if (cfg.zeroLine) yMin = Math.min(0, yMin); }
  if (cfg.yMax != null) yMax = cfg.yMax; else { yMax = Math.max(...allY); if (cfg.zeroLine) yMax = Math.max(0, yMax); }
  if (yMin === yMax) { yMin -= 1; yMax += 1; } else { const pad = (yMax - yMin) * 0.1; if (cfg.yMin == null) yMin -= pad; if (cfg.yMax == null) yMax += pad; }
  const W = 820, H = 280, L = 56, R = 18, T = 16, B = 34;
  const plotW = W - L - R, plotH = H - T - B;
  const sx = x => L + ((x - xMin) / (xMax - xMin)) * plotW;
  const sy = y => T + (1 - (y - yMin) / (yMax - yMin)) * plotH;
  let yTicks = cfg.yTicks || niceTicks(yMin, yMax, 4);
  if (!yTicks.length) yTicks = [0, 1, 2, 3, 4].map(i => yMin + (yMax - yMin) * i / 4);
  let xTicks = niceTicks(xMin, xMax, 4);
  if (xTicks.length < 2) xTicks = [0, 1, 2, 3, 4].map(i => xMin + (xMax - xMin) * i / 4);
  const xFmt = cfg.xFmt || (v => fmtNum(v, 0));
  const yFmt = cfg.yFmt || (v => fmtNum(v, 1));

  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(cfg.ariaLabel || 'Diagramm')}">`;
  for (const t of yTicks) {
    const y = sy(t);
    svg += `<line x1="${L}" y1="${y}" x2="${W - R}" y2="${y}" stroke="#222932" stroke-width="1"/>`;
    svg += `<text x="${L - 10}" y="${y + 4}" text-anchor="end" font-size="11" fill="#8f99a5">${esc(yFmt(t))}</text>`;
  }
  if ((cfg.zeroLine || (yMin < 0 && yMax > 0)) && yMin < 0 && yMax > 0) {
    svg += `<line x1="${L}" y1="${sy(0)}" x2="${W - R}" y2="${sy(0)}" stroke="#3a4553" stroke-width="1.2"/>`;
  }
  for (const t of xTicks) {
    const label = xFmt(t);
    const x = sx(t);
    const anchor = x > W - 90 ? 'end' : x < L + 30 ? 'start' : 'middle';
    svg += `<text x="${x.toFixed(1)}" y="${H - 12}" text-anchor="${anchor}" font-size="11" fill="#8f99a5">${esc(label)}</text>`;
  }
  for (const m of (cfg.markers || [])) {
    if (m.x == null) continue;
    const x = sx(m.x);
    if (x < L || x > W - R) continue;
    svg += `<line x1="${x.toFixed(1)}" y1="${T}" x2="${x.toFixed(1)}" y2="${H - B}" stroke="${m.color || '#e2b45c'}" stroke-width="1.3" stroke-dasharray="4 4" opacity="0.85"/>`;
    svg += `<text x="${(x + 6).toFixed(1)}" y="${T + 12}" font-size="12" font-weight="700" fill="${m.color || '#e2b45c'}">${esc(m.label || '')}</text>`;
  }
  const focus = cfg.focus || null;
  for (const s of series) {
    const dim = focus && s.id !== focus;
    const op = dim ? 0.16 : 1;
    const width = (s.width || 2.2) + (focus && s.id === focus ? 0.8 : 0);
    const pts = s.points.map(p => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(' ');
    const dash = s.dash ? ` stroke-dasharray="${s.dash}"` : '';
    svg += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="${width}" stroke-linejoin="round" stroke-linecap="round" opacity="${op}"${dash}/>`;
    if (s.points.length <= 60 && s.marker) {
      for (const p of s.points) svg += `<g opacity="${op}">${markerSVG(s.marker, sx(p[0]), sy(p[1]), s.color, 3.4)}</g>`;
    }
    const last = s.points[s.points.length - 1];
    svg += `<g opacity="${op}">${markerSVG(s.marker || 'circle', sx(last[0]), sy(last[1]), s.color, 4.8)}</g>`;
  }
  svg += `<line class="hover-line" x1="0" y1="${T}" x2="0" y2="${H - B}" stroke="#5b6674" stroke-width="1" stroke-dasharray="3 3" visibility="hidden"/>`;
  svg += '</svg>';
  container.innerHTML = svg;

  const svgEl = container.querySelector('svg');
  const hoverLine = svgEl.querySelector('.hover-line');
  svgEl.addEventListener('pointermove', ev => {
    const rect = svgEl.getBoundingClientRect();
    const px = ((ev.clientX - rect.left) / rect.width) * W;
    const py = ((ev.clientY - rect.top) / rect.height) * H;
    if (px < L - 4 || px > W - R + 4 || py < T - 8 || py > H - B + 12) { hideTooltip(hoverLine); return; }
    const xv = xMin + ((px - L) / plotW) * (xMax - xMin);
    let rows = [];
    let bestX = null;
    let bestDist = Infinity;
    for (const s of series) {
      let best = null, bd = Infinity;
      for (const p of s.points) { const d = Math.abs(p[0] - xv); if (d < bd) { bd = d; best = p; } }
      if (best) { rows.push({ s, p: best, d: bd }); if (bd < bestDist) { bestDist = bd; bestX = best[0]; } }
    }
    if (bestX == null) { hideTooltip(hoverLine); return; }
    const tol = (xMax - xMin) * 0.08 + 1e-9;
    rows = rows.filter(r => Math.abs(r.p[0] - bestX) <= tol);
    hoverLine.setAttribute('x1', sx(bestX).toFixed(1));
    hoverLine.setAttribute('x2', sx(bestX).toFixed(1));
    hoverLine.setAttribute('visibility', 'visible');
    const title = cfg.tooltipTitle ? cfg.tooltipTitle(bestX) : esc(xFmt(bestX));
    els.tooltip.innerHTML = `<div class="tt-title">${esc(title)}</div>` + rows.map(r =>
      `<div class="tt-row"><span><i style="background:${r.s.color}"></i>${esc(r.s.name)}</span><strong>${esc(yFmt(r.p[1]))}</strong></div>`
    ).join('');
    els.tooltip.style.display = 'block';
    const tw = els.tooltip.offsetWidth, th = els.tooltip.offsetHeight;
    let left = ev.clientX + window.scrollX + 16;
    let top = ev.clientY + window.scrollY - th - 12;
    if (ev.clientX + 16 + tw > window.innerWidth - 10) left = ev.clientX + window.scrollX - tw - 16;
    if (top < window.scrollY + 8) top = ev.clientY + window.scrollY + 18;
    els.tooltip.style.left = left + 'px';
    els.tooltip.style.top = top + 'px';
  });
  svgEl.addEventListener('pointerleave', () => hideTooltip(hoverLine));
  svgEl.addEventListener('pointercancel', () => hideTooltip(hoverLine));
}

/* ==========================================================================
   Live data, SSE and routing
   ========================================================================== */

function normalizeTab(tab) { return TABS.some(t => t.id === tab) ? tab : 'live'; }

function resetPerRunState() {
  state.history = { loadedRun: null, loading: false, filter: state.history.filter, items: [], total: 0, counts: { important: null, all: null }, loadingMore: false, error: null, token: 0 };
  if (historyObserver) { historyObserver.disconnect(); historyObserver = null; }
  state.games = { loadedRun: null, list: [], total: 0, loadingList: false, loadingDetail: false, filters: { result: '', color: '', kind: '', checkpoint: '' }, checkpointLabel: 'Alle Versionen', selectedId: null, detail: null, detailToken: 0, ply: 0, playing: false, speed: 700, lastAdvance: 0, error: null, pendingSelectId: null };
  stopDuelPolling();
  state.compare = { a: null, b: null, aMeta: null, bMeta: null, data: null, dataKey: null, loading: false, token: 0, error: null, duelPollId: null, duelTimer: null, duelLive: null, duelStarting: false, duelError: null };
  state.liveBoard = { games: [], cache: new Map(), currentId: null, index: 0, detail: null, ply: 0, playing: true, speedIdx: 1, speedMs: 450, lastAdvance: 0, holdUntil: 0, loadToken: 0, error: null, seen: [] };
  state.chartFocus = null;
  state.play = { runId: null, initialized: false, autoLatest: false, checkpointId: null, checkpointLabel: 'Version auswählen', checkpointMeta: null, humanColor: 0, style: 'best', session: null, busy: false, loading: false, error: null, selectedSq: null, pendingPromo: null };
  state.lastTickKey = '';
  closePicker();
}

async function fetchLive() {
  if (state.refreshing) return state.refreshing;
  state.refreshing = (async () => {
    try {
      const url = '/api/live' + (state.runId ? '?run_id=' + encodeURIComponent(state.runId) : '');
      const data = await api(url);
      const prevRun = state.data && state.data.run ? state.data.run.id : null;
      const newRun = data.run ? data.run.id : null;
      state.data = data;
      state.error = null;
      state.loading = false;
      if (newRun && data.run) {
        localStorage.setItem('tc.run.' + runGameType(data.run), newRun);
        if (state.runId !== newRun) {
          state.runId = newRun;
          localStorage.setItem('tc.run', newRun);
        }
      }
      if (prevRun !== newRun) {
        resetPerRunState();
        ensureStream();
      }
      if (data.run) {
        if (!state.es) ensureStream();
        setLiveShowcase(data.showcase || []);
      }
      renderAll();
      if (data.run) {
        if (state.tab === 'games' && state.games.loadedRun !== data.run.id) loadGames(true);
        else if (state.tab === 'history' && state.history.loadedRun !== data.run.id) loadHistory(true);
        else if (state.tab === 'compare') {
          ensureCompareDefaults();
          if (state.compare.a && state.compare.b && !state.compare.data && !state.compare.loading) loadCompare();
        }
        else if (state.tab === 'play') {
          enterPlay();
        }
      }
    } catch (err) {
      state.loading = false;
      state.error = err.message || 'Unbekannter Fehler';
      if (!state.data) renderAll();
    } finally {
      state.refreshing = null;
    }
  })();
  return state.refreshing;
}

function ensureStream() {
  if (!state.runId) return;
  if (state.es && state.esRunId === state.runId) return;
  if (state.es) { try { state.es.close(); } catch (e) { /* ignore */ } }
  state.esRunId = state.runId;
  try {
    const es = new EventSource('/api/stream?run_id=' + encodeURIComponent(state.runId));
    state.es = es;
    es.addEventListener('tick', ev => {
      try { handleTick(JSON.parse(ev.data)); } catch (e) { /* ignore malformed tick */ }
    });
    es.onerror = () => { /* EventSource reconnects automatically */ };
  } catch (e) { /* polling fallback in init() */ }
}

function handleTick(tick) {
  if (!tick || !state.runId || (tick.run_id && tick.run_id !== state.runId)) return;
  state.tick = tick;
  applyTickToHeader(tick);
  const latest = tick.latest_metric;
  const evals = tick.evals || [];
  const evalSig = evals.map(e => `${e.opponent}:${e.score}:${e.created_at}`).join('|');
  const key = [tick.live.status, tick.live.paused, latest ? latest.iteration : '', latest ? latest.games_total : '', evalSig].join(';');
  if (key !== state.lastTickKey) {
    state.lastTickKey = key;
    if (state.refreshTimer) return;
    state.refreshTimer = setTimeout(() => {
      state.refreshTimer = null;
      fetchLive();
    }, 260);
  }
}

function statusMarkup(status) {
  const map = {
    running: ['Training läuft', 'Läuft'], paused: ['Training pausiert', 'Pausiert'],
    eval: ['Prüfung läuft', 'Prüfung'], duel: ['Duell läuft', 'Duell'],
    offline: ['Trainer offline', 'Offline'], stopped: ['Gestoppt', 'Gestoppt'],
    starting: ['Startet', 'Startet'], none: ['Kein Lauf', 'Kein Lauf'],
  };
  const pair = map[status] || [status || 'Unbekannt', status || ''];
  return `<i class="status-dot"></i><span class="status-label-long">${esc(pair[0])}</span><span class="status-label-short">${esc(pair[1])}</span>`;
}

function applyTickToHeader(tick) {
  const live = tick.live || {};
  const paused = !!live.paused;
  const st = document.getElementById('hdr-status');
  if (st) {
    st.className = 'status-text ' + (live.status || 'none');
    st.innerHTML = statusMarkup(live.status);
  }
  const btn = document.getElementById('pause-btn');
  if (btn && state.data && state.data.run) {
    btn.classList.toggle('primary', paused);
    btn.innerHTML = `${icon(paused ? 'play' : 'pause')}<span>${paused ? 'Fortsetzen' : 'Pause'}</span>`;
  }
  if (state.data && state.data.live) {
    state.data.live.status = live.status;
    state.data.live.paused = paused;
    state.data.live.heartbeat_age_s = live.heartbeat_age_s;
    state.data.live.alive = live.alive;
    if (live.payload && live.payload.phase) state.data.live.payload.phase = live.payload.phase;
  }
}

function renderHeader() {
  const d = state.data;
  const runs = d && d.runs ? d.runs : [];
  const live = d && d.live ? d.live : { status: 'none', paused: false };
  const activeRunId = d && d.run ? d.run.id : null;
  const mode = gameType();
  const profLabels = {};
  (d && d.profiles ? d.profiles : []).forEach(p => { profLabels[p.name] = p.label; });
  const modeRuns = runs.filter(r => runGameType(r) === mode);
  let runDropdown = '';
  if (modeRuns.length > 1) {
    runDropdown = dropdown({
      options: modeRuns.map(r => ({ value: r.id, label: runDisplayName(r, profLabels) })),
      value: activeRunId || state.runId || '',
      ariaLabel: 'Modell wählen', alignRight: true,
      onChange: value => switchRun(value),
    });
  }
  const stopped = !d || !d.run || d.run.status === 'stopped' || live.status === 'stopped' || live.status === 'none';
  let controlBtn = '';
  if (activeRunId) {
    if (stopped) {
      controlBtn = `<button class="btn primary" id="header-training-btn" data-action="training-start" aria-label="Training starten">${icon('play')}<span>Starten</span></button>`;
    } else if (live.status !== 'offline') {
      controlBtn = `<button class="btn ${live.paused ? 'primary' : ''}" id="pause-btn" data-action="pause-toggle" aria-label="${live.paused ? 'Training fortsetzen' : 'Training pausieren'}">${icon(live.paused ? 'play' : 'pause')}<span>${live.paused ? 'Fortsetzen' : 'Pause'}</span></button>`;
    }
  }
  const modeSwitch = `<div class="mode-switch" role="group" aria-label="Spielmodus">
    <button type="button" data-action="mode-switch" data-mode="tiny" class="${mode === 'tiny' ? 'active' : ''}" aria-pressed="${mode === 'tiny'}">Tiny 4x4</button>
    <button type="button" data-action="mode-switch" data-mode="chess" class="${mode === 'chess' ? 'active' : ''}" aria-pressed="${mode === 'chess'}">Schach 8x8</button>
  </div>`;
  const modelsBtn = `<button type="button" class="btn header-models-btn" data-action="open-models" aria-label="Modelle und Training verwalten" title="Modelle und Training verwalten">${icon('layers')}<span>Modelle</span></button>`;
  els.header.innerHTML = `<div class="header-inner">
    <div class="brand" aria-label="Tiny Chess">
      <span class="brand-mark" aria-hidden="true"><span></span><span></span><span></span><span></span></span>
      <span class="brand-name">Tiny Chess</span>
    </div>
    ${modeSwitch}
    <nav class="top-nav" aria-label="Hauptnavigation">
      ${TABS.map(t => `<button type="button" data-tab="${t.id}" class="${state.tab === t.id ? 'active' : ''}" ${state.tab === t.id ? 'aria-current="page"' : ''}>${icon(t.icon, 17)}<span>${t.label}</span></button>`).join('')}
    </nav>
    <div class="header-right">
      <span class="status-text ${esc(live.status || 'none')}" id="hdr-status">${statusMarkup(live.status)}</span>
      ${runDropdown}
      ${controlBtn}
      ${modelsBtn}
    </div>
  </div>`;
}

function renderBottomNav() {
  els.bottom.innerHTML = TABS.map(t => `<button type="button" data-tab="${t.id}" class="${state.tab === t.id ? 'active' : ''}" ${state.tab === t.id ? 'aria-current="page"' : ''}>${icon(t.icon, 22)}<span>${t.label}</span></button>`).join('');
}

function renderAll() { renderHeader(); renderBottomNav(); renderCurrentView(); }

function setTab(tab) {
  tab = normalizeTab(tab);
  state.tab = tab;
  localStorage.setItem('tc.tab', tab);
  try { history.replaceState(null, '', '#' + tab); } catch (e) { /* ignore */ }
  closeDropdowns(); closeInfos(); hideTooltip();
  renderHeader(); renderBottomNav(); renderCurrentView();
  if (!state.data || !state.data.run) return;
  if (tab === 'play') {
    enterPlay();
  } else if (tab === 'games') {
    if (state.games.loadedRun !== state.data.run.id) loadGames(true);
  } else if (tab === 'history') {
    if (state.history.loadedRun !== state.data.run.id) loadHistory(true);
  } else if (tab === 'compare') {
    enterCompare();
  }
}

async function switchMode(mode) {
  const d = state.data;
  if (!d) return;
  if (gameType() === mode) return;
  const runs = (d.runs || []).filter(r => runGameType(r) === mode);
  if (!runs.length) {
    showToast(mode === 'chess' ? 'Für Schach 8x8 gibt es noch keinen Trainingslauf.' : 'Kein Tiny-Chess-Lauf vorhanden.');
    return;
  }
  const saved = localStorage.getItem('tc.run.' + mode);
  let target = runs.find(r => r.id === saved);
  if (!target) {
    const running = runs.filter(r => r.status === 'running');
    if (running.length) target = running[running.length - 1];
    else if (mode === 'tiny') target = runs.find(r => r.id === 'tinychess-classic') || runs[0];
    else target = runs[runs.length - 1];
  }
  await switchRun(target.id);
}

async function switchRun(runId) {
  if (!runId || runId === state.runId) return;
  closePicker();
  const targetRun = state.data && state.data.runs ? state.data.runs.find(r => r.id === runId) : null;
  if (targetRun) localStorage.setItem('tc.run.' + runGameType(targetRun), runId);
  state.runId = runId;
  localStorage.setItem('tc.run', runId);
  state.data = null; state.loading = true;
  resetPerRunState();
  if (state.es) { try { state.es.close(); } catch (e) { /* ignore */ } state.es = null; state.esRunId = null; }
  renderAll();
  await fetchLive();
  ensureStream();
}

function skeletonHTML() {
  return `<div class="view"><div class="skeleton" style="height:300px"></div>
    <div class="grid-2"><div class="skeleton" style="height:200px"></div><div class="skeleton" style="height:200px"></div></div></div>`;
}

function renderCurrentView() {
  closeDropdowns();
  if (state.loading && !state.data) { els.view.innerHTML = skeletonHTML(); return; }
  if (state.error && !state.data) {
    els.view.innerHTML = `<div class="view"><div class="banner error"><span>${esc(state.error)}</span><button class="btn small" data-action="retry">Erneut laden</button></div></div>`;
    return;
  }
  if (!state.data) { els.view.innerHTML = skeletonHTML(); return; }
  if (!state.data.run) {
    els.view.innerHTML = `<div class="view"><div class="panel"><div class="empty-state">
      <h2>Noch kein Trainingslauf</h2><p>Sobald der Trainer läuft, erscheinen hier Live-Zahlen, Fortschritt und Partien.</p>
      <button class="btn" data-action="retry">${icon('refresh')} Aktualisieren</button></div></div></div>`;
    return;
  }
  if (state.tab === 'live') renderLive();
  else if (state.tab === 'play') renderPlay();
  else if (state.tab === 'history') renderHistory();
  else if (state.tab === 'games') renderGames();
  else if (state.tab === 'compare') renderCompare();
}

/* ==========================================================================
   Live view
   ========================================================================== */

function activityInfo(live, cfg) {
  if (live.status === 'paused') return { title: 'Training pausiert', text: 'Mit „Fortsetzen“ oben rechts läuft das Training weiter.' };
  if (live.status === 'offline') return { title: 'Trainer nicht erreichbar', text: 'Der Dienst startet automatisch neu und macht beim letzten gespeicherten Stand weiter.' };
  if (live.status === 'stopped') return { title: 'Training gestoppt', text: 'Dieser Lauf ist beendet. Alle gespeicherten Versionen bleiben erhalten.' };
  if (live.status === 'eval') return { title: 'Die KI wird gerade geprüft', text: 'Sie spielt Testpartien gegen feste Gegner. Das dauert ein paar Sekunden.' };
  if (live.status === 'duel') return { title: 'Ein Duell läuft', text: 'Zwei gespeicherte Versionen spielen direkt gegeneinander.' };
  const phase = (live.payload && live.payload.phase) || '';
  const n = cfg.parallel_games || 0;
  if (phase === 'collect') return { title: 'Die KI sammelt gerade Erfahrung', text: `${n ? n + ' Partien ' : 'Viele Partien '}laufen gleichzeitig. Aus ihnen lernt das neuronale Netz.` };
  if (phase === 'update') return { title: 'Die KI lernt aus den Partien', text: 'Das neuronale Netz wird gerade angepasst (PPO-Update).' };
  return { title: 'Die KI trainiert', text: 'Neue Lernpartien werden vorbereitet.' };
}

function trainingControlsHTML(run, live) {
  const stopped = run.status === 'stopped' || live.status === 'stopped' || live.status === 'none';
  if (live.status === 'offline') return '';
  if (stopped) {
    return `<div class="training-controls">
      <button type="button" class="btn primary small" data-action="training-start">${icon('play', 15)} Training starten</button>
    </div>`;
  }
  return `<div class="training-controls">
    <button type="button" class="btn small ${live.paused ? 'primary' : ''}" data-action="pause-toggle">${icon(live.paused ? 'play' : 'pause', 15)} ${live.paused ? 'Fortsetzen' : 'Pausieren'}</button>
    <button type="button" class="btn small" data-action="training-stop">Stoppen</button>
  </div>`;
}

function chartExplain(metric) {
  if (metric === 'score') return 'So gut ist die trainierte KI gegen feste Testgegner. Jede Linie ist ein Testgegner, nicht die KI selbst. Höher ist besser: 100 % heißt, sie gewinnt jede Partie; 50 % heißt ausgeglichen (Remis zählt halb).';
  if (metric === 'elo') return 'Elo ist hier nur der relative Vorsprung gegenüber dem jeweiligen Testgegner (0 = gleich, +200 = deutlich stärker, −200 = schwächer). Die Anker sind unterschiedlich stark: Zufall < Materialgier < Minimax T2 < Minimax T3. Deshalb liegt die Zufalls-Linie meist höher als die Materialgier-Linie, obwohl Materialgier klar stärker als Zufall spielt. Kein absoluter Menschen- oder FIDE-Elo-Wert; jede Linie ist ein eigener Testgegner, nicht die KI selbst.';
  return 'Durchschnittliche Belohnung pro Lernpartie aus Sicht von Weiß. Positiv heißt gut für Weiß. Der Wert besteht aus Sieg/Niederlage plus den Zwischenboni (siehe unten).';
}

function hfTagLabel(tag) {
  const map = {
    best: 'bester Zug', good: 'gut', inaccuracy: 'Ungenauigkeit', mistake: 'Fehler', blunder: 'Patzer',
    error: 'Fehler', pin: 'Fesselung', fork: 'Gabel', check: 'Schach', forcing: 'Tempocheck',
    hanging_queen: 'Dame en prise', queen_sacrifice: 'Damenopfer', missing_queen: 'Dame fehlt',
    hanging_piece: 'Figur en prise', bad_trade: 'schlechter Tausch', missed_capture: 'Schlag verpasst',
    missed_check: 'Schach verpasst', missed_mate: 'Matt verpasst', missed_fork: 'Gabel verpasst',
    missed_pin: 'Fesselung verpasst', mate: 'Matt', promotion: 'Umwandlung',
  };
  return map[tag] || tag;
}
function hfUpdateText(u) {
  if (!u) return '—';
  return `${fmtNum(u.loss_before, 2)} → ${fmtNum(u.loss_after, 2)}`;
}
function humanFeedbackHTML() {
  const hf = state.data && state.data.human_feedback;
  if (!hf) return '';
  const last = hf.last_update || null;
  const recent = hf.recent_updates || [];
  const qual = Object.entries(hf.qualities || {}).sort((a, b) => b[1] - a[1])
    .map(([q, n]) => `${esc(hfTagLabel(q))} ${fmtInt(n)}`).join(' · ');
  const tags = Object.entries(hf.tags || {}).slice(0, 8)
    .map(([t, n]) => `${esc(hfTagLabel(t))} ${fmtInt(n)}`).join(' · ');
  let influence = `<span class="cp-empty">Noch kein Update. Analysierte Partien werden zwischen zwei Runden mit einem kleinen, begrenzten Lernschritt genutzt.</span>`;
  if (last) {
    const holdDelta = last.holdout_loss_before != null && last.holdout_loss_after != null
      ? last.holdout_loss_after - last.holdout_loss_before : null;
    const holdCls = holdDelta != null && holdDelta > 0.05 ? 'hf-warn' : '';
    influence = `<div class="hf-lines">
      <span>Training <strong class="num">${hfUpdateText(last)}</strong></span>
      <span>Holdout <strong class="num ${holdCls}">${hfUpdateText(last)}</strong></span>
      <span>Holdout Top-1 <strong class="num">${fmtPct(last.holdout_top1_before, 0)} → ${fmtPct(last.holdout_top1_after, 0)}</strong></span>
      <span>Top-1 Training <strong class="num">${fmtPct(last.train_top1_before, 0)} → ${fmtPct(last.train_top1_after, 0)}</strong></span>
      ${last.rolled_back ? '<span class="hf-warn">Update zurückgerollt</span>' : ''}
      <span class="muted">Update #${fmtInt(last.id)} · Partie #${fmtInt(last.game_id)} · ${fmtInt(last.steps)} Schritte</span>
    </div>`;
  }
  const rows = recent.slice(0, 5).map(u => `<div class="hf-row">
    <span class="num" data-label="Update">#${fmtInt(u.id)}</span>
    <span class="num" data-label="Training / Holdout">${fmtInt(u.train_positions)} / ${fmtInt(u.holdout_positions)}</span>
    <span class="num" data-label="Trainingsfehler">${fmtNum(u.loss_before, 2)} → ${fmtNum(u.loss_after, 2)}</span>
    <span class="num" data-label="Holdout-Fehler">${fmtNum(u.holdout_loss_before, 2)} → ${fmtNum(u.holdout_loss_after, 2)}</span>
    <span data-label="Status">${u.rolled_back ? 'zurückgerollt' : fmtInt(u.steps) + ' Schritte'}</span>
  </div>`).join('');
  const details = recent.length ? `<details class="fold">
    <summary>Letzte Updates, Fehlerbilder &amp; Muster</summary>
    <div class="hf-table" role="table" aria-label="Letzte Feedback-Updates">
      <div class="hf-row head" role="row"><span>Update</span><span>Training / Holdout</span><span>Trainingsfehler</span><span>Holdout-Fehler</span><span>Status</span></div>
      ${rows}
    </div>
    <div class="hf-meta">${qual ? `<span>Qualität der menschlichen Züge: ${qual}</span>` : ''}${tags ? `<span>Häufige Muster: ${tags}</span>` : ''}</div>
  </details>` : '';
  return `<section class="panel" id="human-feedback-panel" aria-label="Menschliches Feedback">
    <div class="panel-head">
      <h2>Menschliches Feedback ${info(INFO.human_feedback, { title: 'Menschliche Partien als Feedback' })}</h2>
      <span class="sub">${(state.data.stockfish != null ? state.data.stockfish : state.data.stockfish_available) ? 'Stockfish verfügbar' : 'Stockfish fehlt'} · getrennt von PPO</span>
    </div>
    <div class="hf-stats">
      <div><span class="v num">${fmtInt(hf.games_total)}</span><span class="l">Partien gespeichert</span></div>
      <div><span class="v num">${fmtInt(hf.games_analyzed)}</span><span class="l">analysiert</span></div>
      <div><span class="v num">${fmtInt(hf.games_pending)}</span><span class="l">warten</span></div>
      <div><span class="v num">${fmtInt(hf.positions_total)}</span><span class="l">Stellungen</span></div>
      <div><span class="v num">${fmtInt(hf.positions_train)}</span><span class="l">Training</span></div>
      <div><span class="v num">${fmtInt(hf.positions_trained)}</span><span class="l">genutzt</span></div>
      <div><span class="v num">${fmtInt(hf.positions_holdout)}</span><span class="l">Holdout</span></div>
      <div><span class="v num">${fmtInt(hf.updates_total)}</span><span class="l">Updates</span></div>
    </div>
    <div class="hf-influence"><span class="hf-label">Letzter Einfluss ${info(INFO.human_update, { title: 'Vorher/Nachher' })}</span>${influence}</div>
    ${details}
  </section>`;
}

function renderLive() {
  const d = state.data;
  const m = d.latest_metric;
  const live = d.live;
  const run = d.run;
  const profile = d.reward_profile || {};
  const cfg = run.config || {};
  const totalGames = m ? m.games_total : ((live.payload && live.payload.games_total) || 0);
  const iter = m ? m.iteration : (live.iteration || 0);
  const showcaseIter = (d.showcase && d.showcase.length) ? d.showcase[0].iteration : iter;
  const best = d.best_checkpoint;
  const evalIter = d.evals && d.evals.length ? d.evals[0].iteration : null;
  const bestComp = best && best.eval_composite != null ? best.eval_composite : null;
  const hasRound = m && m.white_win_rate != null;
  const roundW = hasRound ? m.white_win_rate : 0;
  const roundD = hasRound ? m.draw_rate : 0;
  const roundL = hasRound ? m.black_win_rate : 0;
  const nRound = m ? (m.games_in_iter || 0) : 0;
  const activity = activityInfo(live, cfg);
  const metric = state.chartMetric;
  const lb = state.liveBoard;
  const chartTabs = [['score', 'Siegquote'], ['elo', 'Elo relativ'], ['reward', 'Reward']];

  let banner = '';
  if (live.status === 'offline') {
    banner = `<div class="banner error"><span>Trainer nicht erreichbar${live.heartbeat_age_s != null ? ` (vor ${fmtNum(live.heartbeat_age_s, 0)} s)` : ''} ${info('Der Dienst startet automatisch neu und macht am letzten gespeicherten Checkpoint weiter.', { title: 'Offline' })}</span></div>`;
  } else if (live.status === 'paused') {
    banner = `<div class="banner note"><span>Training pausiert ${info('Mit „Fortsetzen“ läuft das Training nach dem aktuellen Schritt weiter.', { title: 'Pausiert' })}</span></div>`;
  } else if (live.status === 'stopped') {
    banner = `<div class="banner note"><span>Training gestoppt ${info('Gespeicherte Versionen bleiben erhalten und sind im Spielmodus nutzbar. Über „Training starten“ setzt der Lauf am letzten Checkpoint fort.', { title: 'Gestoppt' })}</span></div>`;
  }

  els.view.innerHTML = `<div class="view">
    <div class="page-head">
      <h1>Live ${info(`${INFO.live_page} Startaufstellung: ${gameType() === 'chess' ? INFO.startstellung_chess : INFO.startstellung}`, { title: 'Lauf & Profil' })}</h1>
      <div class="page-context"><span class="ctx-strong">${esc(profile.label || run.reward_profile)}</span><span class="ctx-sep">·</span><span class="ctx-run">${esc(run.name)}</span></div>
    </div>
    ${banner}
    <div class="live-grid">
      <section class="panel" aria-label="Beispielpartie">
        <div class="panel-head">
          <h2>Beispielpartie ${info(INFO.live_board)}</h2>
          <div class="live-board-tools">
            <span class="sub">Runde ${fmtInt(showcaseIter || 0)}</span>
            <button type="button" class="btn icon" data-action="live-board-toggle" aria-label="${lb.playing ? 'Vorschau pausieren' : 'Vorschau abspielen'}">${icon(lb.playing ? 'pause' : 'play')}</button>
          </div>
        </div>
        <div class="board-column">
          <div class="board-wrap board-stage" id="live-board-wrap">${boardHTML(initialBoardForMode(), null, {})}</div>
          <div class="board-caption">
            <div class="moves-line" id="live-moves-line">Warte auf Partien …</div>
            <div class="showcase-nav">
              <button type="button" class="btn icon" data-action="live-board-prev" id="live-showcase-prev" aria-label="Vorherige Beispielpartie">${icon('chevLeft')}</button>
              <span class="showcase-counter num" id="live-showcase-counter">– / –</span>
              <button type="button" class="btn icon" data-action="live-board-next" id="live-showcase-next" aria-label="Nächste Beispielpartie">${icon('chevRight')}</button>
            </div>
          </div>
          <div class="showcase-meta" id="live-showcase-meta"></div>
          <div class="live-speed-row">
            <span class="flabel">Tempo</span>
            <div class="seg speed-seg" role="group" aria-label="Abspieltempo 1 bis 5">
              ${[0, 1, 2, 3, 4].map(i => `<button type="button" data-action="live-speed-set" data-idx="${i}" class="${lb.speedIdx === i ? 'active' : ''}" aria-pressed="${lb.speedIdx === i}">${i + 1}×</button>`).join('')}
            </div>
            ${info(INFO.live_speed, { title: 'Tempo & Auto-Weiter' })}
          </div>
        </div>
      </section>
      <div class="live-side">
        <section class="panel" aria-label="Was gerade passiert">
          <div class="panel-head"><h2>Was gerade passiert</h2><span class="sub">Runde ${fmtInt(iter)} ${info(INFO.runde)}</span></div>
          <div class="activity">
            <div class="activity-title"><i class="status-dot"></i><span>${esc(activity.title)}</span>${info(activity.text, { title: 'Status' })}</div>
            ${trainingControlsHTML(run, live)}
          </div>
          <div class="hero-stat">
            <div class="value num">${fmtInt(totalGames)}</div>
            <div class="label">gespielte Lernpartien ${info(INFO.partien)}</div>
          </div>
          <div class="stat-trio">
            <div><span class="v num">${m ? fmtNum(m.games_per_sec, 1) : '—'}</span><span class="l">Partien/s ${info(INFO.partien_pro_s)}</span></div>
            <div><span class="v num">${fmtInt(cfg.parallel_games)}</span><span class="l">parallel ${info(INFO.parallel)}</span></div>
            <div><span class="v num">${m ? fmtNum(m.avg_plies, 1) : '—'}</span><span class="l">Züge Ø ${info(INFO.zuege)}</span></div>
          </div>
          <div class="round-block">
            <div class="round-title"><span class="rt-label">Ergebnisse dieser Runde ${info(INFO.ergebnisse)}</span><span class="num">${hasRound ? fmtInt(nRound) + ' Partien' : '—'}</span></div>
            <div class="wl-bar" role="img" aria-label="Ergebnisse der aktuellen Runde: Weiß gewinnt ${fmtPct(roundW)}, Remis ${fmtPct(roundD)}, Schwarz gewinnt ${fmtPct(roundL)}">
              ${hasRound ? `<span class="w" style="width:${(roundW * 100).toFixed(2)}%"></span><span class="d" style="width:${(roundD * 100).toFixed(2)}%"></span><span class="l" style="width:${(roundL * 100).toFixed(2)}%"></span>` : ''}
            </div>
            <div class="legend">
              <span><i class="w"></i>Weiß gewinnt <strong class="num">${fmtPct(roundW, 0)}</strong> <span class="cnt">${hasRound ? Math.round(nRound * roundW) : ''}</span></span>
              <span><i class="d"></i>Remis <strong class="num">${fmtPct(roundD, 0)}</strong> <span class="cnt">${hasRound ? Math.round(nRound * roundD) : ''}</span></span>
              <span><i class="l"></i>Schwarz gewinnt <strong class="num">${fmtPct(roundL, 0)}</strong> <span class="cnt">${hasRound ? Math.round(nRound * roundL) : ''}</span></span>
            </div>
          </div>
          <div class="stat-foot">
            <span class="sf-item">Reward-Bonus α <strong class="num">${m ? fmtNum(m.shaping_alpha, 2) : '—'}</strong> ${info(INFO.shaping_alpha)}</span>
            <span class="sf-item">Entropie <strong class="num">${m ? fmtNum(m.entropy, 3) : '—'}</strong> ${info(INFO.entropie)}</span>
          </div>
        </section>
        <section class="panel" aria-label="Beste Version">
          <div class="panel-head">
            <h2>Beste Version ${info(INFO.beste_version)}</h2>
            <span class="sub">${best ? `${fmtInt(best.games_played)} Partien · Runde ${fmtInt(best.iteration)}` : ''}</span>
          </div>
          <div class="best-summary">
            <div><span class="best-num num">${bestComp != null ? fmtPct(bestComp, 0) : '—'}</span><span class="best-label">Gesamtnote ${info(INFO.gesamtnode)}</span></div>
            <button type="button" class="btn-text" data-action="goto-history">Alle Versionen</button>
          </div>
          <div id="live-evals"></div>
        </section>
      </div>
    </div>
    <section class="panel" aria-label="Menschliches Feedback" id="human-feedback-panel"></section>
    <section class="panel" aria-label="Lernkurve">
      <div class="panel-head">
        <h2 id="live-chart-title">Lernkurve ${info(chartExplain(metric), { title: 'So liest du die Kurve' })}</h2>
        <div class="seg" role="group" aria-label="Diagramm-Kennzahl">
          ${chartTabs.map(([id, label]) => `<button type="button" data-action="chart-metric" data-metric="${id}" class="${metric === id ? 'active' : ''}" aria-pressed="${metric === id}">${label}</button>`).join('')}
        </div>
      </div>
      <div class="chart-area" id="live-chart"></div>
      <div class="chart-legend-grid" id="live-chart-legend"></div>
    </section>
    <section class="panel" aria-label="Reward-Shaping">
      <div class="panel-head">
        <h2>Wofür die KI belohnt wird ${info(INFO.reward_all)}</h2>
        <span class="sub">Reward-Shaping · ${esc(profile.label || '—')}</span>
      </div>
      <div class="rbar-list" id="reward-bars"></div>
      <details class="fold"><summary>Werte &amp; α</summary><div class="panel-note" id="reward-note"></div></details>
    </section>
    <details class="explainer" id="explainer" ${localStorage.getItem('tc.explainer') === 'open' ? 'open' : ''}>
      <summary>So funktioniert das Training <span class="explainer-hint">in 3 Schritten</span></summary>
      <div class="explainer-steps">
        <div class="explainer-step"><span class="step-no">1</span><div><strong>Spielen</strong><p>Die KI spielt Partien gegen sich selbst, ältere Versionen und einfache Gegner.</p></div></div>
        <div class="explainer-step"><span class="step-no">2</span><div><strong>Belohnen</strong><p>Ergebnis zählt am meisten; kleine Zwischenboni bewerten Material, Figurensicherheit, Entwicklung und Taktik.</p></div></div>
        <div class="explainer-step"><span class="step-no">3</span><div><strong>Lernen &amp; Prüfen</strong><p>PPO passt das Netz an; feste Testgegner messen den Fortschritt. Menschliche Partien fließen getrennt und begrenzt als geprüftes Feedback ein.</p></div></div>
      </div>
    </details>
  </div>`;

  const ex = document.getElementById('explainer');
  if (ex) ex.addEventListener('toggle', () => localStorage.setItem('tc.explainer', ex.open ? 'open' : 'closed'));
  renderHumanFeedback();
  renderRewardBars();
  renderLiveEvals();
  updateLiveBoardDom();
  updateShowcaseNav();
  updateChartSection();
}

function renderHumanFeedback() {
  const el = document.getElementById('human-feedback-panel');
  if (!el) return;
  const html = humanFeedbackHTML();
  if (!html) { el.remove(); return; }
  el.outerHTML = html;
}

function renderRewardBars() {
  const el = document.getElementById('reward-bars');
  if (!el) return;
  const m = state.data && state.data.latest_metric;
  const profile = (state.data && state.data.reward_profile) || {};
  const note = document.getElementById('reward-note');
  if (!m) {
    el.innerHTML = '<div class="cp-empty">Noch keine Reward-Daten.</div>';
    if (note) note.textContent = '';
    return;
  }
  const parts = (m.reward_components && typeof m.reward_components === 'object') ? m.reward_components : {};
  if (!Object.keys(parts).length) REWARD_ORDER.forEach(k => { if (m['reward_' + k] != null) parts[k] = m['reward_' + k]; });
  const keys = rewardComponentKeys(parts, profile.weights || {});
  const vals = keys.map(key => [key, REWARD_LABELS[key] || key, Number(parts[key] != null ? parts[key] : (m['reward_' + key] || 0))]);
  const maxAbs = Math.max(0.005, ...vals.map(v => Math.abs(v[2])));
  el.innerHTML = vals.map(([key, label, val]) => {
    const w = Math.min(50, Math.abs(val) / maxAbs * 50);
    const pos = val >= 0;
    const style = pos ? `left:50%;width:${val === 0 ? 0 : Math.max(w, 0.7)}%` : `right:50%;width:${Math.max(w, 0.7)}%`;
    return `<div class="rbar-row">
      <div class="rlabel" title="${esc(label)}">${esc(REWARD_SHORT[key] || label)}</div>
      <div class="rbar-track"><div class="fill ${pos ? 'pos' : 'neg'}" style="${style}"></div></div>
      <div class="rval ${val < 0 ? 'neg' : ''}">${fmtSigned(val, 3)}</div>
    </div>`;
  }).join('');
  if (note) {
    const desc = profile.description ? `${profile.description} ` : '';
    const ws = keys.filter(k => k !== 'outcome' && profile.weights && profile.weights[k] != null)
      .map(k => `${REWARD_SHORT[k] || k} ×${fmtNum(profile.weights[k], 2)}`).join(' · ');
    note.textContent = `${desc}Mittel pro Partie aus Sicht von Weiß: positiv = gut für Weiß. Aktuell α = ${fmtNum(m.shaping_alpha, 2)} (Start ${fmtNum(profile.alpha_start, 2)} → Ziel ${fmtNum(profile.alpha_end, 2)}).${ws ? ` Gewichte: ${ws}.` : ''}`;
  }
}

function renderLiveEvals() {
  const el = document.getElementById('live-evals');
  if (!el) return;
  const evals = state.data.evals || [];
  if (!evals.length) {
    el.innerHTML = '<div class="cp-empty">Die erste Prüfung läuft nach der ersten Trainingsrunde.</div>';
    return;
  }
  const byOpp = {};
  evals.forEach(e => { byOpp[e.opponent] = e; });
  el.innerHTML = `<div class="eval-list">${anchorOrder().filter(id => byOpp[id]).map(id => {
    const e = byOpp[id];
    const pct = Math.max(0, Math.min(100, (e.score || 0) * 100));
    const lbl = anchorLabel(id);
    const extra = [];
    if (e.ply_cap_rate != null) extra.push(`${fmtPct(e.ply_cap_rate, 0)} Ply-Cap`);
    if (e.openings) extra.push(`${fmtInt(e.openings)} Eröffnungen`);
    const meta = `${e.wins} S · ${e.draws} R · ${e.losses} N${extra.length ? ' · ' + extra.join(' · ') : ''}`;
    const tip = `Relatives Elo gegen ${esc(lbl)}: ${fmtSigned(e.elo, 0)} (95-%-Intervall ${fmtSigned(e.elo_ci_low, 0)} bis ${fmtSigned(e.elo_ci_high, 0)}). Kein absoluter Elo-Wert.`;
    return `<div class="eval-row" title="${tip}">
      <div class="eval-label">${esc(lbl)}<span>${meta}</span></div>
      <div class="eval-bar" role="img" aria-label="${fmtPct(e.score, 0)} gegen ${esc(lbl)}"><span style="width:${pct.toFixed(1)}%"></span></div>
      <div class="eval-pct num">${fmtPct(e.score, 0)}</div>
    </div>`;
  }).join('')}</div>`;
}

/* ---------------- Live showcase board ---------------- */

function setLiveShowcase(showcase) {
  const lb = state.liveBoard;
  const list = (showcase || []).slice();
  // Keep the game currently on screen at the front until it is finished, so new
  // training iterations never interrupt a running example game or reset the counter.
  if (lb.currentId && lb.detail) {
    const g = lb.detail.game;
    if (!list.some(x => x.id === lb.currentId)) {
      list.unshift({ id: g.id, iteration: g.iteration, white_agent: g.white_agent, black_agent: g.black_agent, white_kind: g.white_kind, black_kind: g.black_kind, result: g.result, termination: g.termination, plies: g.plies, created_at: g.created_at });
    }
  }
  lb.games = list;
  if (!lb.games.length) {
    if (!lb.detail) { lb.currentId = null; lb.index = 0; }
    return;
  }
  if (!lb.detail || !lb.currentId) {
    loadLiveGame(0);
  } else {
    const idx = lb.games.findIndex(g => g.id === lb.currentId);
    if (idx >= 0) lb.index = idx;
  }
}

function rememberSeen(id) {
  const lb = state.liveBoard;
  lb.seen = lb.seen.filter(x => x !== id);
  lb.seen.push(id);
  if (lb.seen.length > 12) lb.seen = lb.seen.slice(-12);
}

async function loadLiveGame(index) {
  const lb = state.liveBoard;
  const list = lb.games || [];
  if (!list.length) return;
  index = ((index % list.length) + list.length) % list.length;
  lb.index = index;
  const game = list[index];
  lb.currentId = game.id;
  lb.ply = 0;
  lb.holdUntil = 0;
  lb.lastAdvance = performance.now();
  lb.error = null;
  rememberSeen(game.id);
  if (lb.cache.has(game.id)) {
    lb.detail = lb.cache.get(game.id);
    updateLiveBoardDom();
    updateShowcaseNav();
    return;
  }
  lb.detail = null;
  lb.loadToken++;
  const token = lb.loadToken;
  updateLiveBoardDom();
  updateShowcaseNav();
  try {
    const detail = await api('/api/games/' + game.id);
    if (lb.cache.size > 40) { const first = lb.cache.keys().next().value; lb.cache.delete(first); }
    lb.cache.set(game.id, detail);
    if (token !== lb.loadToken || lb.currentId !== game.id) return;
    lb.detail = detail;
    updateLiveBoardDom();
    updateShowcaseNav();
  } catch (err) {
    if (token !== lb.loadToken) return;
    lb.error = err.message;
    updateLiveBoardDom();
  }
}

function cycleShowcase(dir) {
  const lb = state.liveBoard;
  const list = lb.games || [];
  if (!list.length) return;
  if (list.length === 1) { loadLiveGame(0); return; }
  const curIdx = list.findIndex(g => g.id === lb.currentId);
  const idx = curIdx < 0 ? (dir > 0 ? 0 : list.length - 1) : ((curIdx + dir) % list.length + list.length) % list.length;
  loadLiveGame(idx);
}

function autoNextShowcase() {
  const lb = state.liveBoard;
  const list = lb.games || [];
  if (!list.length) return;
  if (list.length === 1) { loadLiveGame(0); return; }
  const curIdx = list.findIndex(g => g.id === lb.currentId);
  const start = curIdx < 0 ? -1 : curIdx;
  for (let step = 1; step <= list.length; step++) {
    const idx = ((start + step) % list.length + list.length) % list.length;
    const g = list[idx];
    if (g.id !== lb.currentId && !lb.seen.includes(g.id)) { loadLiveGame(idx); return; }
  }
  cycleShowcase(1);
}

function updateLiveBoardDom() {
  if (state.tab !== 'live') return;
  const lb = state.liveBoard;
  const wrap = document.getElementById('live-board-wrap');
  if (!wrap) return;
  const ml = document.getElementById('live-moves-line');
  const meta = document.getElementById('live-showcase-meta');
  const detail = lb.detail;
  if (!detail) {
    wrap.innerHTML = boardHTML(initialBoardForMode(), null, { label: gameType() === 'chess' ? 'Startstellung von Schach' : 'Startstellung von Tiny Chess' });
    if (ml) ml.textContent = lb.error ? `Partie konnte nicht geladen werden: ${lb.error}` : (lb.games.length ? 'Lade Partie …' : 'Warte auf die ersten Partien …');
    if (meta) meta.innerHTML = '';
    return;
  }
  const b = boardFromDetail(detail, lb.ply);
  lb.ply = b.ply;
  const g = detail.game;
  const ended = b.ply >= b.maxPly;
  const label = b.lm ? `Stellung nach ${b.lm.notation}` : 'Startstellung von Tiny Chess';
  let html = boardHTML(b.st.board, b.lm, { check: b.st.check, turn: b.st.turn, label });
  if (ended) {
    const remis = g.result === '1/2-1/2';
    html += `<div class="board-result" role="status">
      <div class="br-kicker">Partie beendet</div>
      <div class="br-result ${remis ? 'remis' : ''}">${esc(resultLabel(g.result))}</div>
      <div class="br-sub">${esc(termSentence(g.termination))}</div>
      <div class="br-count" id="live-countdown"></div>
      <div class="br-actions">
        <button type="button" class="btn primary" data-action="live-next-game">Nächste Partie</button>
        <button type="button" class="btn" data-action="live-replay">Nochmal</button>
      </div>
    </div>`;
  }
  wrap.innerHTML = html;
  if (ml) {
    ml.innerHTML = ended
      ? `Partie beendet nach <strong>${b.maxPly}</strong> Zügen`
      : (b.lm ? `Zug <strong>${lb.ply}</strong> von ${b.maxPly} · <strong>${esc(b.lm.notation)}</strong>` : `Startstellung · ${b.maxPly} Züge`);
  }
  if (meta) {
    meta.innerHTML = `<span>Weiß <strong>${esc(agentName(g.white_agent))}</strong></span><span>Schwarz <strong>${esc(agentName(g.black_agent))}</strong></span>`;
  }
  updateLiveCountdown();
}

function updateLiveCountdown() {
  const el = document.getElementById('live-countdown');
  if (!el) return;
  const lb = state.liveBoard;
  if (!lb.holdUntil) { el.textContent = ''; return; }
  if (!lb.playing) { el.textContent = 'Pausiert – mit Abspielen geht es weiter.'; return; }
  const sec = Math.max(0, Math.ceil((lb.holdUntil - performance.now()) / 1000));
  el.textContent = `Nächste Partie in ${sec} s`;
}

function updateShowcaseNav() {
  if (state.tab !== 'live') return;
  const lb = state.liveBoard;
  const n = lb.games.length;
  const curIdx = lb.games.findIndex(g => g.id === lb.currentId);
  const counter = document.getElementById('live-showcase-counter');
  const prev = document.getElementById('live-showcase-prev');
  const next = document.getElementById('live-showcase-next');
  if (counter) counter.textContent = n ? (curIdx >= 0 ? `${curIdx + 1} / ${n}` : `– / ${n}`) : '– / –';
  [prev, next].forEach(b => { if (b) b.disabled = n <= 1; });
}

function liveBoardTick() {
  if (state.tab !== 'live') return;
  const lb = state.liveBoard;
  if (!lb.detail) return;
  const now = performance.now();
  const maxPly = (lb.detail.states || []).length - 1;
  if (lb.ply >= maxPly) {
    if (!lb.holdUntil) lb.holdUntil = now + 2000;
    updateLiveCountdown();
    if (lb.playing && now >= lb.holdUntil) autoNextShowcase();
    return;
  }
  if (!lb.playing) return;
  if (now - lb.lastAdvance >= lb.speedMs) {
    lb.lastAdvance = now;
    lb.ply = Math.min(maxPly, lb.ply + 1);
    if (lb.ply >= maxPly) lb.holdUntil = now + 2000;
    updateLiveBoardDom();
  }
}

/* ---------------- Live chart & legend ---------------- */

function swatchSVG(a) {
  const dash = a.dash ? ` stroke-dasharray="${a.dash}"` : '';
  return `<svg width="30" height="14" viewBox="0 0 30 14" aria-hidden="true">
    <line x1="1" y1="7" x2="29" y2="7" stroke="${a.color}" stroke-width="2.4"${dash}/>
    ${markerSVG(a.marker, 15, 7, a.color, 3.4)}
  </svg>`;
}

function drawLiveChart() {
  const d = state.data;
  if (!d) return;
  const metric = state.chartMetric;
  const gamesByIter = new Map((d.metrics || []).map(m => [m.iteration, m.games_total]));
  let cfg;
  let series = [];
  if (metric === 'score' || metric === 'elo') {
    const groups = new Map();
    for (const e of (d.eval_history || [])) {
      if (!groups.has(e.opponent)) groups.set(e.opponent, []);
      const x = e.games != null ? e.games : gamesByIter.get(e.iteration);
      if (x == null) continue;
      groups.get(e.opponent).push([x, metric === 'score' ? e.score : e.elo]);
    }
    series = anchorOrder().filter(id => groups.has(id) && groups.get(id).length).map(id => {
      const a = anchorMeta(id);
      return {
        id, name: a.label, color: a.color, dash: a.dash, marker: a.marker,
        points: groups.get(id).slice(),
      };
    });
    cfg = {
      series, focus: state.chartFocus,
      yMin: metric === 'score' ? 0 : undefined, yMax: metric === 'score' ? 1 : undefined,
      yTicks: metric === 'score' ? [0, 0.25, 0.5, 0.75, 1] : undefined,
      yFmt: metric === 'score' ? (v => fmtPct(v, 0)) : (v => fmtSigned(v, 0)),
      xFmt: v => fmtInt(v), tooltipTitle: x => `${fmtInt(x)} Partien`,
      emptyText: 'Noch keine Prüfungsergebnisse. Die erste Prüfung läuft nach der ersten Trainingsrunde.',
      ariaLabel: metric === 'score' ? 'Siegquote gegen feste Testgegner' : 'Elo gegen feste Testgegner',
    };
  } else {
    series = [{ id: 'reward', name: 'Belohnung pro Partie', color: '#e2b45c', dash: '', marker: 'none', points: (d.metrics || []).map(m => [m.games_total, m.reward_mean]) }];
    cfg = {
      series, zeroLine: true, yFmt: v => fmtSigned(v, 2), xFmt: v => fmtInt(v),
      tooltipTitle: x => `${fmtInt(x)} Partien`,
      emptyText: 'Noch keine Reward-Daten.', ariaLabel: 'Belohnung pro Partie im Training',
    };
  }
  drawChart('live-chart', cfg);
  renderLiveLegend(metric, series);
}

function renderLiveLegend(metric, series) {
  const el = document.getElementById('live-chart-legend');
  if (!el) return;
  if (metric === 'reward') {
    el.innerHTML = `<div class="chart-legend-line"><span><i></i>Belohnung pro Partie (Mittelwert, Sicht Weiß)</span></div>`;
    return;
  }
  const byId = {};
  series.forEach(s => { byId[s.id] = s; });
  el.innerHTML = anchorOrder().map(id => {
    const a = anchorMeta(id);
    const s = byId[id];
    const last = s && s.points.length ? s.points[s.points.length - 1][1] : null;
    const focused = state.chartFocus === id;
    const dim = state.chartFocus && !focused;
    return `<button type="button" class="legend-item ${focused ? 'focused' : ''} ${dim ? 'dim' : ''}" data-action="chart-focus" data-series="${id}" aria-pressed="${focused}" title="Linie hervorheben">
      <span class="legend-swatch">${swatchSVG(a)}</span>
      <span class="legend-text"><strong>${esc(a.label)}</strong><small>${esc(a.desc)}</small></span>
      <span class="legend-val num">${last != null ? (metric === 'score' ? fmtPct(last, 0) : fmtSigned(last, 0)) : '—'}</span>
    </button>`;
  }).join('');
}

function updateChartSection() {
  const metric = state.chartMetric;
  document.querySelectorAll('[data-action="chart-metric"]').forEach(b => {
    const on = b.dataset.metric === metric;
    b.classList.toggle('active', on);
    b.setAttribute('aria-pressed', String(on));
  });
  const titleInfo = document.querySelector('#live-chart-title .info');
  if (titleInfo) {
    titleInfo.dataset.infoText = chartExplain(metric);
    titleInfo.dataset.infoTitle = 'So liest du die Kurve';
    if (activeInfo === titleInfo) showInfoPopContent(titleInfo), positionInfoPop();
  }
  drawLiveChart();
}

/* ==========================================================================
   History view (lazy loaded)
   ========================================================================== */

async function loadHistory(reset) {
  const h = state.history;
  const runId = state.data && state.data.run ? state.data.run.id : null;
  if (!runId) return;
  if (reset) {
    h.loadedRun = runId; h.items = []; h.total = 0; h.error = null; h.loading = true; h.loadingMore = false;
    h.token++;
    if (state.tab === 'history') renderHistory();
  } else {
    if (h.loading || h.loadingMore || h.items.length >= h.total) return;
    h.loadingMore = true;
    updateHistoryMoreDom();
  }
  const token = h.token;
  const offset = reset ? 0 : h.items.length;
  try {
    const resp = await api(`/api/runs/${encodeURIComponent(runId)}/checkpoints?scope=${encodeURIComponent(h.filter)}&limit=20&offset=${offset}`);
    if (token !== h.token) return;
    h.items = reset ? resp.checkpoints : h.items.concat(resp.checkpoints);
    h.total = resp.total;
    h.counts = resp.counts || h.counts;
    h.loading = false; h.loadingMore = false; h.error = null;
    if (state.tab === 'history') {
      if (reset) renderHistory(); else updateHistoryListDom();
    }
  } catch (err) {
    if (token !== h.token) return;
    h.loading = false; h.loadingMore = false; h.error = err.message || 'Fehler beim Laden';
    if (state.tab === 'history') { if (reset) renderHistory(); else updateHistoryListDom(); }
  }
}

function historyRowsHTML() {
  const h = state.history;
  if (h.loading && !h.items.length) {
    return `<div class="skeleton" style="height:120px"></div><div class="skeleton" style="height:120px;margin-top:16px"></div>`;
  }
  if (h.error && !h.items.length) {
    return `<div class="banner error"><span>${esc(h.error)}</span><button class="btn small" data-action="history-refresh">Erneut laden</button></div>`;
  }
  if (!h.items.length) return '<div class="cp-empty">Keine Versionen in dieser Ansicht.</div>';
  return h.items.map(cp => {
    const evals = cp.eval_summary || [];
    const byOpp = {};
    evals.forEach(e => { byOpp[e.opponent] = e; });
    const evalHTML = evals.length
      ? `<div class="cp-evals">${anchorOrder().filter(id => byOpp[id]).map(id => {
          const e = byOpp[id];
          const pct = Math.max(0, Math.min(100, (e.score || 0) * 100));
          return `<div class="cp-eval-line"><span>${esc(anchorLabel(id))}</span><div class="bar"><span style="width:${pct.toFixed(1)}%"></span></div><span class="val">${fmtPct(e.score, 0)}</span></div>`;
        }).join('')}</div>`
      : `<div class="cp-empty">${cp.kind === 'initial' ? 'Startversion vor dem Training' : 'Keine Prüfung für diese Version gespeichert'}</div>`;
    return `<div class="cp-row">
      <div>
        <div class="cp-title-line"><span class="cp-title">${esc(cpTitle(cp))}</span>${cp.is_best ? '<span class="cp-tag">Bester</span>' : ''}</div>
        <div class="cp-meta">${esc(cpMeta(cp))}</div>
        <div class="cp-actions">
          <button type="button" class="btn-text" data-action="history-games" data-cp="${esc(cp.id)}">Partien ansehen</button>
          <button type="button" class="btn-text" data-action="history-compare" data-cp="${esc(cp.id)}">Mit anderer Version vergleichen</button>
        </div>
      </div>
      ${evalHTML}
    </div>`;
  }).join('');
}

function historyMoreHTML() {
  const h = state.history;
  if (!h.items.length) return '';
  if (h.items.length < h.total) {
    return `<button type="button" class="btn" data-action="history-more" ${h.loadingMore ? 'disabled' : ''}>${h.loadingMore ? 'Lade weitere …' : `Weitere Versionen laden (${fmtInt(h.total - h.items.length)} übrig)`}</button><div id="history-sentinel" class="history-sentinel" aria-hidden="true"></div>`;
  }
  return `<div class="cp-empty">Alle ${fmtInt(h.total)} Versionen geladen.</div>`;
}

function solverPanelHTML() {
  const s = state.data.solver;
  if (!s) {
    return `<section class="panel" aria-label="Startstellung gelöst">
      <div class="panel-head"><h2>Startstellung gelöst? ${info(INFO.solver)}</h2></div>
      <div class="cp-empty">Noch kein Ergebnis des Referenzlösers gespeichert.</div></section>`;
  }
  const isMate = s.value === 'white_win' || s.value === 'black_win';
  const mateText = s.mate_in ? `Matt in ${s.mate_in} Zügen` : 'Matt erzwungen';
  const winner = s.value === 'white_win' ? 'Weiß' : s.value === 'black_win' ? 'Schwarz' : null;
  const verdict = winner ? `${winner} kann immer gewinnen` : 'Kein erzwungenes Matt im Zeitlimit gefunden';
  const model = s.model_comparison;
  let modelLine = '';
  if (model) {
    const prob = model.model_probability != null ? ` (${fmtPct(model.model_probability, 0)})` : '';
    modelLine = model.matches
      ? `<br>Bester Checkpoint spielt wie der Löser: <strong>${esc(model.model_move)}</strong>${prob}.`
      : `<br>Bester Checkpoint spielt <strong>${esc(model.model_move)}</strong>${prob} statt <strong>${esc(model.solver_move || '—')}</strong>.`;
  }
  return `<section class="panel" aria-label="Startstellung gelöst">
    <div class="panel-head"><h2>Startstellung gelöst ${info(INFO.solver + ' Ergebnis: ' + verdict + '.' + (winner ? ' ' + mateText + '.' : '') + (s.best_move ? ' Bester erster Zug: ' + s.best_move + '.' : ''), { title: 'Referenzlöser' })}</h2><span class="sub">Referenzlöser · Alpha-Beta-Suche</span></div>
    <div class="solver-box">
      <div><span class="l">Ergebnis</span><span class="v">${winner ? esc(winner) + ' gewinnt' : 'Unentschieden / offen'}</span></div>
      <div><span class="l">Vorteil</span><span class="v">${winner ? esc(mateText) : '—'}</span></div>
      <div><span class="l">Bester Zug</span><span class="v">${esc(s.best_move || '—')}</span></div>
      <div><span class="l">Rechenaufwand</span><span class="v num">Tiefe ${s.depth_reached} · ${fmtInt(s.nodes)} Stellungen · ${fmtNum(s.elapsed_s, 1)} s</span></div>
    </div>
    <details class="fold"><summary>Hauptvariante &amp; Modellvergleich</summary>
      <div class="solver-note">${s.pv && s.pv.length ? `Beispielhafte Gewinnfolge: <strong>${esc(s.pv.join(' '))}</strong>` : ''}${modelLine}</div>
    </details>
  </section>`;
}

function renderHistory() {
  const h = state.history;
  const cntImp = h.counts && h.counts.important != null ? h.counts.important : null;
  const cntAll = h.counts && h.counts.all != null ? h.counts.all : null;
  els.view.innerHTML = `<div class="view">
    <div class="page-head">
      <h1>Verlauf</h1>
      <div class="page-head-tools">
        <div class="seg" role="group" aria-label="Umfang der Versionen">
          <button type="button" data-action="history-filter" data-filter="important" class="${h.filter === 'important' ? 'active' : ''}" aria-pressed="${h.filter === 'important'}">Wichtigste${cntImp != null ? ` (${fmtInt(cntImp)})` : ''}</button>
          <button type="button" data-action="history-filter" data-filter="all" class="${h.filter === 'all' ? 'active' : ''}" aria-pressed="${h.filter === 'all'}">Alle${cntAll != null ? ` (${fmtInt(cntAll)})` : ''}</button>
        </div>
        <button type="button" class="btn icon" data-action="history-refresh" aria-label="Verlauf aktualisieren" title="Aktualisieren">${icon('refresh')}</button>
      </div>
    </div>
    ${gameType() === 'chess' ? '' : solverPanelHTML()}
    <section class="panel" aria-label="Gespeicherte Versionen">
      <div class="panel-head"><h2>Gespeicherte Versionen ${info(INFO.checkpoints + ' ' + INFO.history, { title: 'Versionen & Balken' })}</h2><span class="sub" id="history-count"></span></div>
      <div class="cp-list" id="cp-list">${historyRowsHTML()}</div>
      <div class="history-more" id="history-more">${historyMoreHTML()}</div>
    </section>
  </div>`;
  updateHistoryCountDom();
  observeHistorySentinel();
}

function updateHistoryCountDom() {
  const h = state.history;
  const el = document.getElementById('history-count');
  if (el) el.textContent = h.loading && !h.items.length ? 'Lade …' : `${fmtInt(h.items.length)} von ${fmtInt(h.total)} angezeigt`;
  const impBtn = document.querySelector('[data-action="history-filter"][data-filter="important"]');
  const allBtn = document.querySelector('[data-action="history-filter"][data-filter="all"]');
  if (h.counts) {
    if (impBtn && h.counts.important != null) impBtn.textContent = `Wichtigste (${fmtInt(h.counts.important)})`;
    if (allBtn && h.counts.all != null) allBtn.textContent = `Alle (${fmtInt(h.counts.all)})`;
  }
}

function updateHistoryMoreDom() {
  const more = document.getElementById('history-more');
  if (more) more.innerHTML = historyMoreHTML();
  observeHistorySentinel();
}

function updateHistoryListDom() {
  const list = document.getElementById('cp-list');
  if (list) list.innerHTML = historyRowsHTML();
  updateHistoryCountDom();
  updateHistoryMoreDom();
}

function observeHistorySentinel() {
  if (historyObserver) { historyObserver.disconnect(); historyObserver = null; }
  const sentinel = document.getElementById('history-sentinel');
  if (!sentinel || typeof IntersectionObserver === 'undefined') return;
  historyObserver = new IntersectionObserver(entries => {
    entries.forEach(en => {
      if (en.isIntersecting) loadHistory(false);
    });
  }, { rootMargin: '420px 0px' });
  historyObserver.observe(sentinel);
}

/* ==========================================================================
   Games view and playback
   ========================================================================== */

function renderGames() {
  const gs = state.games;
  const resultOptions = [['', 'Alle'], ['1-0', 'Weiß gewinnt'], ['1/2-1/2', 'Remis'], ['0-1', 'Schwarz gewinnt']];
  const colorOptions = [['', 'Egal'], ['white', 'Weiß'], ['black', 'Schwarz']];
  const kindOptions = [
    { value: '', label: 'Alle Gegner' }, { value: 'learner', label: 'KI selbst (Lernmodell)' },
    { value: 'snapshot', label: 'Alte KI-Version' }, { value: 'random', label: 'Zufallsgegner' },
    { value: 'greedy', label: 'Materialgier-Gegner' },
  ];
  const f = gs.filters;

  els.view.innerHTML = `<div class="view">
    <div class="page-head"><h1>Partien</h1><div class="page-context num" id="games-count">${gs.total ? fmtInt(gs.total) + ' gespeicherte Partien' : ''}</div></div>
    <div class="panel filters-bar" aria-label="Partien filtern">
      <div class="filter-group"><span class="flabel">Ergebnis</span><div class="seg" role="group" aria-label="Ergebnis filtern">${resultOptions.map(([v, l]) => `<button type="button" data-action="game-filter" data-group="result" data-value="${v}" class="${f.result === v ? 'active' : ''}" aria-pressed="${f.result === v}">${l}</button>`).join('')}</div></div>
      <div class="filter-group"><span class="flabel">KI spielte als</span><div class="seg" role="group" aria-label="Farbe der KI filtern">${colorOptions.map(([v, l]) => `<button type="button" data-action="game-filter" data-group="color" data-value="${v}" class="${f.color === v ? 'active' : ''}" aria-pressed="${f.color === v}">${l}</button>`).join('')}</div></div>
      <div class="filter-group"><span class="flabel">Gegner</span>${dropdown({ options: kindOptions, value: f.kind, ariaLabel: 'Gegner filtern', onChange: v => setGameFilter('kind', v) })}</div>
      <div class="filter-group"><span class="flabel">Version</span><button type="button" class="filter-picker-btn" data-action="open-cp-picker" data-target="games" aria-label="Version filtern"><span>${esc(gs.checkpointLabel || 'Alle Versionen')}</span>${icon('chevron')}</button></div>
    </div>
    <section class="panel" id="playback-panel" aria-label="Ausgewählte Partie">${playbackHTML()}</section>
    <section class="panel" aria-label="Gespeicherte Partien">
      <div class="panel-head"><h2>Gespeicherte Partien</h2><button type="button" class="btn icon" data-action="games-refresh" aria-label="Partienliste aktualisieren" title="Aktualisieren">${icon('refresh')}</button></div>
      <div class="games-table-head"><span>Ergebnis</span><span>Weiß</span><span>Schwarz</span><span>Runde</span><span>Züge</span></div>
      <div id="games-list-body">${gamesRowsHTML()}</div>
      <div class="games-more" id="games-more">${gamesMoreHTML()}</div>
    </section>
  </div>`;
  afterPlaybackRender();
}

function gamesRowsHTML() {
  const gs = state.games;
  if (gs.loadingList && !gs.list.length) return '<div class="games-empty">Lade Partien …</div>';
  if (gs.error && !gs.list.length) return `<div class="games-empty">${esc(gs.error)}</div>`;
  if (!gs.list.length) return '<div class="games-empty">Keine Partien für diese Filter gefunden.</div>';
  return gs.list.map(g => `<button type="button" class="game-row ${g.id === gs.selectedId ? 'active' : ''}" data-action="game-select" data-id="${g.id}" aria-pressed="${g.id === gs.selectedId}">
    <span class="g-result"><i class="g-dot ${resultDot(g.result)}"></i>${esc(resultLabel(g.result))}</span>
    <span class="g-agent">${esc(agentName(g.white_agent))}</span>
    <span class="g-agent">${esc(agentName(g.black_agent))}</span>
    <span class="g-num">Runde ${g.iteration}</span>
    <span class="g-num">${g.plies} Züge</span>
    <span class="g-mobile">${esc(agentName(g.white_agent))} gegen ${esc(agentName(g.black_agent))} · Runde ${g.iteration} · ${g.plies} Züge</span>
  </button>`).join('');
}

function gamesMoreHTML() {
  const gs = state.games;
  if (!gs.list.length || gs.list.length >= gs.total) return '';
  return `<button type="button" class="btn" data-action="games-more" ${gs.loadingList ? 'disabled' : ''}>${gs.loadingList ? 'Lade …' : `Mehr laden (${fmtInt(gs.total - gs.list.length)} weitere)`}</button>`;
}

function updateGamesListDom() {
  const body = document.getElementById('games-list-body');
  if (body) body.innerHTML = gamesRowsHTML();
  const more = document.getElementById('games-more');
  if (more) more.innerHTML = gamesMoreHTML();
  const count = document.getElementById('games-count');
  if (count) count.textContent = gs_totalLabel();
}
function gs_totalLabel() { const gs = state.games; return gs.total ? `${fmtInt(gs.total)} gespeicherte Partien` : ''; }

function playbackHTML() {
  const gs = state.games;
  if (gs.loadingDetail && !gs.detail) {
    return `<div class="playback-head"><h2>Ausgewählte Partie</h2></div><div class="skeleton" style="height:420px"></div>`;
  }
  if (gs.error) {
    return `<div class="playback-head"><h2>Ausgewählte Partie</h2></div><div class="banner error"><span>${esc(gs.error)}</span><button class="btn small" data-action="game-retry">Erneut laden</button></div>`;
  }
  if (!gs.detail) {
    return `<div class="playback-head"><h2>Ausgewählte Partie</h2></div><div class="empty-state" style="padding:36px 12px"><p>Wähle unten eine Partie aus der Liste.</p></div>`;
  }
  const detail = gs.detail;
  const g = detail.game;
  const b = boardFromDetail(detail, gs.ply);
  gs.ply = b.ply;
  const ply = b.ply, maxPly = b.maxPly;
  const lm = b.lm;
  const moves = detail.moves || [];
  const board = boardHTML(b.st.board, lm, { check: b.st.check, turn: b.st.turn, label: lm ? `Stellung nach ${lm.notation}` : 'Startstellung' });
  const nextCapture = moves.findIndex((m, i) => i + 1 > ply && detail.states[i + 1].last_move && detail.states[i + 1].last_move.capture);
  const nextCheck = moves.findIndex((m, i) => i + 1 > ply && detail.states[i + 1].last_move && detail.states[i + 1].last_move.check);
  const isMate = moves.some((m, i) => detail.states[i + 1].last_move && detail.states[i + 1].last_move.mate);
  const canJumpCapture = nextCapture >= 0;
  const canJumpCheck = nextCheck >= 0;
  const rowsMoves = [];
  for (let i = 0; i < moves.length; i += 2) {
    rowsMoves.push({ no: i / 2 + 1, white: moves[i], black: moves[i + 1] || null, wi: i + 1, bi: i + 2 });
  }
  const movesHTML = `<div class="mt-head"><span>Zug</span><span>Weiß</span><span>Schwarz</span></div>` + rowsMoves.map(r => {
    const btn = (m, idx, side) => {
      if (!m) return `<span class="mv-btn empty">—</span>`;
      const active = idx === ply;
      return `<button type="button" class="mv-btn ${active ? 'active' : ''}" data-action="pb-move" data-ply="${idx}" aria-label="Zug ${idx}: ${esc(m.notation)}" aria-pressed="${active}">${esc(m.notation)}</button>`;
    };
    return `<div class="mt-row"><span class="mt-no">${r.no}.</span>${btn(r.white, r.wi)}${btn(r.black, r.bi)}</div>`;
  }).join('');

  const bd = g.reward_breakdown || {};
  let partsHTML = '';
  if (bd.net) {
    const netKeys = REWARD_ORDER.concat(Object.keys(bd.net).filter(k => !REWARD_ORDER.includes(k)));
    const parts = netKeys.filter(k => k !== 'outcome' && Math.abs(bd.net[k] || 0) >= 0.005).map(k =>
      `<span title="${esc(REWARD_LABELS[k] || k)}">${esc(REWARD_SHORT[k] || k)} <strong class="${Number(bd.net[k]) < 0 ? 'neg' : ''} num">${fmtSigned(bd.net[k], 2)}</strong></span>`
    );
    if (parts.length) partsHTML = `<div class="reward-parts">${parts.join('')}</div>`;
  }
  const kiColor = g.white_kind === 'learner' ? 'Weiß' : g.black_kind === 'learner' ? 'Schwarz' : '—';
  const kiPart = kiColor !== '—' ? ` · KI spielte als ${kiColor}` : '';
  const resultTone = g.result === '1/2-1/2' ? 'remis' : '';
  const alpha = bd.alpha != null ? `<div class="reward-alpha">Bonus-Faktor α in dieser Partie: ${fmtNum(bd.alpha, 2)} · 1 = Boni zählen voll, 0 = nur das Ergebnis zählt.</div>` : '';

  return `<div class="playback-head">
      <h2>Ausgewählte Partie</h2>
      <span class="sub muted small">Runde ${g.iteration} · ${g.plies} Züge · ID ${g.id}</span>
    </div>
    <div class="playback-layout">
      <div class="playback-main">
        <div class="board-wrap" id="playback-board-wrap">${board}</div>
        <div class="playback-controls" role="group" aria-label="Playback-Steuerung">
          <button type="button" class="btn icon" data-action="pb-first" aria-label="Zum Anfang" ${ply === 0 ? 'disabled' : ''}>${icon('first')}</button>
          <button type="button" class="btn icon" data-action="pb-prev" aria-label="Ein Zug zurück" ${ply === 0 ? 'disabled' : ''}>${icon('prev')}</button>
          <button type="button" class="btn icon primary" data-action="pb-play" aria-label="${gs.playing ? 'Pause' : 'Abspielen'}">${icon(gs.playing ? 'pause' : 'play')}</button>
          <button type="button" class="btn icon" data-action="pb-next" aria-label="Ein Zug vor" ${ply >= maxPly ? 'disabled' : ''}>${icon('next')}</button>
          <button type="button" class="btn icon" data-action="pb-last" aria-label="Zum Ende" ${ply >= maxPly ? 'disabled' : ''}>${icon('last')}</button>
        </div>
        <div class="playback-jumps" role="group" aria-label="Zu Ereignissen springen">
          <button type="button" class="btn small" data-action="pb-jump" data-jump="capture" ${canJumpCapture ? '' : 'disabled'}>Nächster Schlag</button>
          <button type="button" class="btn small" data-action="pb-jump" data-jump="check" ${canJumpCheck ? '' : 'disabled'}>Nächstes Schach</button>
          <button type="button" class="btn small" data-action="pb-jump" data-jump="mate" ${isMate && ply < maxPly ? '' : 'disabled'}>Matt</button>
        </div>
        <div class="playback-tempo"><span class="flabel">Tempo</span>
          <div class="seg" role="group" aria-label="Abspieltempo">
            ${[[1400, 'Langsam'], [700, 'Normal'], [350, 'Schnell']].map(([ms, label]) => `<button type="button" data-action="pb-speed" data-speed="${ms}" class="${gs.speed === ms ? 'active' : ''}" aria-pressed="${gs.speed === ms}">${label}</button>`).join('')}
          </div>
        </div>
        <div class="move-current" id="pb-current">${lm ? `Zug <strong>${ply}</strong> von ${maxPly} · <strong>${esc(lm.notation)}</strong>` : `Startstellung · ${maxPly} Züge`}</div>
      </div>
      <div class="playback-info">
        <div class="result-banner ${resultTone}">
          <div class="rb-result">${esc(resultLabel(g.result))}</div>
          <div class="rb-sub">${esc(termSentence(g.termination))}</div>
          <div class="rb-meta">${g.plies} Züge · Runde ${g.iteration}${kiPart}</div>
        </div>
        <div class="playback-meta">
          <span>Weiß: <strong>${esc(agentName(g.white_agent))}</strong></span>
          <span>Schwarz: <strong>${esc(agentName(g.black_agent))}</strong></span>
        </div>
        <div class="reward-box">
          <div class="rw-title">Belohnung (Reward) ${info(INFO.reward_game)}</div>
          <div class="rw-values"><span>Weiß <strong class="num">${fmtSigned(g.reward_white, 2)}</strong></span><span>Schwarz <strong class="num">${fmtSigned(g.reward_black, 2)}</strong></span></div>
          ${partsHTML}
          ${alpha}
        </div>
        <div class="moves-box" id="moves-box" aria-label="Zugliste">${movesHTML || '<div class="cp-empty" style="padding:16px">Keine Züge gespeichert.</div>'}</div>
      </div>
    </div>`;
}

function afterPlaybackRender() {
  const active = document.querySelector('#moves-box .mv-btn.active');
  if (active) { try { active.scrollIntoView({ block: 'nearest', inline: 'nearest' }); } catch (e) { /* ignore */ } }
}

function updatePlaybackPanelOnly(opts) {
  if (state.tab !== 'games') return;
  const panel = document.getElementById('playback-panel');
  if (!panel) return;
  const keepScroll = (opts && opts.keepScroll) ? (document.getElementById('moves-box') || {}).scrollTop : null;
  panel.innerHTML = playbackHTML();
  const box = document.getElementById('moves-box');
  if (box && keepScroll != null) box.scrollTop = keepScroll;
  if (!(opts && opts.noScroll)) afterPlaybackRender();
}

function updatePlaybackControlsOnly() {
  // Light-weight tick update: rebuild playback panel while keeping the move list scroll position.
  updatePlaybackPanelOnly({ keepScroll: true, noScroll: true });
}

async function loadGames(reset) {
  const gs = state.games;
  const runId = state.data && state.data.run ? state.data.run.id : null;
  if (!runId) return;
  if (gs.loadingList && !reset) return;
  if (reset) {
    gs.offset = 0; gs.list = []; gs.detail = null; gs.selectedId = null; gs.playing = false; gs.ply = 0; gs.error = null; gs.loadingDetail = false;
  }
  const f = gs.filters;
  const params = new URLSearchParams();
  params.set('limit', '40'); params.set('offset', String(gs.offset || 0));
  if (f.result) params.set('result', f.result);
  if (f.color) params.set('color', f.color);
  if (f.kind) params.set('kind', f.kind);
  if (f.checkpoint) params.set('checkpoint_id', f.checkpoint);
  gs.loadingList = true;
  if (state.tab === 'games') {
    if (reset) renderGames(); else updateGamesListDom();
  }
  try {
    const resp = await api(`/api/runs/${encodeURIComponent(runId)}/games?${params.toString()}`);
    if (!state.data || !state.data.run || state.data.run.id !== runId) return;
    gs.loadedRun = runId;
    gs.list = reset ? resp.games : gs.list.concat(resp.games);
    gs.total = resp.total;
    gs.offset = gs.list.length;
    gs.loadingList = false;
    if (!reset) {
      if (state.tab === 'games') updateGamesListDom();
      return;
    }
    const pending = gs.pendingSelectId;
    gs.pendingSelectId = null;
    if (state.tab !== 'games') return;
    if (pending) {
      selectGameById(pending, false, false);
    } else if (gs.list.length) {
      const first = gs.list.find(x => x.result !== '1/2-1/2') || gs.list[0];
      selectGameById(first.id, false, true);
    } else {
      updateGamesListDom();
      updatePlaybackPanelOnly({ noScroll: true });
    }
  } catch (err) {
    gs.loadingList = false;
    gs.error = err.message;
    if (state.tab === 'games') renderGames();
  }
}

function setGameFilter(group, value) {
  state.games.filters[group] = value;
  loadGames(true);
}

function scrollToPlayback() {
  const el = document.getElementById('playback-panel');
  if (!el) return;
  const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const top = el.getBoundingClientRect().top + window.scrollY - 72;
  window.scrollTo({ top: Math.max(0, top), behavior: reduce ? 'auto' : 'smooth' });
}

async function selectGameById(id, scroll, silent) {
  const gs = state.games;
  id = Number(id);
  gs.selectedId = id;
  gs.detail = null; gs.error = null; gs.ply = 0; gs.playing = false;
  gs.loadingDetail = true;
  gs.detailToken++;
  const token = gs.detailToken;
  if (state.tab === 'games') {
    updateGamesListDom();
    updatePlaybackPanelOnly({ noScroll: true });
    if (scroll) scrollToPlayback();
  }
  try {
    const detail = await api('/api/games/' + id);
    if (token !== gs.detailToken) return;
    gs.detail = detail;
    gs.loadingDetail = false;
    gs.ply = 0;
    gs.lastAdvance = performance.now();
    if (state.tab === 'games') updatePlaybackPanelOnly({ noScroll: true });
  } catch (err) {
    if (token !== gs.detailToken) return;
    gs.loadingDetail = false;
    gs.error = err.message || 'Partie konnte nicht geladen werden.';
    if (state.tab === 'games') updatePlaybackPanelOnly({ noScroll: true });
  }
}

function playbackSetPly(ply, opts) {
  const gs = state.games;
  if (!gs.detail) return;
  const maxPly = gs.detail.states.length - 1;
  gs.ply = Math.max(0, Math.min(maxPly, ply));
  if (!opts || !opts.keepPlaying) gs.playing = false;
  gs.lastAdvance = performance.now();
  updatePlaybackPanelOnly({ keepScroll: true, noScroll: true });
}

function playbackToggle() {
  const gs = state.games;
  if (!gs.detail) return;
  const maxPly = gs.detail.states.length - 1;
  if (!gs.playing && gs.ply >= maxPly) gs.ply = 0;
  gs.playing = !gs.playing;
  gs.lastAdvance = performance.now();
  updatePlaybackPanelOnly({ keepScroll: true, noScroll: true });
}

function playbackTick() {
  if (state.tab !== 'games') return;
  const gs = state.games;
  if (!gs.playing || !gs.detail) return;
  const now = performance.now();
  if (now - gs.lastAdvance < gs.speed) return;
  gs.lastAdvance = now;
  const maxPly = gs.detail.states.length - 1;
  if (gs.ply < maxPly) {
    gs.ply++;
    if (gs.ply >= maxPly) gs.playing = false;
    updatePlaybackPanelOnly({ keepScroll: true, noScroll: true });
  } else {
    gs.playing = false;
    updatePlaybackPanelOnly({ keepScroll: true, noScroll: true });
  }
}

function playbackJump(kind) {
  const gs = state.games;
  if (!gs.detail) return;
  const states = gs.detail.states || [];
  const moves = gs.detail.moves || [];
  if (kind === 'mate') {
    let idx = -1;
    for (let i = 0; i < moves.length; i++) if (states[i + 1].last_move && states[i + 1].last_move.mate) idx = i + 1;
    if (idx > 0) playbackSetPly(idx);
    return;
  }
  for (let i = gs.ply; i < moves.length; i++) {
    const lm = states[i + 1] && states[i + 1].last_move;
    if (!lm) continue;
    if (kind === 'capture' && lm.capture) { playbackSetPly(i + 1); return; }
    if (kind === 'check' && lm.check) { playbackSetPly(i + 1); return; }
  }
}

function openCheckpointGames(cpId, cp) {
  const gs = state.games;
  gs.filters = { result: '', color: '', kind: '', checkpoint: cpId };
  gs.checkpointLabel = cp ? cpFilterLabel(cp) : 'Gefilterte Version';
  gs.pendingSelectId = null;
  gs.loadedRun = null;
  closePicker();
  if (state.tab === 'games') { loadGames(true); }
  else setTab('games');
}

function openGameById(gameId) {
  const gs = state.games;
  gs.filters = { result: '', color: '', kind: '', checkpoint: '' };
  gs.checkpointLabel = 'Alle Versionen';
  gs.pendingSelectId = Number(gameId);
  gs.loadedRun = null;
  closePicker();
  if (state.tab === 'games') { loadGames(true); }
  else setTab('games');
}

/* ==========================================================================
   Compare view
   ========================================================================== */

function ensureCompareDefaults() {
  const cmp = state.compare;
  const d = state.data;
  if (!d || !d.run) return;
  const defs = d.compare_defaults || {};
  if (!cmp.a && defs.a) { cmp.a = defs.a.id; cmp.aMeta = defs.a; }
  if (!cmp.b && defs.b && defs.b.id !== cmp.a) { cmp.b = defs.b.id; cmp.bMeta = defs.b; }
  if (!cmp.b && defs.a && defs.a.id !== cmp.a) { cmp.b = defs.a.id; cmp.bMeta = defs.a; }
}

function enterCompare() {
  const cmp = state.compare;
  ensureCompareDefaults();
  if (cmp.a && cmp.b) {
    loadCompare();
  } else {
    renderCompare();
  }
}

function resetCompareResult() {
  const cmp = state.compare;
  cmp.data = null; cmp.dataKey = null; cmp.error = null; cmp.duelError = null; cmp.duelLive = null;
  stopDuelPolling();
}

async function loadCompare() {
  const cmp = state.compare;
  const d = state.data;
  if (!d || !d.run || !cmp.a || !cmp.b) return;
  const runId = d.run.id;
  const key = cmp.a + '|' + cmp.b + '|' + runId;
  cmp.loading = true; cmp.error = null;
  cmp.token++;
  const token = cmp.token;
  if (state.tab === 'compare') renderCompare();
  try {
    const params = new URLSearchParams({ run_id: runId, a: cmp.a, b: cmp.b });
    const data = await api('/api/compare?' + params.toString());
    if (token !== cmp.token) return;
    cmp.data = data;
    cmp.dataKey = key;
    cmp.loading = false;
    if (data.a && data.a.checkpoint) cmp.aMeta = data.a.checkpoint;
    if (data.b && data.b.checkpoint) cmp.bMeta = data.b.checkpoint;
    if (data.duel && (data.duel.status === 'pending' || data.duel.status === 'running')) {
      cmp.duelLive = { id: data.duel.id, status: data.duel.status, result: null };
      startDuelPolling(data.duel.id);
    } else {
      cmp.duelLive = data.duel ? { id: data.duel.id, status: data.duel.status, result: data.duel.result } : null;
      if (cmp.duelPollId && (!data.duel || data.duel.id !== cmp.duelPollId)) stopDuelPolling();
    }
    if (state.tab === 'compare') renderCompare();
  } catch (err) {
    if (token !== cmp.token) return;
    cmp.loading = false;
    cmp.error = err.message || 'Vergleich konnte nicht geladen werden.';
    if (state.tab === 'compare') renderCompare();
  }
}

function compareSelectorHTML(side) {
  const cmp = state.compare;
  const meta = side === 'a' ? cmp.aMeta : cmp.bMeta;
  const title = meta ? cpTitle(meta) : 'Version auswählen';
  const metaLine = meta ? cpMeta(meta) : 'Klicke, um eine gespeicherte Version zu wählen';
  const tag = meta && meta.is_best ? '<span class="cp-tag">Bester</span>' : '';
  return `<button type="button" class="version-card ${meta ? '' : 'empty'}" data-action="compare-pick" data-side="${side}" aria-label="Version ${side.toUpperCase()} auswählen">
    <span class="vc-kicker">Version ${side.toUpperCase()} ${tag}</span>
    <span class="vc-title">${esc(title)}</span>
    <span class="vc-meta">${esc(metaLine)}</span>
    <span class="vc-change">Ändern ${icon('chevron')}</span>
  </button>`;
}

function cmpCell(e) {
  if (!e) return '<div class="cmp-val muted">nicht geprüft</div>';
  return `<div class="cmp-val"><span class="big num">${fmtPct(e.score, 1)}</span><span class="sub">${e.wins} S · ${e.draws} R · ${e.losses} N</span></div>`;
}
function deltaCell(delta) {
  const cls = delta != null && delta > 0.0005 ? 'pos' : delta != null && delta < -0.0005 ? 'neg' : '';
  return `<div class="cmp-delta ${cls}">${delta != null ? fmtPp(delta) : '—'}</div>`;
}

function compareContentHTML(data) {
  const cmp = state.compare;
  const A = data.a, B = data.b;
  const aEvals = {}, bEvals = {};
  (A.evals || []).forEach(e => { aEvals[e.opponent] = e; });
  (B.evals || []).forEach(e => { bEvals[e.opponent] = e; });
  const aComp = (A.checkpoint && A.checkpoint.eval_composite != null) ? A.checkpoint.eval_composite : compositeFromEvals(A.evals);
  const bComp = (B.checkpoint && B.checkpoint.eval_composite != null) ? B.checkpoint.eval_composite : compositeFromEvals(B.evals);
  let rows = `<div class="cmp-table-row head"><div>Testgegner</div><div>Version A</div><div>Version B</div><div style="text-align:right">Vorsprung B</div></div>`;
  rows += `<div class="cmp-table-row">
    <div><span class="metric-name">Gesamtnote ${info(INFO.gesamtnode, { start: true })}</span></div>
    <div class="cmp-val"><span class="big num">${aComp != null ? fmtPct(aComp, 1) : '—'}</span><span class="sub">gewichteter Durchschnitt</span></div>
    <div class="cmp-val"><span class="big num">${bComp != null ? fmtPct(bComp, 1) : '—'}</span><span class="sub">gewichteter Durchschnitt</span></div>
    ${deltaCell(aComp != null && bComp != null ? bComp - aComp : null)}
  </div>`;
  for (const id of anchorOrder()) {
    const a = anchorMeta(id);
    const ea = aEvals[id], eb = bEvals[id];
    rows += `<div class="cmp-table-row">
      <div><span class="metric-name">${esc(a.label)} ${info(INFO.testgegner, { title: a.label, start: true })}</span></div>
      ${cmpCell(ea)}${cmpCell(eb)}${deltaCell(ea && eb ? eb.score - ea.score : null)}
    </div>`;
  }
  const table = `<section class="panel" aria-label="Testvergleich">
    <div class="panel-head"><h2>Testvergleich ${info(INFO.compare_table + ' ' + INFO.compare_table_help, { title: 'So liest du die Tabelle' })}</h2><span class="sub">Siegquote gegen feste Testgegner</span></div>
    <div class="cmp-table">${rows}</div>
  </section>`;

  const duel = `<section class="panel" aria-label="Duell">
    <div class="panel-head"><h2>Duell: Version A gegen Version B ${info(INFO.duel + ' ' + INFO.duel_help, { title: 'Direkter Vergleich' })}</h2><span class="sub">Direkter Vergleich</span></div>
    <div id="duel-area">${duelAreaHTML()}</div>
  </section>`;

  const progress = `<section class="panel" aria-label="Fortschritt im Training">
    <div class="panel-head"><h2>Fortschritt im Training ${info(INFO.compare_progress + ' ' + INFO.progress_help, { title: 'Trainingskurve' })}</h2><span class="sub">Gesamtnote über die Trainingszeit</span></div>
    <div class="chart-area" id="compare-chart"></div>
    <div class="chart-legend-line"><span><i></i>Gesamtnote (gewichteter Durchschnitt der Testgegner)</span></div>
  </section>`;

  const actions = `<div class="cmp-actions">
    <button type="button" class="btn" data-action="compare-open-games" data-side="a" ${cmp.aMeta ? '' : 'disabled'}>Partien von Version A ansehen</button>
    <button type="button" class="btn" data-action="compare-open-games" data-side="b" ${cmp.bMeta ? '' : 'disabled'}>Partien von Version B ansehen</button>
  </div>`;

  return table + duel + progress + actions;
}

function compositeFromEvals(evals) {
  const by = {};
  (evals || []).forEach(e => { by[e.opponent] = e.score; });
  let tw = 0, s = 0;
  for (const id of anchorOrder()) {
    const w = anchorWeight(id);
    if (by[id] != null) { s += w * by[id]; tw += w; }
  }
  return tw > 0 ? s / tw : null;
}

function renderCompare() {
  const d = state.data;
  const cmp = state.compare;
  const hasTwo = cmp.a && cmp.b;
  let content = '';
  if (!hasTwo) {
    content = `<section class="panel"><div class="empty-state"><h2>Noch keine zweite Version vorhanden</h2><p>Sobald der Trainer mindestens zwei Versionen gespeichert hat, kannst du sie hier vergleichen. Du kannst die fehlende Version auch oben selbst auswählen.</p></div></section>`;
  } else if (cmp.loading && !cmp.data) {
    content = `<div class="panel"><div class="skeleton" style="height:260px"></div></div>`;
  } else if (cmp.error && !cmp.data) {
    content = `<div class="banner error"><span>${esc(cmp.error)}</span><button class="btn small" data-action="compare-retry">Erneut laden</button></div>`;
  } else if (cmp.data) {
    content = compareContentHTML(cmp.data);
  }
  els.view.innerHTML = `<div class="view">
    <div class="page-head"><h1>Vergleich ${info(INFO.compare_page, { title: 'Versionen vergleichen' })}</h1><div class="page-context">Zwei gespeicherte Versionen gegenüberstellen</div></div>
    <section class="panel" aria-label="Versionen wählen">
      <div class="cmp-selectors">
        ${compareSelectorHTML('a')}
        <button type="button" class="btn icon cmp-swap" data-action="compare-swap" aria-label="Versionen tauschen" title="Versionen tauschen">${icon('swap')}</button>
        ${compareSelectorHTML('b')}
      </div>
    </section>
    ${content}
  </div>`;
  if (cmp.data && hasTwo) drawCompareChart();
}

function drawCompareChart() {
  const prog = (state.data && state.data.progress) || [];
  const cmp = state.compare;
  const points = prog.filter(p => p.composite != null && isFinite(p.composite)).map(p => [p.games_played, p.composite]).sort((a, b) => a[0] - b[0]);
  const markers = [];
  const aMeta = cmp.aMeta, bMeta = cmp.bMeta;
  if (aMeta && aMeta.games_played != null) markers.push({ x: aMeta.games_played, label: 'A', color: '#e2b45c' });
  if (bMeta && bMeta.games_played != null) {
    if (aMeta && aMeta.games_played === bMeta.games_played && aMeta.id !== bMeta.id) markers[0].label = 'A/B';
    else markers.push({ x: bMeta.games_played, label: 'B', color: '#c9786c' });
  }
  drawChart('compare-chart', {
    series: [{ id: 'comp', name: 'Gesamtnote', color: '#e2b45c', dash: '', marker: 'circle', points }],
    markers, yMin: 0, yMax: 1, yFmt: v => fmtPct(v, 0), xFmt: v => fmtInt(v),
    tooltipTitle: x => `${fmtInt(x)} Partien`,
    emptyText: 'Noch keine vollständigen Prüfungen für eine Fortschrittskurve.',
    ariaLabel: 'Gesamtnote über die Trainingszeit mit Markierungen A und B',
  });
}

/* ---------------- Duel ---------------- */

function currentDuelInfo() {
  const cmp = state.compare;
  const base = cmp.data && cmp.data.duel ? cmp.data.duel : null;
  if (cmp.duelLive && (!base || cmp.duelLive.id === base.id)) {
    return { id: cmp.duelLive.id, status: cmp.duelLive.status, result: cmp.duelLive.result || (base && base.id === cmp.duelLive.id ? base.result : null) };
  }
  return base;
}

function duelAreaHTML() {
  const cmp = state.compare;
  if (!cmp.data) return '';
  const same = cmp.a === cmp.b;
  const duel = currentDuelInfo();
  const running = duel && (duel.status === 'pending' || duel.status === 'running');
  const btnLabel = running ? 'Duell läuft …' : (duel && duel.status === 'done' ? 'Neues Duell starten' : 'Duell starten (100 Partien)');
  const btn = `<button type="button" class="btn primary" data-action="compare-duel" ${same || cmp.duelStarting || running ? 'disabled' : ''}>${icon('skip')} ${btnLabel}</button>`;
  const top = `<div class="duel-top"><div class="duel-title">100 Partien · je 50-mal Weiß und Schwarz</div>${btn}</div>`;
  let body = '';
  if (same) body = '<div class="duel-hint">Wähle zwei unterschiedliche Versionen, um ein Duell zu starten.</div>';
  else if (cmp.duelError) body = `<div class="duel-error">${esc(cmp.duelError)}</div>`;
  else if (duel && duel.status === 'done' && duel.result) {
    const r = duel.result;
    const g = Math.max(1, r.games);
    const w = r.wins / g * 100, d = r.draws / g * 100, l = r.losses / g * 100;
    const bc = r.by_color || {};
    const bw = bc.white || { wins: 0, draws: 0, losses: 0 };
    const bb = bc.black || { wins: 0, draws: 0, losses: 0 };
    const verdict = r.wins > r.losses ? `Version A ist stärker: ${r.wins} zu ${r.losses} Siege.` : r.losses > r.wins ? `Version B ist stärker: ${r.losses} zu ${r.wins} Siege.` : `Ausgeglichen: ${r.wins} zu ${r.losses} Siege.`;
    body = `<div class="duel-verdict ${r.wins === r.losses ? 'remis' : ''}">${esc(verdict)}</div>
      <div class="duel-result">
        <div><div class="label">Siege Version A</div><div class="value num" style="color:var(--accent)">${r.wins}</div></div>
        <div><div class="label">Remis</div><div class="value num">${r.draws}</div></div>
        <div><div class="label">Siege Version B</div><div class="value num" style="color:var(--negative)">${r.losses}</div></div>
      </div>
      <div class="duel-scorebar" role="img" aria-label="Duell: Version A ${r.wins} Siege, ${r.draws} Remis, Version B ${r.losses} Siege"><span class="a" style="width:${w.toFixed(2)}%"></span><span class="d" style="width:${d.toFixed(2)}%"></span><span class="b" style="width:${l.toFixed(2)}%"></span></div>
      <div class="duel-hint">Sicht von Version A · Gesamtpunktzahl A: ${fmtPct(r.score, 1)} · relatives Elo ${fmtSigned(r.elo, 0)} · Ø ${fmtNum(r.avg_plies, 1)} Züge.<br>A als Weiß: ${bw.wins} Siege, ${bw.draws} Remis, ${bw.losses} Niederlagen · A als Schwarz: ${bb.wins} Siege, ${bb.draws} Remis, ${bb.losses} Niederlagen.</div>`;
  } else if (running) {
    body = `<div class="duel-hint">${duel.status === 'pending' ? 'Das Duell ist vorgemerkt und startet zwischen zwei Trainingsrunden.' : 'Das Duell läuft gerade …'} Das Ergebnis erscheint automatisch.</div>`;
  } else {
    body = '<div class="duel-hint">Das Duell wird vom Trainer zwischen zwei Trainingsrunden gespielt. Läuft gerade eine Prüfung oder ist das Training pausiert, dauert es etwas.</div>';
  }
  return top + body;
}

function renderDuelArea() {
  const area = document.getElementById('duel-area');
  if (area) area.innerHTML = duelAreaHTML();
}

function startDuelPolling(id) {
  const cmp = state.compare;
  if (cmp.duelTimer && cmp.duelPollId === id) return;
  stopDuelPolling();
  cmp.duelPollId = id;
  cmp.duelTimer = setInterval(async () => {
    try {
      const d = await api('/api/compare/duel/' + id);
      if (cmp.duelPollId !== id) return;
      cmp.duelLive = { id: d.id, status: d.status, result: d.result || null };
      renderDuelArea();
      if (d.status === 'done' || d.status === 'error') {
        stopDuelPolling();
        if (d.status === 'error') { cmp.duelError = (d.result && d.result.error) || 'Das Duell ist fehlgeschlagen.'; renderDuelArea(); }
        else { cmp.duelError = null; cmp.duelStarting = false; showToast('Duell abgeschlossen.'); loadCompare(); }
      }
    } catch (err) { /* transient network error, keep polling */ }
  }, 1000);
}

function stopDuelPolling() {
  const cmp = state.compare;
  if (cmp.duelTimer) { clearInterval(cmp.duelTimer); cmp.duelTimer = null; }
  cmp.duelPollId = null;
}

async function startDuel() {
  const cmp = state.compare;
  const d = state.data;
  if (!d || !d.run || !cmp.a || !cmp.b || cmp.a === cmp.b) return;
  cmp.duelStarting = true; cmp.duelError = null;
  renderDuelArea();
  try {
    const resp = await api('/api/compare/duel', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_id: d.run.id, checkpoint_a: cmp.a, checkpoint_b: cmp.b, games: 100 }),
    });
    cmp.duelLive = { id: resp.duel_id, status: 'pending', result: null };
    cmp.duelStarting = false;
    renderDuelArea();
    startDuelPolling(resp.duel_id);
    showToast('Duell vorgemerkt.');
  } catch (err) {
    cmp.duelStarting = false;
    cmp.duelError = err.message || 'Duell konnte nicht gestartet werden.';
    renderDuelArea();
  }
}

/* ==========================================================================
   Models & training modal
   ========================================================================== */

function modelStatusLabel(status) {
  const map = {
    running: 'Läuft', paused: 'Pausiert', eval: 'Prüfung läuft', duel: 'Duell läuft',
    stopped: 'Gestoppt', offline: 'Offline', starting: 'Startet', none: 'Kein Lauf',
  };
  return map[status] || status || 'Unbekannt';
}

function renderModelsModal() {
  const mm = state.modelsModal;
  if (!mm.open) return;
  const models = mm.data && mm.data.models ? mm.data.models : [];
  const groups = [
    { type: 'chess', title: 'Schach 8x8', note: 'Standard-Schach · ein aktives Modell' },
    { type: 'tiny', title: 'Tiny Chess 4x4', note: 'Vier 4x4-Profile' },
  ];
  const rowHTML = m => {
    const busy = mm.busy === m.id;
    const current = state.data && state.data.run && state.data.run.id === m.id;
    const stopped = m.status === 'stopped' || m.status === 'none';
    const paused = !!m.paused || m.status === 'paused';
    const statusCls = m.status || 'none';
    const label = m.game_type === 'chess' ? 'Schach 8x8 · Aggressiv & Sieg' : 'Tiny 4x4 · ' + (m.reward_label || m.reward_profile);
    const detail = `${modelStatusLabel(m.status)} · ${fmtInt(m.games_played)} Partien · Runde ${fmtInt(m.iteration)}`;
    let actions = '';
    if (stopped) {
      actions += `<button type="button" class="btn primary small" data-action="model-action" data-run="${esc(m.id)}" data-op="start" ${busy ? 'disabled' : ''}>${icon('play', 15)} Starten</button>`;
    } else {
      actions += `<button type="button" class="btn small ${paused ? 'primary' : ''}" data-action="model-action" data-run="${esc(m.id)}" data-op="${paused ? 'resume' : 'pause'}" ${busy ? 'disabled' : ''}>${icon(paused ? 'play' : 'pause', 15)} ${paused ? 'Fortsetzen' : 'Pausieren'}</button>`;
      actions += `<button type="button" class="btn small" data-action="model-action" data-run="${esc(m.id)}" data-op="stop" ${busy ? 'disabled' : ''}>Stoppen</button>`;
    }
    actions += `<button type="button" class="btn small ghost" data-action="model-open" data-run="${esc(m.id)}" ${current ? 'disabled' : ''}>${current ? 'Angezeigt' : 'Ansehen'}</button>`;
    return `<div class="model-row ${current ? 'current' : ''}">
      <div class="model-main">
        <div class="model-title"><i class="status-dot ${esc(statusCls)}"></i>${esc(label)}${current ? '<span class="cp-tag">Angezeigt</span>' : ''}</div>
        <div class="model-meta">${esc(detail)}</div>
      </div>
      <div class="model-actions">${actions}</div>
    </div>`;
  };
  let body = '';
  if (mm.loading && !models.length) body = '<div class="models-empty">Lade Modelle …</div>';
  else if (mm.error && !models.length) body = `<div class="banner error"><span>${esc(mm.error)}</span></div>`;
  else {
    for (const g of groups) {
      const rows = models.filter(m => m.game_type === g.type);
      body += `<section class="models-group" aria-label="${esc(g.title)}">
        <div class="models-group-head"><h3>${esc(g.title)}</h3><p>${esc(g.note)}</p></div>
        <div class="models-group-body">${rows.length ? rows.map(rowHTML).join('') : '<div class="models-empty">Noch kein Modell vorhanden.</div>'}</div>
      </section>`;
    }
  }
  els.modal.innerHTML = `<div class="modal-backdrop" data-models-backdrop>
    <div class="modal models-modal" role="dialog" aria-modal="true" aria-labelledby="models-title">
      <div class="modal-head"><h2 id="models-title">Modelle &amp; Training ${info(INFO.models_modal, { title: 'Modelle steuern' })}</h2></div>
      <div class="models-list">${body}</div>
      <div class="modal-foot">
        <span class="mf-info">Ein 8x8-Lauf gleichzeitig · 4x4 nur auf Start</span>
        <div class="mf-actions"><button type="button" class="btn" data-action="models-close">Schließen</button></div>
      </div>
    </div>
  </div>`;
}

async function loadModels(silent) {
  const mm = state.modelsModal;
  if (mm.fetching) return;
  mm.fetching = true;
  if (!silent) { mm.loading = true; mm.error = null; if (mm.open) renderModelsModal(); }
  try {
    const data = await api('/api/models');
    mm.data = data;
    mm.loading = false;
    mm.error = null;
    if (mm.open) renderModelsModal();
  } catch (err) {
    mm.loading = false;
    mm.error = err.message || 'Modelle konnten nicht geladen werden.';
    if (mm.open) renderModelsModal();
  } finally {
    mm.fetching = false;
  }
}

function openModelsModal() {
  const mm = state.modelsModal;
  if (state.picker.open) closePicker();
  closeDropdowns();
  mm.open = true;
  mm.error = null;
  document.body.classList.add('modal-open');
  renderModelsModal();
  loadModels(false);
}

function closeModelsModal() {
  const mm = state.modelsModal;
  if (!mm.open) return;
  mm.open = false; mm.busy = null;
  document.body.classList.remove('modal-open');
  if (els.modal) els.modal.innerHTML = '';
}

async function runModelAction(runId, op) {
  const mm = state.modelsModal;
  if (mm.busy) return;
  mm.busy = runId;
  if (mm.open) renderModelsModal();
  try {
    await api(`/api/runs/${encodeURIComponent(runId)}/${op}`, { method: 'POST' });
    const labels = { start: 'Training gestartet.', stop: 'Training gestoppt.', pause: 'Training pausiert.', resume: 'Training fortgesetzt.' };
    showToast(labels[op] || 'Erledigt.');
    if (state.data && state.data.run && state.data.run.id === runId) {
      await fetchLive();
    }
  } catch (err) {
    showToast('Aktion fehlgeschlagen: ' + err.message);
  } finally {
    mm.busy = null;
    if (mm.open) await loadModels(true);
  }
}

/* ==========================================================================
   Checkpoint picker modal
   ========================================================================== */

function pickerSubtitle() {
  const p = state.picker;
  if (p.target === 'compare') return `Version ${String(p.side || 'A').toUpperCase()} wählen · neueste zuerst`;
  if (p.target === 'play') return 'Gegner-Version wählen · neueste zuerst';
  return 'Partien nach Version filtern';
}

function openPicker(target, side) {
  if (!state.data || !state.data.run) return;
  if (state.modelsModal.open) closeModelsModal();
  const p = state.picker;
  p.open = true; p.target = target; p.side = side || null; p.query = ''; p.items = []; p.total = 0; p.offset = 0;
  p.latestId = target === 'play' && state.data && state.data.latest_checkpoint ? state.data.latest_checkpoint.id : null;
  p.loading = true; p.error = null; p.token++;
  p.selectedId = target === 'compare' ? (side === 'a' ? state.compare.a : state.compare.b) : target === 'play' ? state.play.checkpointId : state.games.filters.checkpoint;
  document.body.classList.add('modal-open');
  renderPicker();
  loadPicker(true);
  setTimeout(() => { const inp = document.getElementById('picker-search'); if (inp) inp.focus(); }, 40);
}

function closePicker() {
  const p = state.picker;
  if (!p.open) return;
  p.open = false; p.target = null; p.side = null; p.query = ''; p.items = []; p.total = 0; p.loading = false; p.error = null; p.latestId = null;
  document.body.classList.remove('modal-open');
  if (els.modal) els.modal.innerHTML = '';
}

function renderPicker() {
  const p = state.picker;
  if (!p.open) { els.modal.innerHTML = ''; return; }
  els.modal.innerHTML = `<div class="modal-backdrop" data-picker-backdrop>
    <div class="modal" role="dialog" aria-modal="true" aria-labelledby="picker-title">
      <div class="modal-head"><h2 id="picker-title">Version auswählen ${info(INFO.picker, { title: 'Versionen finden' })}</h2><p class="picker-sub">${esc(pickerSubtitle())}</p></div>
      <div class="picker-search">
        <input id="picker-search" type="search" placeholder="Suchen: z. B. 50000, Meilenstein, Bester, Runde 648" value="${esc(p.query)}" autocomplete="off" aria-label="Version suchen">
        <div class="picker-hints">
          ${p.target === 'play'
            ? `<button type="button" data-action="picker-quick" data-q="">Neueste</button>
               <button type="button" data-action="picker-quick" data-q="bester">Bester</button>
               <button type="button" data-action="picker-quick" data-q="meilenstein">Meilensteine</button>
               <button type="button" data-action="picker-quick" data-q="start">Startversion</button>`
            : `<button type="button" data-action="picker-quick" data-q="bester">Bester</button>
               <button type="button" data-action="picker-quick" data-q="meilenstein">Meilensteine</button>
               <button type="button" data-action="picker-quick" data-q="start">Startversion</button>
               <button type="button" data-action="picker-quick" data-q="">Alle anzeigen</button>`}
        </div>
      </div>
      <div class="picker-list" id="picker-list"></div>
      <div class="modal-foot">
        <span class="mf-info" id="picker-count"></span>
        <div class="mf-actions">
          <button type="button" class="btn" data-action="picker-load-more" id="picker-more" disabled>Mehr anzeigen</button>
          <button type="button" class="btn primary" data-action="picker-close">Schließen</button>
        </div>
      </div>
    </div>
  </div>`;
  renderPickerList();
}

function pickerItemHTML(cp) {
  const p = state.picker;
  const sel = cp.id === p.selectedId;
  const score = cp.eval_composite != null ? fmtPct(cp.eval_composite, 0) : (cp.eval_summary && cp.eval_summary.length ? '' : '');
  const isLatest = p.target === 'play' && p.latestId === cp.id;
  const tags = `${cp.is_best ? '<span class="cp-tag">Bester</span>' : ''}${isLatest ? '<span class="cp-tag">Neueste</span>' : ''}`;
  return `<button type="button" class="picker-item ${sel ? 'selected' : ''}" data-action="picker-select" data-id="${esc(cp.id)}">
    <span class="pi-main">
      <span class="pi-title">${esc(cpTitle(cp))}${tags}</span>
      <span class="pi-meta">${esc(cpMeta(cp))}</span>
    </span>
    <span class="pi-score num">${esc(score)}</span>
  </button>`;
}

function renderPickerList() {
  const p = state.picker;
  if (!p.open) return;
  const list = document.getElementById('picker-list');
  const count = document.getElementById('picker-count');
  const more = document.getElementById('picker-more');
  if (list) {
    if (p.loading && !p.items.length) list.innerHTML = '<div class="picker-empty">Lade Versionen …</div>';
    else if (p.error) list.innerHTML = `<div class="picker-empty">${esc(p.error)}</div>`;
    else if (!p.items.length) list.innerHTML = '<div class="picker-empty">Keine passende Version gefunden.</div>';
    else list.innerHTML = p.items.map(pickerItemHTML).join('');
  }
  if (count) count.textContent = p.loading && !p.items.length ? '' : `${fmtInt(p.items.length)} von ${fmtInt(p.total)} passenden Versionen`;
  if (more) {
    more.disabled = p.loading || p.loadingMore || p.items.length >= p.total;
    more.textContent = p.loading ? 'Lade …' : (p.items.length >= p.total ? 'Alle geladen' : `Mehr anzeigen (${fmtInt(Math.max(0, p.total - p.items.length))})`);
  }
}

async function loadPicker(reset) {
  const p = state.picker;
  const d = state.data;
  if (!p.open || !d || !d.run) return;
  if (reset) {
    p.loading = true; p.error = null; p.token++;
    p.items = []; p.total = 0; p.offset = 0;
    renderPickerList();
  } else {
    if (p.loading || p.loadingMore || p.items.length >= p.total) return;
    p.loadingMore = true;
    renderPickerList();
  }
  const token = p.token;
  const offset = reset ? 0 : p.items.length;
  try {
    const q = encodeURIComponent(p.query || '');
    const scope = p.target === 'play' ? 'latest' : 'picker';
    const resp = await api(`/api/runs/${encodeURIComponent(d.run.id)}/checkpoints?scope=${scope}&limit=${p.limit}&offset=${offset}&q=${q}`);
    if (token !== p.token) return;
    p.items = reset ? resp.checkpoints : p.items.concat(resp.checkpoints);
    p.total = resp.total;
    p.offset = p.items.length;
    p.loading = false; p.loadingMore = false;
    if (reset && p.target === 'play' && !(p.query || '').trim() && p.items.length) p.latestId = p.items[0].id;
    renderPickerList();
  } catch (err) {
    if (token !== p.token) return;
    p.loading = false; p.loadingMore = false;
    p.error = err.message || 'Versionen konnten nicht geladen werden.';
    renderPickerList();
  }
}

function selectPickerItem(id) {
  const p = state.picker;
  const item = p.items.find(c => c.id === id);
  if (!item) return;
  if (p.target === 'games') {
    state.games.filters.checkpoint = item.id;
    state.games.checkpointLabel = cpFilterLabel(item);
    closePicker();
    loadGames(true);
  } else if (p.target === 'compare') {
    const cmp = state.compare;
    const side = p.side === 'a' ? 'a' : 'b';
    cmp[side] = item.id;
    cmp[side + 'Meta'] = item;
    resetCompareResult();
    closePicker();
    if (cmp.a && cmp.b) loadCompare(); else renderCompare();
  } else if (p.target === 'play') {
    const pl = state.play;
    pl.checkpointId = item.id;
    pl.checkpointMeta = item;
    const latestNow = state.data && state.data.latest_checkpoint;
    const isLatest = (p.latestId && p.latestId === item.id) || !!(latestNow && latestNow.id === item.id);
    pl.checkpointLabel = isLatest ? `Neueste Version (${fmtInt(item.games_played)} Partien)` : cpPlayLabel(item);
    pl.autoLatest = !!isLatest;
    pl.session = null;
    pl.error = null; pl.selectedSq = null; pl.pendingPromo = null;
    closePicker();
    renderPlay();
  }
}

/* ==========================================================================
   Play mode: human vs a saved checkpoint
   ========================================================================== */

function playStorageKey(runId) { return 'tc.playSession.' + runId; }

function defaultPlayCheckpoint() {
  const d = state.data;
  if (!d) return null;
  return d.latest_checkpoint || d.best_checkpoint || (d.compare_defaults && (d.compare_defaults.b || d.compare_defaults.a)) || null;
}

function enterPlay() {
  const d = state.data;
  if (!d || !d.run) return;
  const runId = d.run.id;
  const p = state.play;
  if (!p.initialized || p.runId !== runId) {
    const prevColor = p.initialized ? p.humanColor : 0;
    const prevStyle = p.initialized ? p.style : 'best';
    const fresh = {
      runId, initialized: true, autoLatest: true, checkpointId: null, checkpointLabel: 'Version auswählen', checkpointMeta: null,
      humanColor: prevColor, style: prevStyle, session: null, busy: false, loading: false, error: null,
      selectedSq: null, pendingPromo: null,
    };
    const cp = defaultPlayCheckpoint();
    if (cp) { fresh.checkpointId = cp.id; fresh.checkpointMeta = cp; fresh.checkpointLabel = cpPlayLabel(cp); }
    state.play = fresh;
    renderPlay();
    return;
  }
  if (!p.session && p.autoLatest) {
    const cp = defaultPlayCheckpoint();
    if (cp) {
      if (p.checkpointId !== cp.id) { p.selectedSq = null; p.pendingPromo = null; }
      p.checkpointId = cp.id;
      p.checkpointMeta = cp;
      p.checkpointLabel = cpPlayLabel(cp);
    }
  }
  renderPlay();
}

async function resumePlaySession(id) {
  const d = state.data;
  const p = state.play;
  if (!d || !d.run) return;
  const runId = d.run.id;
  p.loading = true; p.error = null;
  renderPlay();
  try {
    const s = await api('/api/play/' + encodeURIComponent(id));
    if (!state.data || !state.data.run || state.data.run.id !== runId) return;
    if (s.run_id !== runId) {
      localStorage.removeItem(playStorageKey(runId));
      p.loading = false; renderPlay(); return;
    }
    p.session = s;
    p.checkpointId = s.checkpoint_id;
    p.checkpointMeta = s.checkpoint;
    p.checkpointLabel = cpPlayLabel(s.checkpoint);
    const latestNow = state.data && state.data.latest_checkpoint;
    p.autoLatest = !!(latestNow && latestNow.id === s.checkpoint_id);
    p.humanColor = s.human_color;
    p.style = s.style;
    p.loading = false; p.selectedSq = null; p.pendingPromo = null; p.error = null;
    renderPlay();
  } catch (err) {
    if (!state.data || !state.data.run || state.data.run.id !== runId) return;
    localStorage.removeItem(playStorageKey(runId));
    p.loading = false; p.error = null;
    renderPlay();
  }
}

function playSetupHTML() {
  const p = state.play;
  const metaLine = p.checkpointMeta ? cpMeta(p.checkpointMeta) : 'Noch keine Version gewählt.';
  return `<section class="panel" aria-label="Neue Partie">
    <div class="panel-head"><h2>Neue Partie ${info(INFO.play_setup, { title: 'Neue Partie' })}</h2><span class="sub">Version · Farbe · Spielweise</span></div>
    <div class="play-setup-grid">
      <div class="setup-block">
        <span class="flabel">Gegner-Version</span>
        <button type="button" class="filter-picker-btn play-cp-btn" data-action="open-cp-picker" data-target="play" aria-label="Gegner-Version wählen"><span>${esc(p.checkpointLabel)}</span>${icon('chevron')}</button>
        <span class="setup-hint">${esc(metaLine)}</span>
      </div>
      <div class="setup-block">
        <span class="flabel">Deine Farbe ${info(INFO.play_color, { title: 'Deine Farbe' })}</span>
        <div class="seg" role="group" aria-label="Deine Farbe">
          <button type="button" data-action="play-color" data-color="0" class="${p.humanColor === 0 ? 'active' : ''}" aria-pressed="${p.humanColor === 0}">Weiß</button>
          <button type="button" data-action="play-color" data-color="1" class="${p.humanColor === 1 ? 'active' : ''}" aria-pressed="${p.humanColor === 1}">Schwarz</button>
        </div>
      </div>
      <div class="setup-block">
        <span class="flabel">Spielweise der KI ${info(INFO.play_style, { title: 'Spielweise' })}</span>
        <div class="seg" role="group" aria-label="Spielweise der KI">
          <button type="button" data-action="play-style" data-style="best" class="${p.style === 'best' ? 'active' : ''}" aria-pressed="${p.style === 'best'}">Stark</button>
          <button type="button" data-action="play-style" data-style="varied" class="${p.style === 'varied' ? 'active' : ''}" aria-pressed="${p.style === 'varied'}">Variabler</button>
        </div>
      </div>
    </div>
    ${p.error ? `<div class="banner error" style="margin-top:16px"><span>${esc(p.error)}</span></div>` : ''}
    <div class="play-start-row">
      ${localStorage.getItem(playStorageKey(p.runId)) ? `<button type="button" class="btn" data-action="play-resume">Letzte Partie fortsetzen</button>` : ''}
      <button type="button" class="btn primary" data-action="play-new" ${!p.checkpointId || p.busy ? 'disabled' : ''}>${p.busy ? 'Startet …' : 'Partie starten'}</button>
    </div>
  </section>`;
}

function playMoveRowsHTML(moves) {
  const rows = [];
  for (let i = 0; i < moves.length; i += 2) rows.push({ no: i / 2 + 1, white: moves[i], black: moves[i + 1] || null });
  return rows.map(r => {
    const cell = m => m ? `<span class="pm ${m.by}"><span class="pm-notation">${esc(m.notation)}</span><em>${m.by === 'human' ? 'Du' : 'KI'}</em></span>` : '';
    return `<div class="mt-row"><span class="mt-no">${r.no}.</span><span class="mv-cell">${cell(r.white)}</span><span class="mv-cell">${cell(r.black)}</span></div>`;
  }).join('');
}

function playActiveHTML() {
  const p = state.play;
  const s = p.session;
  const meta = p.checkpointMeta || s.checkpoint;
  const human = p.humanColor;
  const legal = s.legal_moves || [];
  const targets = new Set();
  if (p.selectedSq != null && s.status === 'your_turn' && !p.busy) {
    legal.filter(m => m.from === p.selectedSq).forEach(m => targets.add(m.to));
  }
  const board = boardHTML(s.board, s.last_move, {
    interactive: true,
    selectedSq: targets.size ? p.selectedSq : null,
    targets, check: s.check, turn: s.turn, flip: human === 1,
    label: 'Deine Partie: klicke auf eine Figur und dann auf ein Zielfeld',
  });
  let title = '', sub = '';
  if (s.status === 'your_turn') {
    title = p.busy ? 'Zug wird gesendet …' : 'Du bist am Zug';
    sub = p.busy ? 'Einen Moment.' : 'Figur wählen, dann Zielfeld.';
  } else if (s.status === 'ai_turn') {
    title = 'Die KI ist am Zug …'; sub = 'Einen Moment.';
  } else if (s.status === 'win') {
    title = 'Du gewinnst!'; sub = termSentence(s.termination);
  } else if (s.status === 'loss') {
    title = 'Die KI gewinnt.'; sub = termSentence(s.termination);
  } else {
    title = 'Remis.'; sub = termSentence(s.termination);
  }
  const finished = ['win', 'loss', 'draw'].includes(s.status);
  let feedbackHTML = '';
  if (finished && (s.human_game || s.human_game_id)) {
    const hg = s.human_game || {};
    const upd = hg.training && hg.training.update ? hg.training.update : null;
    let txt = 'Partie gespeichert · Analyse und begrenztes Feedback folgen nach der nächsten Trainingsrunde.';
    if (hg.status === 'stored') txt = 'Partie gespeichert (4x4, kein aktives Feedback-Training).';
    else if (hg.status === 'analyzed' || hg.status === 'done' || hg.status === 'trained') {
      txt = upd
        ? `Partie gespeichert & analysiert · Update #${fmtInt(upd.update_id)}: Trainingsfehler ${fmtNum(upd.loss_before, 2)} → ${fmtNum(upd.loss_after, 2)} · Holdout ${fmtNum(upd.holdout_loss_before, 2)} → ${fmtNum(upd.holdout_loss_after, 2)}`
        : 'Partie gespeichert & mit Stockfish analysiert.';
    } else if (hg.status === 'error') txt = 'Partie gespeichert; Analyse fehlgeschlagen, wird erneut versucht.';
    feedbackHTML = `<div class="hf-line">${esc(txt)} ${info(INFO.human_play, { title: 'Menschliches Feedback' })}</div>`;
  }
  let promoHTML = '';
  if (p.pendingPromo) {
    const promoLabels = { 4: 'Dame', 3: 'Turm', 2: 'Springer', 6: 'Läufer', q: 'Dame', r: 'Turm', n: 'Springer', b: 'Läufer' };
    promoHTML = `<div class="promo-box"><span>Beförderung wählen:</span>${p.pendingPromo.moves.map(m => `<button type="button" class="btn small" data-action="play-promote" data-uci="${esc(m.uci)}">${promoLabels[m.promo] || 'Figur'}</button>`).join('')}<button type="button" class="btn small" data-action="play-promo-cancel">Abbrechen</button></div>`;
  }
  const moveRows = playMoveRowsHTML(s.moves || []);
  return `<section class="panel" aria-label="Partie gegen die KI">
    <div class="play-layout">
      <div class="play-board-col">
        <div class="board-wrap play-board">${board}</div>
        ${promoHTML}
        <div class="play-controls">
          <button type="button" class="btn small" data-action="play-undo" ${!s.can_undo || p.busy ? 'disabled' : ''}>${icon('undo', 16)} Zug zurück</button>
          <button type="button" class="btn small" data-action="play-new-same" ${p.busy ? 'disabled' : ''}>${finished ? 'Nochmal' : 'Neue Partie'}</button>
          <button type="button" class="btn small" data-action="play-setup" ${p.busy ? 'disabled' : ''}>Version / Einstellungen</button>
          ${info(INFO.play_help, { title: 'Spielhilfe' })}
        </div>
      </div>
      <div class="play-info">
        <div class="play-status ${s.status}">
          <div class="ps-title">${esc(title)}</div>
          <div class="ps-sub">${esc(sub)}</div>
          ${finished ? `<div class="ps-actions"><button type="button" class="btn primary" data-action="play-new-same">Nochmal spielen</button><button type="button" class="btn" data-action="play-setup">Andere Version</button></div>` : ''}
        </div>
        ${feedbackHTML}
        ${p.error ? `<div class="banner error"><span>${esc(p.error)}</span></div>` : ''}
        <div class="play-versus">
          <span>Du: <strong>${human === 0 ? 'Weiß' : 'Schwarz'}</strong></span>
          <span>KI: <strong>${esc(cpTitle(meta))}</strong></span>
          <span>Spielweise: <strong>${p.style === 'best' ? 'Stark' : 'Variabler'}</strong></span>
        </div>
        <div class="moves-box play-moves" id="play-moves-box">
          <div class="mt-head"><span>Zug</span><span>Weiß</span><span>Schwarz</span></div>
          ${moveRows || '<div class="cp-empty" style="padding:16px">Noch keine Züge.</div>'}
        </div>
      </div>
    </div>
  </section>`;
}

function renderPlay() {
  const d = state.data;
  if (!d || !d.run) return;
  const p = state.play;
  if (p.loading && !p.session) {
    els.view.innerHTML = `<div class="view"><div class="page-head"><h1>Spielen</h1></div><div class="skeleton" style="height:280px"></div></div>`;
    return;
  }
  if (!p.initialized) {
    els.view.innerHTML = `<div class="view"><div class="skeleton" style="height:280px"></div></div>`;
    return;
  }
  const content = p.session ? playActiveHTML() : playSetupHTML();
  els.view.innerHTML = `<div class="view">
    <div class="page-head"><h1>Spielen ${info(INFO.play_page, { title: 'Spielen & Feedback' })}</h1><div class="page-context">${gameType() === 'chess' ? 'Schach 8x8' : 'Tiny 4x4'} <span class="ctx-sep">·</span> zählt nicht als Lernpartie</div></div>
    ${content}
  </div>`;
  if (p.session) scrollPlayMoves();
}

function scrollPlayMoves() {
  const box = document.getElementById('play-moves-box');
  if (box) box.scrollTop = box.scrollHeight;
}

async function startPlay() {
  const d = state.data;
  const p = state.play;
  if (!d || !d.run || !p.checkpointId || p.busy) return;
  p.busy = true; p.error = null; p.session = null; p.selectedSq = null; p.pendingPromo = null;
  renderPlay();
  try {
    const s = await api('/api/play/new', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_id: d.run.id, checkpoint_id: p.checkpointId, human_color: p.humanColor, style: p.style }),
    });
    if (!state.data || !state.data.run || state.data.run.id !== d.run.id) return;
    p.session = s;
    p.checkpointId = s.checkpoint_id;
    p.checkpointMeta = s.checkpoint;
    p.checkpointLabel = cpPlayLabel(s.checkpoint);
    const latestNow = state.data && state.data.latest_checkpoint;
    p.autoLatest = !!(latestNow && latestNow.id === s.checkpoint_id);
    p.humanColor = s.human_color;
    p.style = s.style;
    p.busy = false;
    localStorage.setItem(playStorageKey(d.run.id), s.session_id);
    renderPlay();
  } catch (err) {
    p.busy = false;
    p.error = err.message || 'Partie konnte nicht gestartet werden.';
    renderPlay();
  }
}

async function playSubmitMove(uci) {
  const p = state.play;
  const d = state.data;
  if (!p.session || p.busy) return;
  p.busy = true; p.error = null; p.selectedSq = null; p.pendingPromo = null;
  renderPlay();
  try {
    const s = await api('/api/play/move', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: p.session.session_id, uci }),
    });
    if (!state.data || !state.data.run || (d && state.data.run.id !== d.run.id)) return;
    p.session = s;
    p.busy = false;
    p.selectedSq = null; p.pendingPromo = null;
    renderPlay();
  } catch (err) {
    p.busy = false;
    p.error = err.message || 'Zug konnte nicht gespielt werden.';
    renderPlay();
  }
}

function playSquareClick(sq) {
  const p = state.play;
  const s = p.session;
  if (!s || p.busy || s.status !== 'your_turn') return;
  const legal = s.legal_moves || [];
  const targetMoves = p.selectedSq != null ? legal.filter(m => m.from === p.selectedSq && m.to === sq) : [];
  if (targetMoves.length) {
    if (targetMoves.length > 1) {
      p.pendingPromo = { from: p.selectedSq, to: sq, moves: targetMoves };
      p.error = null;
      renderPlay();
    } else {
      playSubmitMove(targetMoves[0].uci);
    }
    return;
  }
  const piece = s.board[sq] || '';
  const isWhite = piece && piece === piece.toUpperCase();
  const own = piece && ((p.humanColor === 0 && isWhite) || (p.humanColor === 1 && !isWhite));
  if (own) {
    p.selectedSq = p.selectedSq === sq ? null : sq;
    p.pendingPromo = null;
    p.error = null;
  } else {
    p.selectedSq = null;
    p.pendingPromo = null;
  }
  renderPlay();
}

async function playUndo() {
  const p = state.play;
  if (!p.session || p.busy) return;
  p.busy = true; p.error = null; p.selectedSq = null; p.pendingPromo = null;
  renderPlay();
  try {
    const s = await api('/api/play/undo', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: p.session.session_id }),
    });
    p.session = s; p.busy = false;
    renderPlay();
  } catch (err) {
    p.busy = false;
    p.error = err.message || 'Zug konnte nicht zurückgenommen werden.';
    renderPlay();
  }
}

function playBackToSetup() {
  const p = state.play;
  const d = state.data;
  p.session = null; p.selectedSq = null; p.pendingPromo = null; p.error = null; p.busy = false;
  if (d && d.run) localStorage.removeItem(playStorageKey(d.run.id));
  if (p.autoLatest) {
    const cp = defaultPlayCheckpoint();
    if (cp) { p.checkpointId = cp.id; p.checkpointMeta = cp; p.checkpointLabel = cpPlayLabel(cp); }
  }
  renderPlay();
}

/* ==========================================================================
   Actions
   ========================================================================== */

function chartActionMetric(metric) {
  state.chartMetric = metric;
  state.chartFocus = null;
  localStorage.setItem('tc.chartMetric', metric);
  updateChartSection();
}

async function handleAction(action, dataset) {
  const d = state.data;
  if (action === 'retry') { state.loading = true; state.error = null; renderAll(); await fetchLive(); return; }
  if (action === 'mode-switch') { await switchMode(dataset.mode); return; }
  if (action === 'open-models') { openModelsModal(); return; }
  if (action === 'models-close') { closeModelsModal(); return; }
  if (action === 'model-open') {
    const rid = dataset.run;
    closeModelsModal();
    if (rid && rid !== state.runId) await switchRun(rid);
    return;
  }
  if (action === 'model-action') { await runModelAction(dataset.run, dataset.op); return; }
  if (action === 'training-start') {
    if (!d || !d.run || state.controlBusy) return;
    state.controlBusy = true;
    try { await runModelAction(d.run.id, 'start'); } finally { state.controlBusy = false; }
    return;
  }
  if (action === 'training-stop') {
    if (!d || !d.run || state.controlBusy) return;
    state.controlBusy = true;
    try { await runModelAction(d.run.id, 'stop'); } finally { state.controlBusy = false; }
    return;
  }
  if (action === 'pause-toggle') {
    if (!d || !d.run || state.controlBusy) return;
    const paused = !!(d.live && d.live.paused);
    state.controlBusy = true;
    document.querySelectorAll('[data-action="pause-toggle"]').forEach(b => { b.disabled = true; });
    try {
      await api(`/api/runs/${encodeURIComponent(d.run.id)}/${paused ? 'resume' : 'pause'}`, { method: 'POST' });
      if (d.live) d.live.paused = !paused;
      d.live.status = paused ? 'running' : 'paused';
      showToast(paused ? 'Training wird fortgesetzt.' : 'Training pausiert nach dem aktuellen Schritt.');
      renderHeader();
      renderCurrentView();
      await fetchLive();
    } catch (err) {
      showToast('Aktion fehlgeschlagen: ' + err.message);
      document.querySelectorAll('[data-action="pause-toggle"]').forEach(b => { b.disabled = false; });
    } finally {
      state.controlBusy = false;
    }
    return;
  }
  if (action === 'goto-history') { setTab('history'); return; }
  if (action === 'chart-metric') { chartActionMetric(dataset.metric); return; }
  if (action === 'chart-focus') {
    state.chartFocus = state.chartFocus === dataset.series ? null : dataset.series;
    updateChartSection();
    return;
  }
  if (action === 'live-board-toggle') {
    const lb = state.liveBoard;
    lb.playing = !lb.playing;
    if (lb.playing && lb.detail && lb.ply >= (lb.detail.states || []).length - 1) lb.holdUntil = performance.now() + 2000;
    lb.lastAdvance = performance.now();
    renderLive();
    return;
  }
  if (action === 'live-speed') {
    const lb = state.liveBoard;
    lb.speedIdx = (lb.speedIdx + 1) % 5;
    lb.speedMs = [900, 450, 300, 225, 180][lb.speedIdx];
    renderLive();
    return;
  }
  if (action === 'live-speed-set') {
    const lb = state.liveBoard;
    const idx = Math.max(0, Math.min(4, Number(dataset.idx) || 0));
    lb.speedIdx = idx;
    lb.speedMs = [900, 450, 300, 225, 180][idx];
    renderLive();
    return;
  }
  if (action === 'live-board-prev') { cycleShowcase(-1); return; }
  if (action === 'live-board-next') { cycleShowcase(1); return; }
  if (action === 'live-next-game') { autoNextShowcase(); return; }
  if (action === 'live-replay') { loadLiveGame(state.liveBoard.index); return; }
  if (action === 'game-filter') { setGameFilter(dataset.group, dataset.value); return; }
  if (action === 'game-select') { selectGameById(dataset.id, true, false); return; }
  if (action === 'game-retry') { if (state.games.selectedId) selectGameById(state.games.selectedId, false, true); return; }
  if (action === 'games-more') { loadGames(false); return; }
  if (action === 'games-refresh') { loadGames(true); return; }
  if (action === 'pb-first') { playbackSetPly(0); return; }
  if (action === 'pb-prev') { playbackSetPly(state.games.ply - 1); return; }
  if (action === 'pb-next') { playbackSetPly(state.games.ply + 1); return; }
  if (action === 'pb-last') { if (state.games.detail) playbackSetPly(state.games.detail.states.length - 1); return; }
  if (action === 'pb-play') { playbackToggle(); return; }
  if (action === 'pb-move') { playbackSetPly(Number(dataset.ply)); return; }
  if (action === 'pb-jump') { playbackJump(dataset.jump); return; }
  if (action === 'pb-speed') { state.games.speed = Number(dataset.speed); updatePlaybackPanelOnly({ keepScroll: true, noScroll: true }); return; }
  if (action === 'history-filter') {
    const f = dataset.filter === 'all' ? 'all' : 'important';
    if (state.history.filter !== f) { state.history.filter = f; loadHistory(true); }
    return;
  }
  if (action === 'history-more') { loadHistory(false); return; }
  if (action === 'history-refresh') { await fetchLive(); loadHistory(true); return; }
  if (action === 'history-games') {
    const cp = (state.history.items || []).find(c => c.id === dataset.cp) || null;
    openCheckpointGames(dataset.cp, cp);
    return;
  }
  if (action === 'history-compare') {
    const cp = (state.history.items || []).find(c => c.id === dataset.cp);
    if (!cp) return;
    const cmp = state.compare;
    const cands = [d.best_checkpoint, d.compare_defaults && d.compare_defaults.b, d.compare_defaults && d.compare_defaults.a].filter(Boolean);
    let b = cands.find(c => c.id !== cp.id) || null;
    if (!b) { showToast('Es gibt noch keine zweite Version zum Vergleichen.'); return; }
    cmp.a = cp.id; cmp.aMeta = cp;
    cmp.b = b.id; cmp.bMeta = b;
    resetCompareResult();
    closePicker();
    if (state.tab === 'compare') loadCompare(); else setTab('compare');
    return;
  }
  if (action === 'compare-pick') { openPicker('compare', dataset.side === 'a' ? 'a' : 'b'); return; }
  if (action === 'compare-swap') {
    const cmp = state.compare;
    if (!cmp.a || !cmp.b) return;
    const t = cmp.a; cmp.a = cmp.b; cmp.b = t;
    const m = cmp.aMeta; cmp.aMeta = cmp.bMeta; cmp.bMeta = m;
    resetCompareResult();
    loadCompare();
    return;
  }
  if (action === 'compare-retry') { loadCompare(); return; }
  if (action === 'compare-duel') { startDuel(); return; }
  if (action === 'compare-open-games') {
    const cmp = state.compare;
    const meta = dataset.side === 'a' ? cmp.aMeta : cmp.bMeta;
    if (meta) openCheckpointGames(meta.id, meta);
    return;
  }
  if (action === 'open-cp-picker') {
    const target = dataset.target === 'games' ? 'games' : dataset.target === 'play' ? 'play' : 'compare';
    openPicker(target, null);
    return;
  }
  if (action === 'play-color') { state.play.humanColor = dataset.color === '1' ? 1 : 0; renderPlay(); return; }
  if (action === 'play-style') { state.play.style = dataset.style === 'varied' ? 'varied' : 'best'; renderPlay(); return; }
  if (action === 'play-new' || action === 'play-new-same') { startPlay(); return; }
  if (action === 'play-resume') {
    const rid = state.data && state.data.run ? state.data.run.id : null;
    const last = rid ? localStorage.getItem(playStorageKey(rid)) : null;
    if (last) resumePlaySession(last);
    return;
  }
  if (action === 'play-setup') { playBackToSetup(); return; }
  if (action === 'play-undo') { playUndo(); return; }
  if (action === 'play-square') { playSquareClick(Number(dataset.sq)); return; }
  if (action === 'play-promote') {
    const pl = state.play;
    if (pl.pendingPromo && !pl.busy) {
      const m = pl.pendingPromo.moves.find(x => x.uci === dataset.uci);
      if (m) playSubmitMove(m.uci);
    }
    return;
  }
  if (action === 'play-promo-cancel') { state.play.pendingPromo = null; renderPlay(); return; }
  if (action === 'picker-close') { closePicker(); return; }
  if (action === 'picker-load-more') { loadPicker(false); return; }
  if (action === 'picker-select') { selectPickerItem(dataset.id); return; }
  if (action === 'picker-quick') {
    const p = state.picker;
    p.query = dataset.q || '';
    const inp = document.getElementById('picker-search');
    if (inp) inp.value = p.query;
    p.token++;
    p.loading = true; p.error = null; p.items = []; p.total = 0; p.offset = 0;
    renderPickerList();
    loadPicker(true);
    return;
  }
}

/* ==========================================================================
   Event wiring & timers
   ========================================================================== */

document.addEventListener('click', ev => {
  // Info tooltip toggle (one fixed popover for all views)
  const inf = ev.target.closest('.info');
  if (inf) {
    ev.preventDefault();
    ev.stopPropagation();
    if (activeInfo === inf) closeInfoPop(); else openInfoPop(inf);
    return;
  }
  closeInfoPop();

  // Picker / models backdrop
  if (ev.target.matches && ev.target.matches('[data-picker-backdrop]')) { closePicker(); return; }
  if (ev.target.matches && ev.target.matches('[data-models-backdrop]')) { closeModelsModal(); return; }

  // Dropdowns
  const selectBtn = ev.target.closest('.select-btn');
  if (selectBtn) {
    const dd = selectBtn.closest('.dropdown');
    const wasOpen = dd.classList.contains('open');
    closeDropdowns(dd);
    dd.classList.toggle('open', !wasOpen);
    selectBtn.setAttribute('aria-expanded', String(!wasOpen));
    ev.stopPropagation();
    return;
  }
  const option = ev.target.closest('.dropdown-menu button');
  if (option) {
    const dd = option.closest('.dropdown');
    const id = dd.dataset.dropdown;
    const value = option.dataset.value;
    closeDropdowns();
    const entry = state.dropdowns[id];
    if (entry && typeof entry.onChange === 'function') entry.onChange(value);
    ev.stopPropagation();
    return;
  }
  if (!ev.target.closest('.dropdown')) closeDropdowns();

  // Tabs and actions
  const tabBtn = ev.target.closest('[data-tab]');
  if (tabBtn) { setTab(tabBtn.dataset.tab); return; }
  const actBtn = ev.target.closest('[data-action]');
  if (actBtn && !actBtn.disabled) handleAction(actBtn.dataset.action, actBtn.dataset);
});

document.addEventListener('input', ev => {
  if (ev.target && ev.target.id === 'picker-search' && state.picker.open) {
    const value = ev.target.value || '';
    clearTimeout(pickerSearchTimer);
    pickerSearchTimer = setTimeout(() => {
      if (!state.picker.open) return;
      state.picker.query = value;
      loadPicker(true);
    }, 220);
  }
});

document.addEventListener('keydown', ev => {
  if (ev.key === 'Escape') {
    if (activeInfo) { closeInfoPop(); return; }
    if (state.picker.open) { closePicker(); return; }
    if (state.modelsModal.open) { closeModelsModal(); return; }
    closeDropdowns(); closeInfos(); hideTooltip();
    return;
  }
  if (state.picker.open) return;
  const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toLowerCase() : '';
  if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
  if (state.tab !== 'games' || !state.games.detail) return;
  const inButton = ev.target && ev.target.closest && ev.target.closest('button, a, [role="button"]');
  if (ev.key === 'ArrowLeft') { ev.preventDefault(); playbackSetPly(state.games.ply - 1); }
  else if (ev.key === 'ArrowRight') { ev.preventDefault(); playbackSetPly(state.games.ply + 1); }
  else if (ev.key === ' ' || ev.code === 'Space') { if (inButton) return; ev.preventDefault(); playbackToggle(); }
  else if (ev.key === 'Home') { ev.preventDefault(); playbackSetPly(0); }
  else if (ev.key === 'End') { ev.preventDefault(); if (state.games.detail) playbackSetPly(state.games.detail.states.length - 1); }
});

window.addEventListener('hashchange', () => {
  const tab = normalizeTab((location.hash || '').replace('#', ''));
  if (tab !== state.tab) setTab(tab);
});
window.addEventListener('resize', () => { hideTooltip(); closeInfoPop(); });
window.addEventListener('scroll', ev => {
  if (els.infoPop && els.infoPop.contains(ev.target)) return;
  if (!activeInfo || !document.contains(activeInfo)) { closeInfoPop(); return; }
  if (window.innerWidth > 560) positionInfoPop();
}, true);

setInterval(liveBoardTick, 180);
setInterval(playbackTick, 100);

async function init() {
  renderBottomNav();
  renderHeader();
  els.view.innerHTML = skeletonHTML();
  await fetchLive();
  if (state.data && state.data.run && state.data.run.status === 'stopped' && !sessionStorage.getItem('tc.autoSwitched')) {
    const active = (state.data.runs || []).find(r => r.status === 'running' && r.id !== state.data.run.id);
    if (active) {
      sessionStorage.setItem('tc.autoSwitched', '1');
      await switchRun(active.id);
    }
  }
  ensureStream();
  setInterval(() => {
    if (!state.es || state.es.readyState === 2) fetchLive();
  }, 4000);
  setInterval(() => {
    if (state.modelsModal.open && !state.modelsModal.busy) loadModels(true);
  }, 3000);
}

init();
