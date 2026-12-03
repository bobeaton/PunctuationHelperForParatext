/* Punctuation Helper: review punctuation changes in one chapter and save straight into the SFM.
 *
 * DATA (embedded by punctuation/pages.py): raw = the chapter exactly as it was in the SFM when the page was built
 * (after the automatic changes); junctions[n] = {a, z, u, o, s?, p?, v}: the punctuation after word n
 * occupies raw[a:z]; u = that text now (updated), o = before the automatic changes (original),
 * s = an unapplied suggestion (mark, '' = remove) with probability p.
 *
 * state[n] (absent = keep the update): {k:'o'} undo to original, {k:'s'} accept suggestion,
 * {k:'c', m:'<mark>'} the translator's own mark.  quotes[n] = {b:1} opening quote before word n,
 * {e:1} closing quote after word n and its punctuation.  Save rebuilds the chapter from raw + state + quotes.
 *
 * Editing a verse's text (editVerse) rewrites raw / junctions / pieces for that verse: words that are still
 * there (same spelling, in order) keep their junction, decision and quotes; changed or new words get a plain
 * junction and are underlined.  After such an edit the model is saved in NN.decisions.json ("model") so the
 * page can continue from it next time.
 */
"use strict";
// punctuation marks the page edits (DATA.marks) and characters stripped off word edges (DATA.punct);
// the defaults are only for tests without a page
let MARKS = ",।॥!?.;:";
let PUNCT = ",।?!;:.\"“”‘’()॥–—";
function configure(data) { if (data.marks) MARKS = data.marks; if (data.punct) PUNCT = data.punct; }
const OPEN_Q = "\u201C", CLOSE_Q = "\u201D";

/* ---------- pure functions (tested in Node) ---------- */
function markOf(t) { return [...t].filter(c => MARKS.includes(c)).join(""); }
/* what stays when the mark changes (quotes, markers); a space that only separated a standalone mark goes */
function keptOf(t) { return [...t].filter(c => !MARKS.includes(c)).join("").replace(/^\s+/, ""); }

function trailFor(j, st) {
  if (!st) return j.u;
  if (st.k === "o") return j.o;
  if (st.k === "s") return j.s + keptOf(j.u);
  return st.m + keptOf(j.u);
}

/* J[n].ws = where word n starts in raw (from the display pieces) */
function addWordStarts(data) {
  for (const pc of data.pieces) if (pc.w !== undefined) data.junctions[pc.j].ws = data.junctions[pc.j].a - pc.w.length;
}

function applyAll(raw, junctions, state, quotes) {
  quotes = quotes || {};
  let out = raw;
  for (let n = junctions.length - 1; n >= 0; n--) {
    const j = junctions[n], q = quotes[n] || {};
    out = out.slice(0, j.a) + trailFor(j, state[n]) + (q.e ? CLOSE_Q : "") + out.slice(j.z);
    if (q.b) out = out.slice(0, j.ws) + OPEN_Q + out.slice(j.ws);
  }
  return out;
}

/* what a displayed change does: add a mark, delete one, or replace one with another */
function kindOf(from, to) {
  if (from === to) return "";
  return !from ? "kadd" : !to ? "kdel" : "krep";
}

/* -> [start, end] of "\c N" up to the next "\c " line (or end of file), or null */
function chapterSpan(text, ch) {
  const re = new RegExp("(^|\\n)\\\\c " + ch + "(?=\\s)");
  const m = re.exec(text);
  if (!m) return null;
  const start = m.index + m[1].length;
  const next = /\n\\c \d+/g;
  next.lastIndex = start + 1;
  const n = next.exec(text);
  return [start, n ? n.index + 1 : text.length];
}

/* the state that makes junction n produce trail t */
function stateFor(j, t) {
  if (t === j.u) return undefined;
  if (t === j.o) return { k: "o" };
  if (j.s !== undefined && t === j.s + keptOf(j.u)) return { k: "s" };
  return { k: "c", m: markOf(t) };
}

/* ---- editing the text of one verse ---- */

/* words of a verse as punctuation/usfm.py enumerates them -> {words: [{pre, core, trail}]}; pre = text since the last trail */
/* USFM inside a verse that is not text (as in punctuation/usfm.py): notes, milestones, attributes, markers */
const NOTE_RE = /\\(f|fe|ef|x|ex|fig)\s[\s\S]*?\\\1\*/g;
const MILESTONE_RE = /\\[a-z]+\d*-[se]\b[^\\\n]*\\\*/g;
const ATTRS_RE = /\|[^\\\n]*(?=\\)/g;
const MARKER_RE = /\\\+?[a-z][a-z0-9-]*\*?/g;
const NONTEXT_RE = new RegExp([NOTE_RE.source, MILESTONE_RE.source, ATTRS_RE.source, MARKER_RE.source].join("|"), "g");
const blank = t => t.replace(/[^\n]/g, " ");
function maskUsfm(t) { return t.replace(NOTE_RE, blank).replace(MILESTONE_RE, blank).replace(ATTRS_RE, blank).replace(MARKER_RE, blank); }
function nonText(t) { return (t.match(NONTEXT_RE) || []).join("\u0001"); }
function displayText(t) { return t.replace(NOTE_RE, "").replace(MILESTONE_RE, "").replace(ATTRS_RE, "").replace(MARKER_RE, "").replace(/\s+/g, " "); }

function tokenizeVerse(text) {
  const words = [], re = /\S+/g, masked = maskUsfm(text);
  let m;
  while ((m = re.exec(masked))) {
    const tok = m[0];
    let a = 0, b = tok.length;
    while (a < b && PUNCT.includes(tok[a])) a++;
    while (b > a && PUNCT.includes(tok[b - 1])) b--;
    if (a === b) { if (words.length) words[words.length - 1].te = m.index + tok.length; continue; }
    words.push({ cs: m.index + a, ce: m.index + b, te: m.index + tok.length });
  }
  return words.map((w, k) => ({ pre: text.slice(k ? words[k - 1].te : 0, w.cs), core: text.slice(w.cs, w.ce), trail: text.slice(w.ce, w.te) }));
}

/* longest common subsequence of two word lists -> for each b index the matching a index or -1 */
function lcsMatch(A, B) {
  const L = Array.from({ length: A.length + 1 }, () => new Array(B.length + 1).fill(0));
  for (let i = A.length - 1; i >= 0; i--)
    for (let k = B.length - 1; k >= 0; k--)
      L[i][k] = A[i] === B[k] ? L[i + 1][k + 1] + 1 : Math.max(L[i + 1][k], L[i][k + 1]);
  const res = new Array(B.length).fill(-1);
  let i = 0, k = 0;
  while (i < A.length && k < B.length) {
    if (A[i] === B[k]) { res[k] = i; i++; k++; }
    else if (L[i + 1][k] >= L[i][k + 1]) i++;
    else k++;
  }
  return res;
}

function verseRange(J, v) {
  let n0 = -1, n1 = -1;
  J.forEach((j, n) => { if (j.v === v) { if (n0 < 0) n0 = n; n1 = n + 1; } });
  return [n0, n1];
}

/* the verse's words as they are now shown (accepted decisions + quotes applied, open suggestions not) */
function verseText(m, state, quotes, v) {
  const J = m.junctions, [n0, n1] = verseRange(J, v);
  let out = "";
  for (let n = n0; n < n1; n++) {
    const j = J[n], q = quotes[n] || {};
    if (n > n0) out += m.raw.slice(J[n - 1].z, j.ws);
    out += (q.b ? OPEN_Q : "") + m.raw.slice(j.ws, j.a) + trailFor(j, state[n]) + (q.e ? CLOSE_Q : "");
  }
  return out;
}

/* -> {model, state, quotes} with verse v replaced by newText (pure: the inputs are not changed) */
function editVerse(m, state, quotes, v, newText) {
  const J = m.junctions, [n0, n1] = verseRange(J, v);
  if (n0 < 0) throw new Error(`Verse ${v} has no words.`);
  newText = newText.replace(/\s+/g, " ").trim();
  if (nonText(newText) !== nonText(verseText(m, state, quotes, v)))
    throw new Error("Please leave the parts that start with \\ (footnotes, markers) as they are – change those in Paratext.");
  const toks = tokenizeVerse(newText);
  if (!toks.length) throw new Error("The verse needs at least one word.");
  const s0 = J[n0].ws, e0 = J[n1 - 1].z;
  const oldEdited = {};
  for (const pc of m.pieces) if (pc.w !== undefined && pc.e) oldEdited[pc.j] = 1;
  const match = lcsMatch(J.slice(n0, n1).map(j => m.raw.slice(j.ws, j.a)), toks.map(t => t.core));
  let out = "";
  const NJ = [], nState = {}, nQuotes = {}, nPieces = [];
  toks.forEach((t, k) => {
    const on = match[k] >= 0 ? n0 + match[k] : -1, nn = n0 + k;
    const j = on >= 0 ? J[on] : null, q = on >= 0 ? (quotes[on] || {}) : {}, nq = {};
    let pre = t.pre;
    if (j && q.b && pre.endsWith(OPEN_Q)) { pre = pre.slice(0, -1); nq.b = 1; }
    out += pre;
    if (pre) { const d = displayText(pre); if (d) nPieces.push({ t: d }); }
    const ws = s0 + out.length;
    out += t.core;
    const a = s0 + out.length;
    let jd = null;
    if (j) {
      // keep the junction if some decision on it reproduces the trail he typed (closing quote first)
      const cands = q.e && t.trail.endsWith(CLOSE_Q) ? [[t.trail.slice(0, -1), 1], [t.trail, 0]] : [[t.trail, 0]];
      for (const [tr, e] of cands) {
        const st = trailFor(j, state[on]) === tr ? state[on] : stateFor(j, tr);
        if (trailFor(j, st) !== tr) continue;
        out += j.u;
        jd = Object.assign({}, j, { ws, a, z: s0 + out.length });
        if (st) nState[nn] = st;
        if (e) nq.e = 1;
        break;
      }
    }
    if (!jd) { out += t.trail; jd = { a, z: s0 + out.length, u: t.trail, o: t.trail, v, ws }; }
    if (Object.keys(nq).length) nQuotes[nn] = nq;
    NJ.push(jd);
    const pc = { w: t.core, j: nn };
    if (on < 0 || oldEdited[on]) pc.e = 1;
    nPieces.push(pc);
  });
  const delta = out.length - (e0 - s0), shift = NJ.length - (n1 - n0);
  const raw = m.raw.slice(0, s0) + out + m.raw.slice(e0);
  const junctions = J.slice(0, n0).concat(NJ, J.slice(n1).map(j => Object.assign({}, j, { a: j.a + delta, z: j.z + delta, ws: j.ws + delta })));
  const remap = (obj, add) => { for (const [n, x] of Object.entries(obj)) { const i = +n; if (i < n0) add[i] = x; else if (i >= n1) add[i + shift] = x; } return add; };
  const p0 = m.pieces.findIndex(pc => pc.w !== undefined && pc.j === n0);
  const p1 = m.pieces.findIndex(pc => pc.w !== undefined && pc.j === n1 - 1);
  const pieces = m.pieces.slice(0, p0).concat(nPieces,
    m.pieces.slice(p1 + 1).map(pc => pc.w !== undefined ? Object.assign({}, pc, { j: pc.j + shift }) : pc));
  return { model: Object.assign({}, m, { raw, junctions, pieces }), state: remap(state, nState), quotes: remap(quotes, nQuotes) };
}

if (typeof module !== "undefined") module.exports = { configure, markOf, keptOf, trailFor, applyAll, chapterSpan, stateFor, addWordStarts, kindOf, OPEN_Q, CLOSE_Q,
  tokenizeVerse, lcsMatch, verseText, editVerse, maskUsfm, nonText };

/* ---------- browser app ---------- */
if (typeof window !== "undefined") (function () {
  configure(DATA);
  addWordStarts(DATA);
  const HELPER_DIR = ["shared", "PunctuationHelper", DATA.book];
  let J = DATA.junctions;
  let edits = [];          // [{verse, before, after}] text edits made on this page (also saved)
  let state = {};          // n -> state
  let quotes = {};         // n -> {b?:1, e?:1}
  let baseText = null;     // chapter text in the SFM that the page verified (DATA.raw or the last save)
  let dirty = false, ready = false;
  const $ = id => document.getElementById(id);

  /* ---- handle storage (IndexedDB) so Edge remembers the project folder ---- */
  function idb() {
    return new Promise((res, rej) => {
      const r = indexedDB.open("punctHelper", 1);
      r.onupgradeneeded = () => r.result.createObjectStore("kv");
      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    });
  }
  async function kvGet(k) {
    try { const db = await idb(); return await new Promise(res => { const q = db.transaction("kv").objectStore("kv").get(k); q.onsuccess = () => res(q.result); q.onerror = () => res(undefined); }); }
    catch (e) { return undefined; }
  }
  async function kvSet(k, v) {
    try { const db = await idb(); await new Promise(res => { const t = db.transaction("kv", "readwrite"); t.objectStore("kv").put(v, k); t.oncomplete = res; t.onerror = res; }); }
    catch (e) { /* not remembered: he will be asked for the folder again next time */ }
  }

  async function projectDir() {
    let h = await kvGet("projectDir");
    if (h) {
      let p = await h.queryPermission({ mode: "readwrite" });
      if (p !== "granted") p = await h.requestPermission({ mode: "readwrite" });
      if (p === "granted") {
        try { await h.getFileHandle(DATA.sfm); return h; } catch (e) { /* moved: ask again */ }
      }
    }
    h = await window.showDirectoryPicker({ id: "dogProject", mode: "readwrite" });
    try { await h.getFileHandle(DATA.sfm); }
    catch (e) { throw new Error(`The folder "${h.name}" has no ${DATA.sfm}. Choose the ${DATA.project} project folder (in My Paratext 9 Projects).`); }
    await kvSet("projectDir", h);
    return h;
  }

  async function readText(fh) {
    const buf = await (await fh.getFile()).arrayBuffer();
    return new TextDecoder("utf-8", { ignoreBOM: true, fatal: true }).decode(buf);   // keep a BOM if there is one
  }
  async function helperDir(dir, create) {
    let d = dir;
    for (const n of HELPER_DIR) d = await d.getDirectoryHandle(n, { create });
    return d;
  }
  async function writeFile(dirH, name, text) {
    const fh = await dirH.getFileHandle(name, { create: true });
    const w = await fh.createWritable();
    await w.write(text);
    await w.close();
  }

  let dir = null;

  async function verify() {
    dir = await projectDir();
    const text = await readText(await dir.getFileHandle(DATA.sfm));
    const sp = chapterSpan(text, DATA.chapter);
    if (!sp) throw new Error(`Chapter ${DATA.chapter} is not in ${DATA.sfm}.`);
    const chap = text.slice(sp[0], sp[1]);
    let saved = null;
    try {
      const h = await helperDir(dir, false);
      saved = JSON.parse(await readText(await h.getFileHandle(`${DATA.chapter}.decisions.json`)));
    } catch (e) { /* never saved */ }
    if (saved && saved.savedText === chap) {
      state = saved.state || {};
      quotes = saved.quotes || {};
      edits = saved.edits || [];
      if (saved.model) { DATA.raw = saved.model.raw; DATA.junctions = J = saved.model.junctions; DATA.pieces = saved.model.pieces; }
      baseText = chap;
      return `Continuing from your save of ${new Date(saved.savedAt).toLocaleString()}.`;
    }
    if (chap === DATA.raw) { state = {}; quotes = {}; edits = []; baseText = chap; return ""; }
    throw new Error(`Chapter ${DATA.chapter} in ${DATA.sfm} has changed since this page was made ` +
      `(probably edited in Paratext). To be safe this page will not change it. Please tell ${DATA.contact || "the person who made these pages"}.`);
  }

  async function save() {
    $("save").disabled = true;
    status("Saving…");
    try {
      const fh = await dir.getFileHandle(DATA.sfm);
      const text = await readText(fh);
      const sp = chapterSpan(text, DATA.chapter);
      const chap = sp && text.slice(sp[0], sp[1]);
      if (chap !== baseText) throw new Error(`Chapter ${DATA.chapter} was changed by something else since you opened this page. Nothing saved.`);
      const newChap = applyAll(DATA.raw, J, state, quotes);
      const h = await helperDir(dir, true);
      const bdir = await h.getDirectoryHandle("backups", { create: true });
      const stamp = new Date().toISOString().replace(/[:.]/g, "-");
      await writeFile(bdir, `${DATA.chapter}_${stamp}.txt`, chap);
      const w = await fh.createWritable();
      await w.write(text.slice(0, sp[0]) + newChap + text.slice(sp[1]));
      await w.close();
      const c = counts();
      await writeFile(h, `${DATA.chapter}.decisions.json`, JSON.stringify({
        chapter: DATA.chapter, savedAt: new Date().toISOString(), counts: c, state, quotes, savedText: newChap, edits,
        model: edits.length ? { raw: DATA.raw, junctions: J, pieces: DATA.pieces } : undefined,
        undone: Object.entries(state).filter(([, s]) => s.k === "o").map(([n]) => ({ verse: J[n].v, word: wordOf(n), auto: J[n].u, original: J[n].o })),
        accepted: Object.entries(state).filter(([, s]) => s.k === "s").map(([n]) => ({ verse: J[n].v, word: wordOf(n), mark: J[n].s })),
        own: Object.entries(state).filter(([, s]) => s.k === "c").map(([n, s]) => ({ verse: J[n].v, word: wordOf(n), mark: s.m })),
        quotesAdded: Object.entries(quotes).flatMap(([n, q]) => [...(q.b ? [{ verse: J[n].v, word: wordOf(n), quote: OPEN_Q + " before" }] : []),
                                                               ...(q.e ? [{ verse: J[n].v, word: wordOf(n), quote: CLOSE_Q + " after" }] : [])]),
      }, null, 1));
      baseText = newChap;
      dirty = false;
      try { localStorage.setItem(`punctHelper:${DATA.project}:${DATA.book}:` + DATA.chapter, new Date().toISOString()); } catch (e) { }
      status(`Saved to ${DATA.sfm} at ${new Date().toLocaleTimeString()}. You can reopen the chapter in Paratext.`, "ok");
    } catch (e) {
      status(e.message || String(e), "err");
    }
    refreshBar();
  }

  /* ---- rendering ---- */
  const wordIdx = {};
  function wordOf(n) { return wordIdx[n] || ""; }

  function render() {
    for (const k in wordIdx) delete wordIdx[k];
    const main = $("text");
    main.textContent = "";
    let p = document.createElement("p");
    main.appendChild(p);
    for (const pc of DATA.pieces) {
      if (pc.h !== undefined) { const h = document.createElement("h2"); h.textContent = pc.h; main.appendChild(h); p = document.createElement("p"); main.appendChild(p); }
      else if (pc.p) { if (p.childNodes.length) { p = document.createElement("p"); main.appendChild(p); } }
      else if (pc.v !== undefined) { const s = document.createElement("span"); s.className = "vn"; s.textContent = pc.v; p.appendChild(s); }
      else if (pc.spk !== undefined) { const s = document.createElement("span"); s.className = "spk"; s.textContent = pc.spk; p.appendChild(s); }
      else if (pc.t !== undefined) { p.appendChild(document.createTextNode(pc.t)); }
      else if (pc.w !== undefined) {
        wordIdx[pc.j] = pc.w;
        const qb = document.createElement("span");
        qb.dataset.j = pc.j; qb.dataset.q = "b"; qb.id = "qb" + pc.j;
        const wm = document.createElement("span"); wm.className = "wm"; p.appendChild(wm);  // word + its marks never split across lines
        wm.appendChild(qb);
        const w = document.createElement("span");
        w.className = pc.e ? "w edited" : "w"; w.dataset.j = pc.j; w.textContent = pc.w;
        if (pc.e) w.title = "Word changed by your text edit";
        wm.appendChild(w);
        const m = document.createElement("span");
        m.dataset.j = pc.j; m.id = "m" + pc.j;
        wm.appendChild(m);
        const qe = document.createElement("span");
        qe.dataset.j = pc.j; qe.dataset.q = "e"; qe.id = "qe" + pc.j;
        wm.appendChild(qe);
        drawMark(pc.j);
        drawQuote(pc.j, "b"); drawQuote(pc.j, "e");
      }
    }
  }

  function el(tag, txt) { const e = document.createElement(tag); e.textContent = txt; return e; }

  function drawMark(n) {
    const j = J[n], st = state[n], m = $("m" + n);
    m.textContent = "";
    m.className = "mk";
    const mo = markOf(j.o), mu = markOf(j.u), kept = keptOf(j.u);
    const diff = (from, to) => { if (from !== to) { if (from) m.appendChild(el("del", from)); if (to) m.appendChild(el("ins", to)); const k = kindOf(from, to); if (k) m.classList.add(k); } else if (to) m.appendChild(document.createTextNode(to)); };
    if (!st) {
      if (j.o !== j.u) { m.classList.add("chg", "click"); diff(mo, mu); m.title = "Automatic change – click to undo"; }
      else if (j.s !== undefined) { m.classList.add("sug", "click"); diff(mu, j.s); m.title = `Suggestion (${Math.round(j.p * 100)}%) – click to accept`;
        if (!mu && !j.s) m.textContent = ""; }
      else if (mu) m.appendChild(document.createTextNode(mu));
    } else if (st.k === "o") { m.classList.add("rej", "click"); diff(mu, mo); m.title = "Undone – click to apply the change again"; }
    else if (st.k === "s") { m.classList.add("sugon", "click"); diff(mu, j.s); m.title = "Suggestion accepted – click to remove"; }
    else { m.classList.add("cus", "click"); diff(mu, st.m); m.title = "Your edit – click to go back to the automatic text"; }
    if (kept) m.appendChild(document.createTextNode(kept));
    const k = ["kadd", "kdel", "krep"].find(c => m.classList.contains(c));
    if (k && m.classList.contains("sug")) m.title = `Suggestion (${Math.round(j.p * 100)}%) to ${ACT[k]} – click to do it` + (j.r ? `\nWhy: ${j.r}` : "");
  }

  const ACT = { kadd: "add", kdel: "remove", krep: "replace" };
  function drawQuote(n, side) {
    const q = $("q" + side + n);
    q.textContent = "";
    if (quotes[n] && quotes[n][side]) {
      q.className = "mk cus kadd click";
      q.appendChild(el("ins", side === "b" ? OPEN_Q : CLOSE_Q));
      q.title = "Your quotation mark – click to remove it";
    } else { q.className = ""; q.removeAttribute("title"); }
  }

  function setQuote(n, side, on) {
    const q = Object.assign({}, quotes[n]);
    if (on) q[side] = 1; else delete q[side];
    if (Object.keys(q).length) quotes[n] = q; else delete quotes[n];
    dirty = true;
    drawQuote(n, side);
    refreshBar();
  }

  function setState(n, st) {
    if (st === undefined) delete state[n]; else state[n] = st;
    dirty = true;
    drawMark(n);
    refreshBar();
  }

  function counts() {
    let changes = 0, undone = 0, sugs = 0, accepted = 0, own = 0;
    J.forEach((j, n) => {
      if (j.o !== j.u) { changes++; if (state[n] && state[n].k === "o") undone++; }
      if (j.s !== undefined) { sugs++; if (state[n] && state[n].k === "s") accepted++; }
      if (state[n] && state[n].k === "c") own++;
      if (quotes[n]) own += Object.keys(quotes[n]).length;
    });
    return { changes, undone, suggestions: sugs, accepted, own, textEdits: edits.length };
  }

  function refreshBar() {
    const c = counts();
    $("counts").textContent = `${c.changes} changes (${c.undone} undone) · ${c.accepted} of ${c.suggestions} suggestions accepted · ${c.own} own edits` + (c.textEdits ? ` · ${c.textEdits} verse text edits` : "");
    $("save").disabled = !ready || !dirty;
    $("save").textContent = dirty ? "Save" : "Saved";
  }

  function status(msg, cls) { const s = $("status"); s.textContent = msg; s.className = "row " + (cls || ""); }

  /* ---- interaction ---- */
  $("text").addEventListener("click", e => {
    const m = e.target.closest(".mk.click");
    if (!m || !ready) return;
    if (m.dataset.q) { setQuote(+m.dataset.j, m.dataset.q, false); return; }
    const n = +m.dataset.j, j = J[n], st = state[n];
    if (!st) setState(n, j.o !== j.u ? { k: "o" } : (j.s !== undefined ? { k: "s" } : undefined));
    else setState(n, undefined);
  });

  const menu = $("menu");
  $("text").addEventListener("contextmenu", e => {
    const t = e.target.closest("[data-j]");
    if (!t || !ready) return;
    e.preventDefault();
    const n = +t.dataset.j, j = J[n];
    // which edge of the word was clicked: left half of the word (or its opening quote) -> before it
    let side = "e";
    if (t.dataset.q) side = t.dataset.q;
    else if (t.classList.contains("w")) { const r = t.getBoundingClientRect(); side = e.clientX < r.left + r.width / 2 ? "b" : "e"; }
    const cur = markOf(trailFor(j, state[n]));
    menu.textContent = "";
    menu.appendChild(Object.assign(el("div", `Punctuation after “${wordOf(n)}”`), { className: "lbl" }));
    const row = document.createElement("div"); row.className = "marks";
    for (const mk of DATA.menuMarks || [",", "।", "?", "!", ";", ":"]) {
      const b = el("button", mk);
      if (cur === mk) b.className = "cur";
      b.onclick = () => { setState(n, stateFor(j, mk + keptOf(j.u))); hideMenu(); };
      row.appendChild(b);
    }
    menu.appendChild(row);
    const item = (label, fn) => { const b = el("button", label); b.className = "item"; b.onclick = () => { fn(); hideMenu(); }; menu.appendChild(b); };
    item("No punctuation", () => setState(n, stateFor(j, keptOf(j.u))));
    if (j.o !== j.u || state[n]) {
      item(`Original: ${markOf(j.o) || "(none)"}`, () => setState(n, stateFor(j, j.o)));
      item(`Automatic: ${markOf(j.u) || "(none)"}`, () => setState(n, undefined));
    }
    menu.appendChild(Object.assign(el("div", "Quotation marks"), { className: "lbl sep" }));
    const q = quotes[n] || {}, w = wordOf(n);
    const qItem = s => {
      const what = s === "b" ? `opening quote before ${OPEN_Q}${w}${CLOSE_Q}` : `closing quote after ${OPEN_Q}${w}${CLOSE_Q}`;
      item(q[s] ? "Remove " + what : `${s === "b" ? OPEN_Q : CLOSE_Q}   Add ${what}`, () => setQuote(n, s, !q[s]));
      if (s === side) menu.lastChild.classList.add("near");
    };
    qItem(side); qItem(side === "b" ? "e" : "b");
    menu.appendChild(Object.assign(el("div", "Text"), { className: "lbl sep" }));
    item(`✎  Edit the text of verse ${j.v}…`, () => openEdit(j.v));
    menu.hidden = false;
    const r = menu.getBoundingClientRect();
    menu.style.left = Math.min(e.clientX, innerWidth - r.width - 8) + "px";
    menu.style.top = Math.min(e.clientY, innerHeight - r.height - 8) + "px";
  });
  function hideMenu() { menu.hidden = true; }

  /* ---- edit the text of a verse ---- */
  const edBox = document.createElement("div");
  edBox.className = "modal"; edBox.hidden = true;
  edBox.innerHTML = `<div class="box edit"><h2 id="edTitle"></h2>
    <p class="hint">The punctuation you have accepted is already in this text; suggestions you have not accepted are not.
       Change anything you like (spelling, words, punctuation), then Apply. The other verses keep their boxes.</p>
    <textarea id="edText" spellcheck="false"></textarea>
    <p id="edMsg" class="err"></p>
    <div class="btns"><button id="edOk">Apply</button> <button id="edCancel" class="sec">Cancel</button></div></div>`;
  document.body.appendChild(edBox);
  let edVerse = null;
  function openEdit(v) {
    edVerse = v;
    $("edTitle").textContent = `${DATA.book} ${DATA.chapter}:${v} – edit the text`;
    $("edText").value = verseText({ raw: DATA.raw, junctions: J, pieces: DATA.pieces }, state, quotes, v);
    $("edMsg").textContent = "";
    edBox.hidden = false;
    $("edText").focus();
  }
  function closeEdit() { edBox.hidden = true; edVerse = null; }
  $("edCancel").addEventListener("click", closeEdit);
  $("edOk").addEventListener("click", () => {
    const m0 = { raw: DATA.raw, junctions: J, pieces: DATA.pieces };
    const before = verseText(m0, state, quotes, edVerse), after = $("edText").value.replace(/\s+/g, " ").trim();
    if (after === before) { closeEdit(); return; }
    try {
      const r = editVerse(m0, state, quotes, edVerse, after);
      DATA.raw = r.model.raw; DATA.junctions = J = r.model.junctions; DATA.pieces = r.model.pieces;
      state = r.state; quotes = r.quotes;
      edits.push({ verse: edVerse, before, after, at: new Date().toISOString() });
      dirty = true;
      const y = window.scrollY;
      render();
      window.scrollTo(0, y);
      refreshBar();
      status(`Verse ${edVerse} changed – click Save to write it to ${DATA.sfm}.`, "ok");
      closeEdit();
    } catch (e) { $("edMsg").textContent = e.message || String(e); }
  });
  document.addEventListener("click", e => { if (!menu.contains(e.target)) hideMenu(); });
  document.addEventListener("keydown", e => { if (e.key === "Escape") { hideMenu(); if (!edBox.hidden) closeEdit(); } });
  window.addEventListener("scroll", hideMenu, { passive: true });

  $("showSug").addEventListener("change", e => document.body.classList.toggle("nosug", !e.target.checked));
  $("save").addEventListener("click", save);
  window.addEventListener("beforeunload", e => { if (dirty) { e.preventDefault(); e.returnValue = ""; } });

  for (const [id, ch] of [["prev", DATA.prev], ["next", DATA.next]]) {
    if (ch == null) $(id).classList.add("off"); else $(id).href = ch + ".html";
  }
  const legend = document.querySelector("#bar .legend");
  if (legend) legend.innerHTML =
    `<span>Line: <span class="mk chg kadd"><ins>,</ins></span> dashed = add` +
    ` &nbsp;<span class="mk chg kdel"><del>।</del></span> solid = remove` +
    ` &nbsp;<span class="mk chg krep"><del>।</del><ins>,</ins></span> dotted = replace</span>` +
    `<span>Colour: <b class="c-add">green</b>/<b class="c-del">red</b> = done (click to undo)` +
    ` · <b class="c-sug">purple</b> = suggestion (click to do it) · <b class="c-rej">grey</b> = undone` +
    ` · <b class="c-cus">blue</b> = your edit</span>` +
    `<span class="hint">Right-click a word to choose its punctuation, add ${OPEN_Q} ${CLOSE_Q}, or edit the verse's text</span>`;
  $("title").textContent = `${DATA.book} ${DATA.chapter}` + (DATA.title ? ` · ${DATA.title}` : "");

  $("go").addEventListener("click", async () => {
    $("gateMsg").textContent = "";
    if (!window.showDirectoryPicker) { $("gateMsg").textContent = "This browser cannot save files. Please open the page in Microsoft Edge."; return; }
    try {
      const note = await verify();
      $("gate").hidden = true;
      ready = true;
      render();
      $("text").classList.remove("locked");
      status(note, note ? "ok" : "");
      refreshBar();
    } catch (e) {
      if (e && e.name === "AbortError") { $("gateMsg").textContent = "No folder chosen."; return; }
      $("gate").hidden = true;
      status(e.message || String(e), "err");
    }
  });

  render();
  refreshBar();

  // read-only preview (no file access, no Save): open the page as  NN.html#preview
  if (location.hash === "#preview") {
    $("gate").hidden = true;
    ready = true;
    $("text").classList.remove("locked");
    status("Preview only – nothing can be saved from this view.", "err");
    $("save").style.display = "none";
  }
})();
