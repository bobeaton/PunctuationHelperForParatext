// Tests of the helper page logic (app.js) on built pages:  node helper_test.js <pages folder> <book.sfm>
const fs = require("fs"), path = require("path");
const [dir, sfmPath] = process.argv.slice(2);
const app = require(path.resolve(dir, "app.js"));
const sfm = fs.readFileSync(sfmPath, "utf8");
let fails = 0, n = 0;
const ok = (c, msg) => { if (!c) { fails++; console.log("FAIL", msg); } };
for (const f of fs.readdirSync(dir).filter(f => /^\d+\.html$/.test(f))) {
  const html = fs.readFileSync(path.join(dir, f), "utf8");
  const D = JSON.parse(html.match(/const DATA = (.*);<\/script>/)[1].split("<\\/").join("</"));
  app.configure(D);
  app.addWordStarts(D);
  const J = D.junctions, ch = D.chapter;
  const sp = app.chapterSpan(sfm, ch);
  ok(sp && sfm.slice(...sp) === D.raw, `${ch}: chapterSpan finds the page's text`);
  ok(app.applyAll(D.raw, J, {}) === D.raw, `${ch}: no decisions -> unchanged`);
  // random decisions, quotes; then every verse edited with its own text -> nothing changes
  const st = {}, qs = {};
  J.forEach((j, i) => { if (i % 3 === 0) st[i] = { k: "c", m: ["", ",", "?"][i % 3 === 0 ? (i / 3) % 3 : 0] }; if (i % 7 === 0) qs[i] = { b: 1 }; });
  const full = app.applyAll(D.raw, J, st, qs);
  const strip = t => t.replace(/[,।॥!?.;:“”]/g, "").replace(/\s+/g, " ");
  ok(strip(full) === strip(D.raw), `${ch}: only punctuation and quotes change`);
  const m = { raw: D.raw, junctions: J, pieces: D.pieces };
  for (const v of [...new Set(J.map(j => j.v))]) {
    const r = app.editVerse(m, st, qs, v, app.verseText(m, st, qs, v));
    ok(app.applyAll(r.model.raw, r.model.junctions, r.state, r.quotes) === full, `${ch}:${v} identity edit`);
  }
  // a real edit: change the first word of the first verse
  const v1 = J[0].v, t1 = app.verseText(m, st, qs, v1);
  const r = app.editVerse(m, st, qs, v1, "Changed " + t1);
  ok(app.verseText(r.model, r.state, r.quotes, v1) === "Changed " + t1, `${ch}: edited verse text`);
  ok(r.model.pieces.filter(p => p.e).length === 1, `${ch}: one word marked as edited`);
  n++;
}
console.log(`${n} pages, ${fails} failures`);
process.exit(fails ? 1 : 0);
