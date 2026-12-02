import fs from 'fs';
import { GPT, oneSentence, fullyCorrect, demoChecks } from '../docs/medicheck.js';
const A = 'docs/assets/';
const exp = new GPT(JSON.parse(fs.readFileSync(A + 'explainer.json')), fs.readFileSync(A + 'explainer.bin').buffer.slice(0));
const data = JSON.parse(fs.readFileSync(A + 'data.json')); const cw = new Set(data.cond_words);
const n = +process.argv[2], out = [];
let seed = 12345; const rand = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
const idx = [...Array(data.records.length).keys()].filter(i => i % Math.floor(data.records.length / n) === 0).slice(0, n);
let first = 0, ok = 0, t0 = Date.now(), times = [];
for (const i of idx) {
  const rec = data.records[i].record; let s = '', pass = false, tries = 0;
  const t = Date.now();
  for (tries = 1; tries <= 5; tries++) {
    s = oneSentence(exp, rec, 0.5, rand);
    if (s && fullyCorrect(rec, s, data.state_names) && demoChecks(rec, s, cw)) { pass = true; break; }
  }
  times.push((Date.now() - t) / 1000);
  ok += pass; first += pass && tries === 1; out.push({ record: rec, sentence: s, js_pass: pass });
}
fs.writeFileSync('web/ref/js_sentences.json', JSON.stringify(out));
console.log(`JS explain: ${ok}/${idx.length} passed (first try ${first}); avg ${(times.reduce((a,b)=>a+b)/times.length).toFixed(1)}s, max ${Math.max(...times).toFixed(1)}s`);
