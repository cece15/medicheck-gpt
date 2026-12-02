import fs from 'fs';
import { GPT, relex, fullyCorrect, demoChecks } from '../docs/medicheck.js';
const A = 'docs/assets/', R = 'web/ref/';
const load = n => new GPT(JSON.parse(fs.readFileSync(A + n + '.json')), fs.readFileSync(A + n + '.bin').buffer.slice(0));
const models = { record_model: load('record_model'), explainer: load('explainer') };
const data = JSON.parse(fs.readFileSync(A + 'data.json'));
const what = process.argv[2];

if (what === 'logits') {
  let worst = 0, argmaxSame = 0, n = 0;
  for (const c of JSON.parse(fs.readFileSync(R + 'logits.json'))) {
    const js = models[c.model].forwardAll(c.ids);
    js.forEach((row, t) => {
      let a = 0, b = 0;
      row.forEach((v, i) => { worst = Math.max(worst, Math.abs(v - c.logits[t][i]));
        if (v > row[a]) a = i; if (c.logits[t][i] > c.logits[t][b]) b = i; });
      argmaxSame += a === b; n++;
    });
  }
  console.log(`logits: ${n} positions, largest difference ${worst.toExponential(2)}, same top character ${argmaxSame}/${n}`);
}

if (what === 'checks') {
  const sn = data.state_names, cw = new Set(data.cond_words);
  let relexSame = 0, fcSame = 0, demoSame = 0, n = 0; const diffs = [];
  for (const s of JSON.parse(fs.readFileSync(R + 'sentences.json'))) {
    const rel = relex(s.record, s.raw).trim();
    const fc = rel ? fullyCorrect(s.record, rel, sn) : fullyCorrect(s.record, '', sn);
    const dm = rel ? demoChecks(s.record, rel, cw) : false;
    relexSame += rel === s.relexed; fcSame += fc === s.fully_correct; demoSame += dm === s.demo; n++;
    if (rel !== s.relexed || fc !== s.fully_correct || dm !== s.demo) diffs.push({ py: s, js: { rel, fc, dm } });
  }
  console.log(`checks: ${n} sentences; relex identical ${relexSame}/${n}, full check same verdict ${fcSame}/${n}, demo check same verdict ${demoSame}/${n}`);
  diffs.slice(0, 5).forEach(d => console.log(JSON.stringify(d)));
}

if (what === 'surprise') {
  const part = +process.argv[3], parts = +process.argv[4];
  const ref = JSON.parse(fs.readFileSync(R + 'surprise.json'));
  let worst = 0, same = 0, pairs = 0, flips = [];
  data.records.forEach((row, i) => {
    if (i % parts !== part) return;
    const real = models.record_model.surprise(row.record);
    worst = Math.max(worst, Math.abs(real - ref[row.record]));
    for (const p of Object.values(row.plants)) {
      if (!p) continue;
      const bad = models.record_model.surprise(p.record);
      worst = Math.max(worst, Math.abs(bad - ref[p.record]));
      const js = bad > real, py = ref[p.record] > ref[row.record];
      same += js === py; pairs++; if (js !== py) flips.push(p.record);
    }
  });
  console.log(`surprise part ${part}: ${pairs} planted pairs, same decision ${same}/${pairs}, largest score difference ${worst.toExponential(2)}`);
  flips.forEach(f => console.log('FLIP', f));
}
