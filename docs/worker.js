// Runs the models off the page's main thread, so the page never freezes while the GPT writes.
import { GPT, oneSentence, fullyCorrect, demoChecks } from './medicheck.js';

const TRIES = 5;
let rec, exp, data, condWords;

async function loadModel(name) {
  const [meta, bin] = await Promise.all([
    fetch(`assets/${name}.json`).then(r => r.json()),
    fetch(`assets/${name}.bin`).then(r => r.arrayBuffer())]);
  return new GPT(meta, bin);
}

self.onmessage = async ({ data: msg }) => {
  try {
    if (msg.type === 'init') {
      [rec, exp, data] = await Promise.all([loadModel('record_model'), loadModel('explainer'),
                                            fetch('assets/data.json').then(r => r.json())]);
      condWords = new Set(data.cond_words);
      self.postMessage({ type: 'ready', data });
    }
    if (msg.type === 'explain') {
      const record = data.records[msg.index].record;
      let sentence = '';
      for (let i = 1; i <= TRIES; i++) {                   // write, check, retry
        self.postMessage({ type: 'progress', text: `Writing and checking (try ${i} of ${TRIES})...` });
        sentence = oneSentence(exp, record, msg.temperature);
        if (sentence && fullyCorrect(record, sentence, data.state_names) && demoChecks(record, sentence, condWords)) {
          return self.postMessage({ type: 'explained', record, sentence, ok: true, tries: i });
        }
      }
      self.postMessage({ type: 'explained', record, sentence, ok: false, tries: TRIES });
    }
    if (msg.type === 'check') {
      const row = data.records[msg.index];
      if (!msg.kind) {
        return self.postMessage({ type: 'checked', record: row.record, rules: row.rules, real: true });
      }
      const p = row.plants[msg.kind];
      if (!p) return self.postMessage({ type: 'checked', record: row.record, impossible: true });
      const sReal = rec.surprise(row.record), sNew = rec.surprise(p.record);
      self.postMessage({ type: 'checked', record: p.record, rules: p.rules, moreSurprising: sNew > sReal });
    }
  } catch (e) {
    self.postMessage({ type: 'error', text: String(e) });
  }
};
