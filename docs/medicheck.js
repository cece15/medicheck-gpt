// MediCheck-GPT in the browser: the same GPT as src/model.py (PyTorch), rewritten as plain JavaScript,
// plus the same checks as src/teacher.py, src/metrics.py and the demo. Validated against PyTorch.

// ---------- the model ----------
export class GPT {
  constructor(meta, buffer) {
    this.cfg = meta.config;
    this.stoi = meta.stoi;
    this.itos = {};
    for (const [c, i] of Object.entries(meta.stoi)) this.itos[i] = c;
    this.delex = meta.delex;
    const all = new Float32Array(buffer);
    this.w = {};
    for (const [k, t] of Object.entries(meta.tensors)) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      this.w[k] = all.subarray(t.offset, t.offset + n);
    }
    this.C = this.cfg.n_embd; this.H = this.cfg.n_head; this.L = this.cfg.n_layer;
    this.hs = this.C / this.H; this.V = this.cfg.vocab_size; this.ctx = this.cfg.context_size;
  }

  encode(s) { const out = []; for (const ch of s) if (ch in this.stoi) out.push(this.stoi[ch]); return out; }
  decode(ids) { return ids.map(i => this.itos[i]).join(''); }

  // Run a whole sequence (length <= ctx) and return logits for every position, using a key/value cache.
  // Causal attention means position t only sees 0..t, so this equals PyTorch's full forward pass.
  forwardAll(ids) {
    const st = this.newState();
    const out = [];
    for (let t = 0; t < ids.length; t++) out.push(this.step(st, ids[t]));
    return out;
  }

  newState() {
    const n = this.ctx * this.C;
    return { t: 0, K: Array.from({ length: this.L }, () => new Float32Array(n)),
             V: Array.from({ length: this.L }, () => new Float32Array(n)) };
  }

  // One new character at position st.t; returns its logits (Float64Array of vocab size).
  step(st, id) {
    const { C, H, hs, L, V } = this, w = this.w, t = st.t;
    let x = new Float64Array(C);
    for (let i = 0; i < C; i++) x[i] = w.wte[id * C + i] + w.wpe[t * C + i];
    const scale = Math.pow(hs, -0.5);
    for (let l = 0; l < L; l++) {
      const h = layerNorm(x, w[`l${l}.ln1.w`], w[`l${l}.ln1.b`]);
      const q = matvec(w[`l${l}.query`], h, C, C), k = matvec(w[`l${l}.key`], h, C, C), v = matvec(w[`l${l}.value`], h, C, C);
      const Kc = st.K[l], Vc = st.V[l];
      for (let i = 0; i < C; i++) { Kc[t * C + i] = k[i]; Vc[t * C + i] = v[i]; }
      const att = new Float64Array(C);
      for (let hd = 0; hd < H; hd++) {
        const o = hd * hs, s = new Float64Array(t + 1);
        let mx = -Infinity;
        for (let j = 0; j <= t; j++) {
          let d = 0;
          for (let i = 0; i < hs; i++) d += q[o + i] * Kc[j * C + o + i];
          s[j] = d * scale; if (s[j] > mx) mx = s[j];
        }
        let sum = 0;
        for (let j = 0; j <= t; j++) { s[j] = Math.exp(s[j] - mx); sum += s[j]; }
        for (let j = 0; j <= t; j++) {
          const p = s[j] / sum;
          for (let i = 0; i < hs; i++) att[o + i] += p * Vc[j * C + o + i];
        }
      }
      const pr = matvec(w[`l${l}.proj.w`], att, C, C, w[`l${l}.proj.b`]);
      for (let i = 0; i < C; i++) x[i] += pr[i];
      const h2 = layerNorm(x, w[`l${l}.ln2.w`], w[`l${l}.ln2.b`]);
      const f1 = matvec(w[`l${l}.fc1.w`], h2, 4 * C, C, w[`l${l}.fc1.b`]);
      for (let i = 0; i < f1.length; i++) if (f1[i] < 0) f1[i] = 0;          // ReLU
      const f2 = matvec(w[`l${l}.fc2.w`], f1, C, 4 * C, w[`l${l}.fc2.b`]);
      for (let i = 0; i < C; i++) x[i] += f2[i];
    }
    st.t++;
    return matvec(w['head.w'], layerNorm(x, w['lnf.w'], w['lnf.b']), V, C, w['head.b']);
  }

  // Same as src/generate.py complete(): feed '\n' + prompt, sample until a newline or max_new characters.
  // When the text outgrows the window, it slides like PyTorch's idx[:, -context_size:].
  complete(prompt, maxNew, temperature, rand = Math.random) {
    let ids = this.encode('\n' + prompt);
    const nl = this.stoi['\n'];
    let st = null, logits = null;
    for (let n = 0; n < maxNew; n++) {
      if (ids.length <= this.ctx) {
        if (!st) { st = this.newState(); for (const id of ids) logits = this.step(st, id); }
      } else {                                                        // window slid: positions restart, recompute
        st = null; const win = ids.slice(-this.ctx); const s2 = this.newState();
        for (const id of win) logits = this.step(s2, id);
      }
      const nxt = sample(logits, temperature, rand);
      if (nxt === nl) break;
      ids.push(nxt);
      if (st && ids.length <= this.ctx) logits = this.step(st, nxt);
    }
    return this.decode(ids).replace(/^\n+/, '');
  }

  // Same as src/metrics.py char_surprise(...).mean(): average surprise per character of '\n' + record + '\n'.
  surprise(record) {
    let ids = this.encode('\n' + record + '\n');
    ids = ids.slice(0, this.ctx + 1);
    const st = this.newState();
    let total = 0;
    for (let t = 0; t < ids.length - 1; t++) {
      const lg = this.step(st, ids[t]);
      let mx = -Infinity; for (const v of lg) if (v > mx) mx = v;
      let s = 0; for (const v of lg) s += Math.exp(v - mx);
      total += Math.log(s) + mx - lg[ids[t + 1]];
    }
    return total / (ids.length - 1);
  }
}

function layerNorm(x, g, b) {
  const n = x.length; let m = 0; for (let i = 0; i < n; i++) m += x[i]; m /= n;
  let v = 0; for (let i = 0; i < n; i++) v += (x[i] - m) ** 2; v /= n;
  const r = 1 / Math.sqrt(v + 1e-5), out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = (x[i] - m) * r * g[i] + b[i];
  return out;
}

function matvec(W, x, rows, cols, bias) {          // PyTorch Linear: y = W x + b, W is (rows, cols)
  const y = new Float64Array(rows);
  for (let r = 0; r < rows; r++) {
    let s = bias ? bias[r] : 0; const o = r * cols;
    for (let c = 0; c < cols; c++) s += W[o + c] * x[c];
    y[r] = s;
  }
  return y;
}

function sample(logits, temperature, rand) {
  let mx = -Infinity; for (const v of logits) if (v / temperature > mx) mx = v / temperature;
  const p = new Float64Array(logits.length); let sum = 0;
  for (let i = 0; i < logits.length; i++) { p[i] = Math.exp(logits[i] / temperature - mx); sum += p[i]; }
  let r = rand() * sum;
  for (let i = 0; i < p.length; i++) { r -= p[i]; if (r <= 0) return i; }
  return p.length - 1;
}

// ---------- records and checks (ports of src/data.py, src/teacher.py, src/metrics.py, the demo) ----------
const RECORD_RE = /^(?<name>.+) in (?<city>.+), (?<state>[A-Z]{2}) billed DRG (?<drg>\d{3}) \((?<desc>.+)\) for (?<n>\d+) discharges: covered charges \$(?<c>\d+), total payment \$(?<t>\d+), Medicare payment \$(?<m>\d+)\.$/;

export function parse(record) {
  const hit = RECORD_RE.exec(record.trim());
  return hit ? { ...hit.groups } : null;
}

// Python's round(): halves go to the even number
function pyRound(x) {
  const f = Math.floor(x), d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}
const comma = n => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');   // Python f'{n:,}' for whole numbers

function values(f) {
  const c = +f.c, t = +f.t, m = +f.m;
  return [['{BILL}', `$${comma(c)}`], ['{TOTAL}', `$${comma(t)}`], ['{MEDICARE}', `$${comma(m)}`],
          ['{SHARE}', t ? `${pyRound(100 * m / t)}%` : null], ['{HOSPITAL}', f.name], ['{CITY}', f.city],
          ['{CONDITION}', f.desc.toLowerCase()]];
}

export function relex(record, sentence) {
  const f = parse(record);
  if (!f) return sentence;
  for (const [slot, value] of [...values(f), ['{PATIENTS}', f.n], ['{STATE}', f.state]])
    sentence = sentence.split(slot).join(value || '');
  return sentence;
}

function facts(f) {
  const c = +f.c, t = +f.t, m = +f.m;
  return {
    hospital: f.name, place: `${f.city}, ${f.state}`, condition: f.desc.toLowerCase(),
    patients: `${f.n} Medicare patients`, billed: `billed $${comma(c)} on average`,
    paid_total: `was paid $${comma(t)} in total`, medicare_paid: `Medicare paid $${comma(m)}`,
    medicare_share: t ? `${pyRound(100 * m / t)}% of the payment came from Medicare` : '',
  };
}

function numbersIn(text) {
  const out = new Set();
  for (const n of text.match(/\d[\d,]*(?:\.\d+)?/g) || []) out.add(parseFloat(n.replace(/,/g, '')));
  return out;
}
const maxOf = s => Math.max(...s);

const ROLE_WORDS = [['billed', ['bill', 'charge']], ['paid_total', ['total', 'paid', 'payment']],
                    ['medicare_paid', ['medicare']], ['medicare_share', ['medicare', 'payment']]];

function wrongLabel(sentence, fx) {
  const words = sentence.toLowerCase().match(/[\p{L}\p{N}_$%,.']+/gu) || [];
  for (const [key, keep] of ROLE_WORDS) {
    if (!fx[key]) continue;
    const value = maxOf(numbersIn(fx[key]));
    for (let i = 0; i < words.length; i++) {
      const w = words[i], nw = numbersIn(w);
      if (nw.size && maxOf(nw) === value) {
        const win = words.slice(Math.max(0, i - 8), i + 4).join(' ');
        if (!keep.some(k => win.includes(k))) return true;
        const after = words.slice(i + 1, i + 3).join(' ');
        if (key !== 'billed' && ['bill', 'charge'].some(k => after.includes(k))) return true;
        if (key === 'billed' && after.includes('medicare')) return true;
        if (key === 'medicare_share' && ['charge', 'bill'].some(k => words.slice(i + 1, i + 5).join(' ').includes(k))) return true;
        if (key === 'paid_total' && value !== maxOf(numbersIn(fx.medicare_paid)) &&
            words.slice(i, i + 3).join(' ').includes(`${w} from medicare`)) return true;
      }
    }
  }
  return false;
}

function teacherCheck(sentence, fx) {
  const allowed = numbersIn(Object.values(fx).map(String).join(' '));
  for (const n of numbersIn(sentence)) if (!allowed.has(n)) return 'invented_number';
  if (wrongLabel(sentence, fx)) return 'wrong_label';
  if (sentence.includes('\n') || sentence.includes(' || ')) return 'format';
  const trimmed = sentence.trim();
  if ((trimmed ? trimmed.split(/\s+/).length : 0) > 50) return 'too_long';
  return null;
}

// src/metrics.py student_checks for one sentence: fully correct = numbers, place, condition, state
export function fullyCorrect(record, pred, stateNames) {
  const f = parse(record);
  const numbers = teacherCheck(pred, facts(f)) === null;
  const lp = pred.toLowerCase();
  const place = lp.includes(f.name.toLowerCase()) || lp.includes(f.city.toLowerCase());
  const condition = lp.includes(f.desc.toLowerCase());
  const named = new Set([...pred.matchAll(/, ([A-Z]{2})\b/g)].map(m => m[1]));
  for (const [k, v] of Object.entries(stateNames)) if (pred.includes(v)) named.add(k);
  const state = [...named].every(s => s === f.state);
  return numbers && place && condition && state;
}

// the demo's two stricter checks: the full hospital name, and no words from another condition
export function demoChecks(record, sentence, condWords) {
  const f = parse(record), s = sentence.toLowerCase();
  if (!s.includes(f.name.toLowerCase())) return false;
  const rest = s.split(f.desc.toLowerCase()).join(' ').split(f.name.toLowerCase()).join(' ').split(f.city.toLowerCase()).join(' ');
  for (const wd of rest.match(/[a-z]+/g) || []) if (condWords.has(wd)) return false;
  return true;
}

export function oneSentence(model, record, temperature, rand) {
  const prompt = record + ' || ';
  const words = model.complete(prompt, 400, temperature, rand).slice(prompt.length);
  return (model.delex ? relex(record, words) : words).trim();
}
