"""Reference outputs from PyTorch, for validating the JavaScript copy. Run from the repo root, with checkpoints/ and data/processed/ in place (see the README)."""
import json, random, sys, re
sys.path.insert(0, '.')
import torch
import demo_app as app
from src import data as D
from src.metrics import char_surprise, student_checks
from src.generate import complete
OUT = 'web/ref'
import os; os.makedirs(OUT, exist_ok=True)
data = json.load(open('docs/assets/data.json'))

# 1. logits on whole sequences (both models)
rng = random.Random(5)
logit_cases = []
for model, tok, name in [(app.rec_model, app.rec_tok, 'record_model'), (app.exp_model, app.exp_tok, 'explainer')]:
    for r in rng.sample([x['record'] for x in data['records']], 3):
        text = '\n' + r + (' || ' if name == 'explainer' else '\n')
        ids = tok.encode(text)
        with torch.no_grad():
            lg = model(torch.tensor([ids]))[0][0]
        logit_cases.append({'model': name, 'ids': ids, 'logits': lg.tolist()})
json.dump(logit_cases, open(f'{OUT}/logits.json', 'w'))

# 2. surprise for every real record and every planted version
pairs = []
for row in data['records']:
    pairs.append(row['record'])
    for p in row['plants'].values():
        if p: pairs.append(p['record'])
sur = {}
for i in range(0, len(pairs), 256):
    chunk = pairs[i:i + 256]
    for r, g in zip(chunk, char_surprise(app.rec_model, app.rec_tok, chunk, 'cpu')):
        sur[r] = g.mean().item()
json.dump(sur, open(f'{OUT}/surprise.json', 'w'))

# 3. raw explainer outputs (placeholders) + Python's verdicts after relex
torch.manual_seed(3)
recs = random.Random(9).sample([x['record'] for x in data['records']], 300)
sents = []
for i, r in enumerate(recs):
    temp = (0.5, 0.8, 1.0)[i % 3]
    prompt = r + ' || '
    raw = complete(app.exp_model, app.exp_tok, prompt, 400, temp, None, 'cpu')[len(prompt):]
    sents.append((r, raw))
# hand-made hard cases: wrong state, invented number, mislabelled payment, missing name, leaked condition words
f = D.parse(recs[0])
extra = [recs[0], [
    '{HOSPITAL} in {CITY}, OH treated {PATIENTS} Medicare patients with {CONDITION}, averaging a bill of {BILL} but receiving {TOTAL} in total payments.',
    '{HOSPITAL} in {CITY}, {STATE} treated 999 Medicare patients with {CONDITION}, billing {BILL}.',
    '{HOSPITAL} in {CITY}, {STATE} received {TOTAL} from Medicare for {PATIENTS} patients with {CONDITION}, billing {BILL}.',
    '{CITY}, {STATE}, treated {PATIENTS} Medicare patients with {CONDITION}, averaging a bill of {BILL} but receiving {TOTAL} in total payments.',
    '{HOSPITAL} treated {PATIENTS} Medicare patients with {CONDITION}, metabolism, fluids, averaging a bill of {BILL}.',
    '{HOSPITAL} in {CITY}, {STATE} billed {TOTAL} for {PATIENTS} Medicare patients with {CONDITION}.',
    '{HOSPITAL} in {CITY}, Michigan treated {PATIENTS} Medicare patients with {CONDITION} with {SHARE} of the charges from Medicare.',
    '']]
for s in extra[1]:
    sents.append((extra[0], s))
out = []
for r, raw in sents:
    s = D.relex(r, raw).strip()
    out.append({'record': r, 'raw': raw, 'relexed': s,
                'fully_correct': student_checks([(r, None, s)])['fully_correct'] == 1,
                'demo': app.demo_checks(r, s) if s else False})
json.dump(out, open(f'{OUT}/sentences.json', 'w'))
print('logit cases', len(logit_cases), '| surprise', len(sur), '| sentences', len(out),
      '| python fully correct', sum(o['fully_correct'] for o in out), '| demo', sum(o['fully_correct'] and o['demo'] for o in out))
