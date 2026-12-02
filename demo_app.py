"""
MediCheck-GPT demo, for Hugging Face Spaces (or any machine: python app.py).
Two tabs: explain a record (write, check, retry) and check a record (rules plus the model's surprise).
Nothing trains here; it loads the saved checkpoints and runs them on CPU.
"""
import os
import random
import re

import gradio as gr
import torch

from src import data as D
from src.flag import charge_ratio_limit, corrupt, rule_hits, scores
from src.generate import complete, load
from src.metrics import student_checks

CKPT = os.environ.get('MEDICHECK_CKPT', 'checkpoints')
DATA = os.environ.get('MEDICHECK_DATA', 'data/processed')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
TRIES = 5
REPO = 'https://github.com/cece15/medicheck-gpt'

rec_model, rec_tok, _ = load(f'{CKPT}/gpt.pth', DEV)                # the record model (used for surprise)
exp_model, exp_tok, exp_ck = load(f'{CKPT}/explain_v4.pth', DEV)    # the student explainer


def lines(path):
    try:
        return [l for l in open(path).read().split('\n') if D.parse(l)]
    except Exception:
        return []


TRAIN = lines(f'{DATA}/train.txt')
TEST = lines(f'{DATA}/test.txt')
LIMIT = charge_ratio_limit(TRAIN) if TRAIN else float('inf')    # same 99.5% bill-to-payment limit as the flagger
DRG_MAP, CITIES = {}, {}                                         # replacement values come from training data only
for r in TRAIN:
    f = D.parse(r)
    DRG_MAP[f['drg']] = f['desc']
    CITIES.setdefault(f['state'], set()).add(f['city'])
CITIES = {s: sorted(c) for s, c in CITIES.items()}

EXAMPLE = ('Munson Healthcare Grayling Hospital in Grayling, MI billed DRG 177 (RESPIRATORY INFECTIONS AND '
           'INFLAMMATIONS WITH MCC) for 27 discharges: covered charges $37016, total payment $15466, '
           'Medicare payment $14681.')
PICK = TEST or [EXAMPLE]


def label(r):
    f = D.parse(r)
    return f"{f['name']} ({f['city']}, {f['state']}) | DRG {f['drg']} {f['desc'].title()}"


# Words that only belong in a condition name. A sentence that uses one outside its own record's
# condition has leaked part of another condition (seen in testing: "...without mcc, metabolism, fluids").
COMMON = {'with', 'without', 'and', 'or', 'of', 'the', 'a', 'an', 'in', 'for', 'to', 'on', 'other', 'mcc', 'cc',
          'major', 'except', 'medical', 'total', 'care', 'hospital', 'center', 'health', 'patients'}
COND_WORDS = {w for r in TRAIN for w in re.findall(r'[a-z]+', D.parse(r)['desc'].lower())} - COMMON


def demo_checks(rec, sentence):
    """Two checks stricter than the evaluation's, for a public page: the full hospital name, and no leftover condition words."""
    f = D.parse(rec)
    s = sentence.lower()
    if f['name'].lower() not in s:
        return False
    rest = s.replace(f['desc'].lower(), ' ').replace(f['name'].lower(), ' ').replace(f['city'].lower(), ' ')
    return not (set(re.findall(r'[a-z]+', rest)) & COND_WORDS)


LABELS = {label(r): r for r in PICK}
START = label(EXAMPLE) if EXAMPLE in PICK else list(LABELS)[0]

PLANTS = {'Leave it as it is (the real record)': None,
          'Plant: total and Medicare payments swapped': 'payments_swapped',
          'Plant: an extra digit in the bill': 'extra_digit',
          'Plant: the description of a different DRG': 'drg_mismatch',
          'Plant: the hospital moved to another city': 'wrong_city'}


def one_sentence(rec, temperature):
    prompt = rec + ' || '                                        # the || tells the model: now write English
    words = complete(exp_model, exp_tok, prompt, 400, float(temperature), None, DEV)[len(prompt):]
    return (D.relex(rec, words) if exp_ck.get('delex') else words).strip()   # code fills the blanks


def explain(choice, temperature):
    rec = LABELS[choice]
    sentence = ''
    for i in range(1, TRIES + 1):                                # write, check, retry
        sentence = one_sentence(rec, temperature)
        if student_checks([(rec, None, sentence)])['fully_correct'] and demo_checks(rec, sentence):
            note = '✓ hospital, numbers, condition and state all match the record'
            return rec, sentence + '\n\n' + (note if i == 1 else f'{note} (passed on try {i} of {TRIES})')
    return rec, sentence + f'\n\n⚠ none of {TRIES} tries passed every check, so this one should not be published'


def check(choice, plant):
    real = LABELS[choice]
    kind = PLANTS[plant]
    rec = real
    if kind:
        rec = corrupt(real, kind, DRG_MAP, CITIES, random.Random(0))
        if rec is None:
            return real, 'This error cannot be planted in this record (for example, a state with no other city). Try another.'
    hits = rule_hits(rec, LIMIT)
    rules = ('Rules: flagged, ' + '; '.join(hits) + '.') if hits else 'Rules: nothing impossible found.'
    if not kind:
        return rec, rules + '\nThis is the real record from the Medicare file.'
    s_real, s_new = (s['raw'] for s in scores(rec_model, rec_tok, [real, rec], DEV))
    model = ('Model: finds this version MORE surprising than the real record, so it would rank it higher for review.'
             if s_new > s_real else
             'Model: does not find this version more surprising than the real record.')
    return rec, rules + '\n' + model


with gr.Blocks(title='MediCheck-GPT') as demo:
    gr.Markdown('# MediCheck-GPT\n'
                'Medicare publishes a yearly file of what every hospital billed and was paid, averaged over its '
                'patients, so there is no patient information in it. These small character-level GPT models, '
                'trained in PyTorch, read that file. The list holds records from 20 Michigan and Ohio hospitals '
                'the models never saw in training (data year 2024).\n\n'
                '**Explain a record** writes a plain-English sentence, checks every number and name against the '
                'record, and retries if a check fails. **Check a record** plants a realistic error and shows '
                'whether the rules or the model catch it.')
    with gr.Tab('Explain a record'):
        pick = gr.Dropdown(choices=list(LABELS), value=START, label='Hospital and kind of stay', filterable=True)
        t1 = gr.Slider(0.1, 1.0, value=0.5, step=0.1, label='Temperature (lower = safer wording)')
        go = gr.Button('Explain', variant='primary')
        a = gr.Textbox(label='The record (the row from the Medicare file)', lines=3)
        b = gr.Textbox(label='Plain-English explanation', lines=4)
        go.click(explain, [pick, t1], [a, b])
    with gr.Tab('Check a record'):
        pick2 = gr.Dropdown(choices=list(LABELS), value=START, label='Hospital and kind of stay', filterable=True)
        plant = gr.Radio(choices=list(PLANTS), value='Plant: total and Medicare payments swapped', label='What to check')
        go2 = gr.Button('Check', variant='primary')
        c = gr.Textbox(label='The record being checked', lines=3)
        r = gr.Textbox(label='Result', lines=3)
        go2.click(check, [pick2, plant], [c, r])
    gr.Markdown(f'Built by Cynthia Mutua for the Open Avenues Build Fellowship. Code and walkthrough: [{REPO}]({REPO})')

if __name__ == '__main__':
    demo.launch()
