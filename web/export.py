"""Export the two checkpoints and the demo data for the browser version (docs/). Run from the repo root, with checkpoints/ and data/processed/ in place (see the README)."""
import json, random, sys, struct
sys.path.insert(0, '.')
import torch
import demo_app as app                       # the Gradio demo: same data, same lists, same checks
from src import data as D
from src.flag import corrupt, rule_hits

OUT = 'docs/assets'


def export(model, ck, name):
    sd = {k: v.float().contiguous() for k, v in model.state_dict().items() if not k.endswith('tril')}
    cfg = ck['config']; H = cfg['n_head']; L = cfg['n_layer']
    tensors = [('wte', sd['token_embedding_table.weight']), ('wpe', sd['position_embedding_table.weight'])]
    for l in range(L):
        p = f'blocks.{l}.'
        tensors += [(f'l{l}.ln1.w', sd[p + 'ln1.weight']), (f'l{l}.ln1.b', sd[p + 'ln1.bias'])]
        for part in ('query', 'key', 'value'):        # heads stacked: rows h*hs..(h+1)*hs belong to head h
            tensors.append((f'l{l}.{part}', torch.cat([sd[f'{p}sa.heads.{h}.{part}.weight'] for h in range(H)], 0)))
        tensors += [(f'l{l}.proj.w', sd[p + 'sa.proj.weight']), (f'l{l}.proj.b', sd[p + 'sa.proj.bias']),
                    (f'l{l}.ln2.w', sd[p + 'ln2.weight']), (f'l{l}.ln2.b', sd[p + 'ln2.bias']),
                    (f'l{l}.fc1.w', sd[p + 'ffwd.net.0.weight']), (f'l{l}.fc1.b', sd[p + 'ffwd.net.0.bias']),
                    (f'l{l}.fc2.w', sd[p + 'ffwd.net.2.weight']), (f'l{l}.fc2.b', sd[p + 'ffwd.net.2.bias'])]
    tensors += [('lnf.w', sd['ln_f.weight']), ('lnf.b', sd['ln_f.bias']),
                ('head.w', sd['lm_head.weight']), ('head.b', sd['lm_head.bias'])]
    used = {'token_embedding_table.weight', 'position_embedding_table.weight', 'ln_f.weight', 'ln_f.bias',
            'lm_head.weight', 'lm_head.bias'}
    n_in = sum(v.numel() for v in sd.values()); n_out = sum(t.numel() for _, t in tensors)
    assert n_in == n_out, (n_in, n_out)          # every weight exported exactly once
    meta, off, buf = {}, 0, bytearray()
    for k, t in tensors:
        meta[k] = {'offset': off, 'shape': list(t.shape)}
        buf += t.numpy().astype('<f4').tobytes(); off += t.numel()
    open(f'{OUT}/{name}.bin', 'wb').write(buf)
    json.dump({'config': cfg, 'stoi': ck['stoi'], 'tensors': meta, 'delex': bool(ck.get('delex'))},
              open(f'{OUT}/{name}.json', 'w'))
    print(name, 'params', n_out, 'bytes', len(buf))


rec_ck = torch.load('checkpoints/gpt.pth', map_location='cpu', weights_only=False)
exp_ck = torch.load('checkpoints/explain_v4.pth', map_location='cpu', weights_only=False)
export(app.rec_model, rec_ck, 'record_model')
export(app.exp_model, exp_ck, 'explainer')

# Planted errors and rule results, computed by the same Python code the evaluation used
plants = []
for lab, real in app.LABELS.items():
    row = {'label': lab, 'record': real, 'rules': rule_hits(real, app.LIMIT), 'plants': {}}
    for title, kind in app.PLANTS.items():
        if kind:
            bad = corrupt(real, kind, app.DRG_MAP, app.CITIES, random.Random(0))
            row['plants'][kind] = None if bad is None else {'record': bad, 'rules': rule_hits(bad, app.LIMIT)}
    plants.append(row)
json.dump({'start': app.START, 'plant_titles': app.PLANTS, 'cond_words': sorted(app.COND_WORDS),
           'state_names': D.STATE_NAMES, 'records': plants}, open(f'{OUT}/data.json', 'w'))
print('records', len(plants))
