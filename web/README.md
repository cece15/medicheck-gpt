# The browser demo

`docs/` is a static page that runs both models in the visitor's browser: the record model (846,285 parameters) and the explainer (version 4, 889,042 parameters). `docs/medicheck.js` is the GPT from `src/model.py` rewritten in plain JavaScript, plus the checks from `src/teacher.py`, `src/metrics.py` and `demo_app.py`. Nothing is sent to a server.

## How it was built

`python web/export.py` writes the weights (float32, every parameter exported once), the 762 unseen test records, the planted errors and the rule results to `docs/assets/`. The planted errors and rules come from the same Python functions the evaluation uses (`src/flag.py`); the model work (writing sentences, scoring surprise) runs live in JavaScript.

## How it was validated, 1 December 2026

`python web/reference.py` saves PyTorch's outputs; the JavaScript copy must match them.

| Test | Result |
|---|---|
| Logits, both models, 1,183 positions | largest difference 1.4e-5; same most likely character at every position |
| Check tab: real vs planted record, every record and every error type | same decision in 3,048 of 3,048 pairs; largest surprise difference 4.4e-7 |
| Checks on 308 sentences (300 sampled at temperatures 0.5, 0.8 and 1.0, plus 8 written to fail) | relex identical 308/308; full check same verdict 308/308; demo check same verdict 308/308 |
| Explainer writing in JavaScript, 40 unseen records, temperature 0.5 | 40/40 passed within five tries (31 on the first); Python's checks agree on all 40 |

Re-run: `python web/reference.py`, then `node web/validate.mjs logits`, `node web/validate.mjs checks`, `node web/validate.mjs surprise 0 1` (about 14 minutes on one core), `node web/gen_test.mjs 40` and `python web/crosscheck.py`.

The demo holds each sentence to two checks stricter than the evaluation's: it must name the full hospital, and it must not carry words from another condition. Both problems were found by reading sentences that passed the evaluation's checks.
