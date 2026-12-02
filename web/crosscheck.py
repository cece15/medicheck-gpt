import json, sys; sys.path.insert(0, '.')
import demo_app as app
from src.metrics import student_checks
rows = json.load(open('web/ref/js_sentences.json'))
agree = sum((student_checks([(r['record'], None, r['sentence'])])['fully_correct'] == 1 and app.demo_checks(r['record'], r['sentence'])) == r['js_pass'] for r in rows)
print(f'Python re-checks the JS sentences: same verdict {agree}/{len(rows)}')
for r in rows[:6]: print('-', r['sentence'])
