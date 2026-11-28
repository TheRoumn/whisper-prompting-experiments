"""Writes images/wer.svg from the committed result files. Run from the repository root."""
import json
import os

def load(name):
    with open(f'experiments/results/{name}_results.json') as f:
        return json.load(f)

models = {r['model']: r['wer'] for r in load('Experiment_base_run_comparison')['results']}
baseline = models['large-v1']
e1, e2, e3 = (load(f'Experiment_{i}_large-v1')['corpus_wer'] for i in (1, 2, 3))

def change(value):
    percent = round((value / baseline - 1) * 100)
    return f'{abs(percent)}% {"worse" if percent > 0 else "better"}'

experiments = [
    ('Baseline: no prompt', baseline, 'baseline', ''),
    ('Experiment 1: vocabulary', e1, 'prompt', change(e1)),
    ('Experiment 2: template', e2, 'prompt', change(e2)),
    ('Experiment 3: oracle', e3, 'oracle', change(e3)),
]
comparison = [(m, w, 'baseline' if m == 'large-v1' else 'other', '') for m, w in models.items()]

WIDTH, X0, SCALE, BAR, ROW, RADIUS = 760, 220, 1100, 18, 28, 4
out = []

def text(x, y, content, css='label', anchor='start'):
    out.append(f'<text x="{x}" y="{y}" class="{css}" text-anchor="{anchor}">{content}</text>')

def panel(y, heading, rows):
    text(24, y, heading, 'heading')
    top = y + 14
    for i, (name, wer, kind, note) in enumerate(rows):
        bar_y = top + i * ROW + (ROW - BAR) / 2
        w = wer * SCALE
        text(X0 - 10, bar_y + 13, name, 'label', 'end')
        out.append(f'<path class="{kind}" d="M{X0} {bar_y}h{w - RADIUS:.1f}a{RADIUS} {RADIUS} 0 0 1 {RADIUS} {RADIUS}'
                   f'v{BAR - 2 * RADIUS}a{RADIUS} {RADIUS} 0 0 1 -{RADIUS} {RADIUS}H{X0}z"/>')
        extra = f'<tspan class="note" dx="10">{note}</tspan>' if note else ''
        text(f'{X0 + w + 8:.1f}', bar_y + 13, f'{wer:.3f}{extra}', 'value')
    bottom = top + len(rows) * ROW
    out.append(f'<line class="axis" x1="{X0 - 0.5}" y1="{top}" x2="{X0 - 0.5}" y2="{bottom}"/>')
    return bottom

text(24, 34, 'Word Error Rate on 500 clips of synthetic code dictation', 'title')
text(24, 56, 'Lower is better', 'note')
x = 24
for kind, name, step in (('baseline', 'Baseline', 100), ('prompt', 'With prompt', 120),
                         ('oracle', 'Oracle, reference only', 180), ('other', 'Other models', 0)):
    out.append(f'<rect class="{kind}" x="{x}" y="72" width="12" height="12" rx="3"/>')
    text(x + 18, 82.5, name, 'note')
    x += step

end = panel(118, 'Prompting experiments with large-v1', experiments)
end = panel(end + 36, 'Models without a prompt', comparison)
height = end + 20

style = '''
  text { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: 13px; }
  .title { font-size: 17px; font-weight: 600; }
  .heading { font-size: 14px; font-weight: 600; }
  .surface { fill: #ffffff; stroke: #e7e7e7; }
  .title, .heading, .label, .value { fill: #191919; }
  .note { fill: #666666; }
  .baseline { fill: #666666; }
  .prompt { fill: #257de0; }
  .oracle { fill: #84b9f3; }
  .other { fill: #c2c2c2; }
  .axis { stroke: #c2c2c2; stroke-width: 1; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #191919; stroke: #303030; }
    .title, .heading, .label, .value { fill: #efefef; }
    .note { fill: #9c9c9c; }
    .baseline { fill: #9c9c9c; }
    .prompt { fill: #338ced; }
    .oracle { fill: #1757ac; }
    .other { fill: #525252; }
    .axis { stroke: #474747; }
  }'''

description = '; '.join(f'{n} {w:.3f}' for n, w, _, _ in experiments) + '. Models without a prompt: ' + \
    ', '.join(f'{n} {w:.3f}' for n, w, _, _ in comparison) + '.'
svg = '\n'.join([
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="t d">',
    '<title id="t">Word Error Rate by experiment and by Whisper model, lower is better</title>',
    f'<desc id="d">{description}</desc>',
    f'<style>{style}\n</style>',
    f'<rect class="surface" x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="8"/>',
    *out, '</svg>', ''])
os.makedirs('images', exist_ok=True)
with open('images/wer.svg', 'w') as f:
    f.write(svg)
print(WIDTH, height, description)
