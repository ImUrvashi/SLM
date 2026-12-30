"""Rebuild both brag videos from the notebook's own outputs.

usage (from anywhere):
  .venv/bin/python brag-output/work/build.py              # use the notebook as saved on disk
  .venv/bin/python brag-output/work/build.py --committed  # use the last committed notebook (git HEAD)

Refuses to build if training or the generation cells haven't finished, so the video never shows a half-run.
Writes brag-dark.mp4/.jpg, brag-light.mp4/.jpg and share-copy.txt next to this folder.
"""
import json, re, subprocess, sys, shutil, html
from pathlib import Path

WORK = Path(__file__).resolve().parent
OUT = WORK.parent
PROJECT = OUT.parent
NB = 'notebooks/slm-with-tinystories-gpt4-clean_causal-attention.ipynb'
PY = str(PROJECT / '.venv/bin/python')
FRAMES, FPS, WORKERS, POSTER_FRAME = 660, 30, 6, 450  # poster: settled loss-chart frame at 15.0 s

def text(cell):
    out = []
    for o in cell.get('outputs', []):
        t = o.get('text') or o.get('data', {}).get('text/html') or ''
        out.append(t if isinstance(t, str) else ''.join(t))
    return ''.join(out)

def cell_with(cells, needle):
    hits = [c for c in cells if needle in ''.join(c['source'])]
    if not hits: sys.exit(f'no cell contains {needle!r}')
    return hits[0]

def clip(s, limit):
    """Shorten generated text to fit the cell: end on a sentence if possible, else a word plus an ellipsis."""
    s = ' '.join(s.split())
    if len(s) <= limit: return s
    ends = [m.end() for m in re.finditer(r'[.!?]["”]?(?=\s)', s) if limit * .5 < m.end() <= limit]
    if ends: return s[:ends[-1]].rstrip('"”')  # whole sentences; drop a dangling closing quote
    cut = s[:limit]; return cut[:cut.rfind(' ')] + '…'

def extract(committed):
    raw = subprocess.check_output(['git', 'show', f'HEAD:{NB}'], cwd=PROJECT) if committed else (PROJECT / NB).read_bytes()
    cells = json.loads(raw)['cells']
    train = text(cell_with(cells, 'best_val_loss = float'))
    loss = re.findall(r'Iteration (\d+): train loss ([\d.]+), val loss ([\d.]+)', train)
    done = re.search(r'Done!.*?(\d+) iters in ([\dhms ]+?)\s*\|', train)
    if not done or not loss: sys.exit('training has not finished in this notebook yet (no "Done!" line); run it to the end and save, or pass --committed')
    gpu = re.search(r'Selected training device: \S+ — (?:NVIDIA )?(.+)', text(cells[1]))
    stories = re.search(r'train: Dataset\(\{\s*features: \[\'text\'\],\s*num_rows: (\d+)', text(cell_with(cells, 'print(ds)')))
    gen = {}
    for key, needle in (('1', 'Once upon a time there was a pumpkin.'), ('5', '2+2 is ?')):
        c = cell_with(cells, f'sentence = "{needle}"'); o = text(c).strip()
        if not o.startswith(needle): sys.exit(f'generation cell for {needle!r} has no output yet')
        gen[key] = (needle, o)
    p1, o1 = gen['1']; p5, o5 = gen['5']
    last = loss[-1]
    return {
        'loss': loss, 'time': done.group(2).strip(), 'gpu': gpu.group(1).strip() if gpu else 'GPU',
        'stories': int(stories.group(1)) if stories else 2712634,
        'p1': p1, 'o1': clip(o1, 150), 'k1': len(p1.split()),
        'p5': p5, 'o5': clip(o5, 64), 'k5': len(p5.split()),
        'close': abs(float(last[1]) - float(last[2])) < 0.05,
        'source': 'git HEAD' if committed else 'working copy',
    }

def render(theme):
    frames = WORK / f'frames-{theme}'; shutil.rmtree(frames, ignore_errors=True)
    step = -(-FRAMES // WORKERS); base = 9400 if theme == 'dark' else 9420
    procs = [subprocess.Popen([PY, str(WORK / 'render_frames.py'), theme, str(frames), str(a), str(min(a + step, FRAMES)), str(base + i)])
             for i, a in enumerate(range(0, FRAMES, step))]
    if any(p.wait() for p in procs): sys.exit(f'frame render failed for {theme}')
    assert len(list(frames.glob('f*.png'))) == FRAMES
    ff = ['ffmpeg', '-loglevel', 'error', '-y']
    subprocess.run(ff + ['-i', str(frames / f'f{POSTER_FRAME:05d}.png'), '-q:v', '2', str(OUT / f'brag-{theme}.jpg')], check=True)
    shutil.copy(frames / f'f{POSTER_FRAME:05d}.png', frames / 'f00000.png')  # poster replaces frame 0; duration unchanged
    subprocess.run(ff + ['-framerate', str(FPS), '-i', str(frames / 'f%05d.png'), '-i', str(WORK / 'music-norm.wav'),
                         '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
                         '-movflags', '+faststart', '-shortest', str(OUT / f'brag-{theme}.mp4')], check=True)
    n = subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v', '-show_entries',
                                 'stream=nb_read_frames', '-of', 'csv=p=0', str(OUT / f'brag-{theme}.mp4')]).decode().strip()
    if int(n) != FRAMES: sys.exit(f'brag-{theme}.mp4 has {n} frames, expected {FRAMES}')
    shutil.rmtree(frames)
    print(f'brag-{theme}.mp4: {n} frames OK')

def main():
    d = extract('--committed' in sys.argv)
    (WORK / 'data.json').write_text(json.dumps(d, indent=1, ensure_ascii=False))
    page = (WORK / 'index.html').read_text().replace('__DATA__', json.dumps(d, ensure_ascii=False).replace('</', '<\\/'))
    (WORK / 'page.html').write_text(page)
    v0, v1 = float(d['loss'][0][2]), float(d['loss'][-1][2])
    print(f"source: {d['source']} · val {v0:.2f} → {v1:.2f} · {d['time']} on {d['gpu']} · {len(d['loss'])} evals")
    if '--data-only' in sys.argv: return
    for theme in ('dark', 'light'): render(theme)
    m = re.match(r'(?:(\d+)h )?(\d+)m', d['time']); mins = (int(m.group(1) or 0) * 60 + int(m.group(2))) if m else None
    took = f'in {mins} minutes' if mins else f"in {d['time']}"
    (OUT / 'share-copy.txt').write_text(
        f"I wrote a 30M-parameter GPT from scratch in PyTorch (hand-written attention, LayerNorm and MLP), trained it on "
        f"{d['stories'] / 1e6:.1f}M GPT-4-written TinyStories, and watched validation loss fall from {v0:.2f} to {v1:.2f} {took} on one GPU. "
        f"It now writes bedtime stories about pumpkins. Ask it what 2+2 is and it says \"{d['o5'][len(d['p5']):].strip(' ,;:').rstrip('…')}\". "
        f"Notebook: github.com/ImUrvashi/SLM\n")
    print('share-copy.txt updated')

main()
