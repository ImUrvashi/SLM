# Brag plan: SLM

## Rubric
- **What is it:** a ~30M-parameter GPT-style language model written from scratch in PyTorch and pre-trained on the GPT-4 subset of TinyStories, all in one notebook.
- **Who it's for:** people learning how LLMs work who want to see every piece, from data and tokens through attention and training to generated text.
- **What sets it apart:** nothing is borrowed. LayerNorm, causal attention, MLP and the GPT block are all hand-written, and it trains in 18 minutes on one GPU.
- **Most impressive claim:** validation loss falls from 10.79 to 2.95 in 25,000 steps (22m 9s on one RTX A6000). These are the notebook's own logged numbers.
- **Funniest claim:** the model's own output. Prompted with "2+2 is ?", it writes ", both a rainbow from the hill and Kreplace byhad him!" It has learned stories, not arithmetic.
- **Visual hook:** a notebook cell types a prompt, and the model writes a bedtime story token by token.
- **Real UI/flow:** notebook cells (prompt, then `model.generate`, then output), the real training log lines, the real loss values, the real config.
- **Tone:** `default`, which is playful, clean and honest. The jokes come from the model's charming nonsense.
- **Share caption:** see share-copy.txt.

## Source and data handling
All numbers and text come from the notebook outputs of the 25,000-iteration run of 2026-12-30, extracted by `work/build.py` (run it again after any new training run to refresh both videos and the share copy).

## Format
Landscape 1920×1080, 30 fps, 22 s (660 frames). Two versions with the same timeline: **dark** (`brag-dark.mp4`) and **light** (`brag-light.mp4`).

## Visual identity
- The project has no brand, so the look comes from the notebook itself: its green progress bar `#4CAF50` (train, accent) and red validation line (shown as a softer coral).
- Dark: bg `#0e1116`, surface `#161b22`, text `#e6edf3`, muted `#8b949e`, accent `#4CAF50`, val `#ff7b72`.
- Light: bg `#f6f5f1`, surface `#ffffff`, text `#1b1f24`, muted `#59636e`, accent `#2e8b3a`, val `#d1453b`.
- Type: Inter (headings and body), DejaVu Sans Mono (code and logs).

## Music
Original synthesized track at 120 BPM (beat = 0.5 s, bar = 2 s) in A minor: Am, F, C, G. Soft kick, hats, round bass and a plucked arpeggio. Typing ticks and the token "blips" are tuned to the key and sit on a 16th grid. A soft swell lands on each scene cut. Every cut falls on a beat.

## Storyboard (durations sum to 22 s)

### 1. Hook: the model talks (0–3 s)
A notebook cell types `"Once upon a time there was a pumpkin."`, then output streams in word by word: *"B Kris was a kind lady who's room. She was so curious. She wasLet me drink with it and each baby!"* Kicker: **"A GPT I built from scratch."** The cell has the VS Code notebook look in the current theme.

### 2. Reveal: what it is (3–7 s)
Title **SLM**, subtitle **"A small language model, from scratch in PyTorch."** An architecture strip builds left to right on beats: Tokens (GPT-2 BPE), then **6 × Block** [LayerNorm, Causal attention, MLP], then Next token. Chips settle: `~30M params · 6 layers · 6 heads · 384-dim · 128 context`.

### 3. Highlight: feed it stories (7–10.5 s)
Heading **"Feed it 2.7M tiny stories."** A counter rolls to **2,712,634** training stories (GPT-4-written TinyStories), with 10K val / 10K test chips. Story snippets drift behind it as texture.

### 4. Highlight: watch it learn (10.5–15.5 s)
Heading **"Watch the loss fall."** The real loss curve draws across the 50 logged evals. A step counter runs to 25,000 and the val loss readout runs from 10.79 to 2.95. Below it: **"22m 9s on one RTX A6000"**; the chart is labelled **"val 10.79 → 2.95 · train ≈ val"**. Chips: bf16 · AdamW · warmup + cosine.

### 5. Punchline: honest results (15.5–19.5 s)
A cell types `"2+2 is ?"` and the model answers: *", both a rainbow from the hill and Kreplace byhad him!"* Caption: **"Stories: learning. Math: not yet."**

### 6. Outro (19.5–22 s)
**SLM**: "A GPT from scratch on TinyStories." Pipeline line: Data → Tokens → Model → Training → Text. The repo URL sits underneath. It ends on the settled lockup, never on black.

## Transitions
Each scene leaves first (fade and lift over 0.25 s), then the next one enters. There are no crossfades between busy layouts.
