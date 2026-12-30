"""Original soundtrack for the SLM brag video. 120 BPM, A minor (Am F C G), 22 s, every part on one grid from t=0."""
import numpy as np, wave

SR = 44100; DUR = 22.0; BPM = 120; BEAT = 60 / BPM; S16 = BEAT / 4
N = int(SR * DUR); rng = np.random.default_rng(7)
mix = {k: np.zeros(N) for k in ['drums', 'bass', 'pluck', 'pad', 'sfx']}
midi = lambda m: 440 * 2 ** ((m - 69) / 12)

def add(bus, t0, sig, gain=1.0):
    i = int(round(t0 * SR));
    if i >= N: return
    sig = sig[:N - i]; mix[bus][i:i + len(sig)] += sig * gain

def env(n, a=0.005, d=0.3):
    t = np.arange(n) / SR; return np.minimum(1, t / a) * np.exp(-t / d)

def lp(x, cutoff):  # one-pole low-pass
    a = np.exp(-2 * np.pi * cutoff / SR); y = np.zeros_like(x); acc = 0.0
    for i, v in enumerate(x): acc = (1 - a) * v + a * acc; y[i] = acc
    return y

def kick():
    n = int(.35 * SR); t = np.arange(n) / SR
    f = 48 + 90 * np.exp(-t / .03); ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t / .12)

def hat():
    n = int(.06 * SR); x = rng.standard_normal(n); x = x - lp(x, 7000); return x * env(n, .001, .018)

def snare():
    n = int(.22 * SR); t = np.arange(n) / SR; x = rng.standard_normal(n); x = lp(x, 6000) - lp(x, 900)
    return (x * .7 + .3 * np.sin(2 * np.pi * 190 * t)) * env(n, .001, .07)

def pluck(m, d=.28):
    n = int(.6 * SR); t = np.arange(n) / SR; f = midi(m)
    s = sum(np.sin(2 * np.pi * f * k * t) / k ** 1.6 for k in range(1, 6)); return s * env(n, .003, d)

def bass(m, length):
    n = int(length * SR); t = np.arange(n) / SR; f = midi(m)
    s = np.sin(2 * np.pi * f * t) + .25 * np.sin(4 * np.pi * f * t); return s * np.minimum(1, t / .005) * np.exp(-t / .25)

def pad(ms, length):
    n = int(length * SR); t = np.arange(n) / SR; s = np.zeros(n)
    for m in ms:
        for det in (-.08, .08):
            f = midi(m + det); s += np.sign(np.sin(2 * np.pi * f * t)) * .3 + np.sin(2 * np.pi * f * t)
    s = lp(s, 1400); e = np.minimum(1, t / .4) * np.minimum(1, (length - t) / .4); return s * e / len(ms)

CHORDS = [(57, [57, 60, 64]), (53, [53, 57, 60]), (48, [52, 55, 60]), (55, [55, 59, 62])]  # Am F C G (roots, voicing)
BAR = 4 * BEAT; bars = int(np.ceil(DUR / BAR))
for b in range(bars):
    t0 = b * BAR; root, tones = CHORDS[b % 4]
    add('pad', t0, pad([m + 12 for m in tones], BAR + .3), .22)
    arp = [tones[0] + 12, tones[1] + 12, tones[2] + 12, tones[1] + 24]
    for s in range(16):
        t = t0 + s * S16
        if t >= DUR: break
        if 15.5 <= t < 16.75: continue  # comic pause for the punchline
        if s % 2 == 0 or t >= 3: add('pluck', t, pluck(arp[s % 4] + (12 if s in (6, 14) else 0)), .16 if s % 4 else .22)
    if t0 >= 3:
        for k in range(8):
            t = t0 + k * BEAT / 2
            if t >= DUR - .6 or 15.5 <= t < 16.75: continue
            add('bass', t, bass(root - 12 if k % 4 != 3 else root - 5, BEAT / 2), .32)
for k in range(int(DUR / BEAT)):
    t = k * BEAT
    if t >= DUR - 1 or 15.5 <= t < 16.75: continue
    if t >= 3 or k % 2 == 0: add('drums', t, kick(), .55 if t >= 3 else .35)
    if t >= 3:
        add('drums', t + BEAT / 2, hat(), .16); add('drums', t + BEAT / 4 * 3, hat(), .07)
        if k % 2 == 1: add('drums', t, snare(), .18)

# SFX on the 16th grid, in key (A minor pentatonic)
PENTA = [69, 72, 74, 76, 79, 81, 84]
def tick():
    n = int(.025 * SR); x = rng.standard_normal(n); x = lp(x, 5000) - lp(x, 1500); return x * env(n, .0005, .006)
def blip(m):
    n = int(.12 * SR); t = np.arange(n) / SR; return np.sin(2 * np.pi * midi(m) * t) * env(n, .002, .035)
def grid(a, b):
    k = int(np.ceil(a / S16)); out = []
    while k * S16 < b: out.append(k * S16); k += 1
    return out
for a, b in [(0.0, .85), (15.65, 16.05)]:
    for t in grid(a, b): add('sfx', t, tick(), .22)
for j, t in enumerate(grid(.95, 2.35) + grid(16.15, 16.95)):
    add('sfx', t, blip(PENTA[(j * 3) % len(PENTA)]), .06)
def swell(length=.5):
    n = int(length * SR); t = np.arange(n) / SR; x = rng.standard_normal(n); x = lp(x, 2500); return x * (t / length) ** 2.5
for c in [3, 7, 10.5, 19.5]: add('sfx', c - .5, swell(), .10)
for m in [57, 64, 69, 76]: add('sfx', 19.5, pluck(m, 1.2), .12)  # outro chord bloom on A
add('sfx', 16.75, pluck(45, .6), .25)  # drop back in after the pause

# simple room reverb on music + sfx, so everything shares one space
ir_n = int(1.2 * SR); ir = rng.standard_normal(ir_n) * np.exp(-np.arange(ir_n) / SR / .35); ir[0] = 0
def reverb(x, wet):
    L = len(x) + ir_n; F = 1 << (L - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, F) * np.fft.rfft(ir, F), F)[:len(x)]; return x + wet * y / np.max(np.abs(ir)) * .02
gains = {'drums': 1.0, 'bass': 1.0, 'pluck': 1.0, 'pad': 1.0, 'sfx': .9}
wets = {'drums': .15, 'bass': 0, 'pluck': .5, 'pad': .4, 'sfx': .6}
out = sum(reverb(mix[k], wets[k]) * gains[k] for k in mix)
t = np.arange(N) / SR
out *= np.minimum(1, t / .02) * np.clip((DUR - t) / 1.0, 0, 1) ** 1.5  # fade out over the last second
out = np.tanh(out * 1.2) / 1.2; out /= np.max(np.abs(out)) / .9
st = np.stack([out, out], 1)
with wave.open('music.wav', 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st * 32767).astype(np.int16).tobytes())
print('ok', N / SR)
