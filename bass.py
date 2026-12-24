"""Transcribe a bassline to MIDI, quantised to 16th notes.

Works best on a separated bass stem. Pitch comes from a constant-Q spectrum with harmonic summation
(more robust to distorted or synth bass than pyin), notes are split at onsets and pitch changes, then
snapped to the 1/16 grid.

Example:
  python bass.py bass.wav --bpm 120 --downbeat 0.85 -o bass.mid --chords chords.json
"""
import argparse
import json
import numpy as np
import scipy.signal as sg
import librosa
from common import (timing_args, Timing, load_mono, quantise, drop_before_zero, write_midi,
                    print_bars, note_name, NAMES)

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("audio", help="WAV/FLAC/etc. holding the bass (ideally a bass stem)")
p.add_argument("-o", "--out", default="bass.mid", help="MIDI file to write. Default bass.mid")
timing_args(p)
p.add_argument("--chords", help="optional chords.json from chords.py: reports how much of the bass "
                                "sits on chord tones (a sanity check; use the same timing options)")
p.add_argument("--gate", type=float, default=22,
               help="bass counts as playing when within this many dB of its local loud level. Default 22")
p.add_argument("--quiet", action="store_true", help="don't print the bar-by-bar view")
a = p.parse_args()
tm = Timing(a)

sr, hop = 22050, 128
y = load_mono(a.audio, sr)

# pitch salience: CQT with harmonic summation
FMIN = librosa.note_to_hz("E1"); BPO = 36; NB = BPO * 5
C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=FMIN, n_bins=NB, bins_per_octave=BPO, filter_scale=1.5))
sal = np.zeros_like(C)
for h, w in [(1, 1.0), (2, 0.7), (3, 0.5), (4, 0.35)]:
    sh = int(round(BPO * np.log2(h)))
    sal[:NB - sh] += w * C[sh:]
best = np.argmax(sal[:BPO * 3 + 9], axis=0)          # fundamentals E1 .. about G3
midi = librosa.hz_to_midi(FMIN) + best / (BPO / 12)
ft = tm.to_midi_time(librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop))
rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0][:C.shape[1]]
rdb = 20 * np.log10(rms + 1e-9)
# gate against the local (about 4-bar) loud level, so quiet sections still register
w = int(4 * tm.bar * sr / hop)
loc = np.array([np.percentile(rdb[max(0, i - w):i + w], 90) for i in range(0, len(rdb), 64)])
loc = np.interp(np.arange(len(rdb)), np.arange(0, len(rdb), 64), loc)
voiced = (rdb > loc - a.gate) & (rdb > -60)

# onsets from a low-passed envelope
low = sg.sosfiltfilt(sg.butter(4, 400, "low", fs=sr, output="sos"), y)
oenv = librosa.onset.onset_strength(y=low, sr=sr, hop_length=hop, lag=2, max_size=3)
on_t = set(librosa.onset.onset_detect(onset_envelope=oenv, sr=sr, hop_length=hop, delta=0.2,
                                      wait=int(0.08 * sr / hop)).tolist())

# segment: new note at an onset or a pitch change > 0.6 semitone (after median smoothing)
pm = sg.medfilt(np.where(voiced, midi, 0), 9)
segs, cur = [], None
for i in range(len(pm)):
    v = voiced[i] and pm[i] > 0
    if cur and (not v or abs(pm[i] - np.median(cur["p"][-6:])) > 0.6 or i in on_t):
        if len(cur["p"]) * hop / sr >= 0.06:
            segs.append(cur)
        cur = None
    if v:
        if cur is None:
            cur = {"i0": i, "p": [], "e": []}
        cur["p"].append(pm[i]); cur["e"].append(rdb[i]); cur["i1"] = i
if cur:
    segs.append(cur)

merged = []
for n in sorted(quantise(segs, ft, hop, sr, tm)):
    if merged and n[2] == merged[-1][2] and merged[-1][0] + 1 < n[0] < merged[-1][1]:
        merged[-1][1] = max(merged[-1][1], n[1]); continue    # same pitch, overlapping: one note
    if merged and n[0] < merged[-1][1]:
        merged[-1][1] = n[0]                                    # no overlaps
    if merged and merged[-1][1] <= merged[-1][0]:
        merged.pop()
    merged.append(n)
notes = drop_before_zero([n for n in merged if n[1] > n[0]], "notes")
if not notes:
    raise SystemExit("no notes found: check the file holds a bassline")
for n in notes:                                       # bass lives roughly E1-G3: fold outliers
    while n[2] > 55: n[2] -= 12
    while n[2] < 28: n[2] += 12
print(f"{len(notes)} notes; range {note_name(min(n[2] for n in notes))} - {note_name(max(n[2] for n in notes))}")

if a.chords:
    data = json.load(open(a.chords))
    QUAL = data["qualities"]
    spb = tm.slots_per_bar
    by_bar = {b: hs for b, hs in data["bars"]}
    on = tot = 0
    for s, e, pch, _ in notes:
        hs = by_bar.get(s // spb + 1)
        if not hs:
            continue
        c = hs[min((s % spb) * len(hs) // spb, len(hs) - 1)]
        if not c:
            continue
        tones = {(c["root"] + i) % 12 for i in QUAL[c["quality"]]}
        if c.get("bass") is not None:
            tones.add(c["bass"])
        tot += e - s; on += (e - s) * (pch % 12 in tones)
    print(f"on a chord tone: {on / max(tot, 1) * 100:.0f}% of note time")

if not a.quiet:
    print_bars(notes, tm)
write_midi(notes, a.out, "Bass", tm)
print("saved", a.out)
