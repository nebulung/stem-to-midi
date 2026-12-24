"""Estimate the key and the chords (one or two per bar) and write a chord chart, JSON and MIDI.

Works best on a separated "other"/music stem (no drums or vocals). A bass stem, if given, helps pick
roots and shows slash chords. Chroma (CQT on the harmonic part) is matched against chord templates
for each bar or half bar.

Example:
  python chords.py other.wav --bass bass.wav --bpm 120 --downbeat 0.85 -o chords.mid --triads
"""
import argparse
import collections
import json
import numpy as np
import librosa
import mido
from common import timing_args, Timing, load_mono, parse_key, NAMES

QUAL = {"": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10], "m7": [0, 3, 7, 10], "maj7": [0, 4, 7, 11],
        "sus2": [0, 2, 7], "sus4": [0, 5, 7], "5": [0, 7], "dim": [0, 3, 6]}

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("audio", help="WAV/FLAC/etc. with the chords (ideally an 'other'/music stem)")
p.add_argument("--bass", help="optional bass stem, for roots and slash chords")
timing_args(p)
p.add_argument("--per-bar", type=int, choices=(1, 2), default=2, help="chords per bar: 1 or 2. Default 2")
p.add_argument("--key", help="optional, e.g. 'D major': used instead of the detected key by --triads")
p.add_argument("--triads", action="store_true",
               help="simplify for the MIDI: 7ths and sus chords become plain triads, power chords become "
                    "major or minor to fit the key, repeated chords merge")
p.add_argument("-o", "--out", help="optional MIDI file: track 1 chords (around G3-E4), track 2 bass roots")
p.add_argument("--json", default="chords.json", help="chart for bass.py --chords. Default chords.json")
a = p.parse_args()
tm = Timing(a)

sr, hop = 22050, 512
y = load_mono(a.audio, sr)
yh = librosa.effects.harmonic(y, margin=3)
chroma = librosa.feature.chroma_cqt(y=yh, sr=sr, hop_length=hop, bins_per_octave=36, n_octaves=6,
                                    fmin=librosa.note_to_hz("C2"))
ft = tm.to_midi_time(librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=hop))

bass_pc = np.full(chroma.shape[1], -1)
if a.bass:
    b = load_mono(a.bass, sr)
    f0, vflag, _ = librosa.pyin(b, fmin=30, fmax=260, sr=sr, hop_length=hop, frame_length=4096)
    bp = np.where(vflag, np.round(librosa.hz_to_midi(np.nan_to_num(f0, nan=1))) % 12, -1).astype(int)
    n = min(len(bp), len(bass_pc)); bass_pc[:n] = bp[:n]

# key (Krumhansl-Schmuckler) from the whole-song chroma, weighted by the bass
maj = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
mnr = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
prof = chroma.mean(1).copy()
if (bass_pc >= 0).any():
    prof += 0.5 * np.bincount(bass_pc[bass_pc >= 0], minlength=12) / (bass_pc >= 0).sum()
keys = sorted([(np.corrcoef(prof, np.roll(maj, i))[0, 1], f"{NAMES[i]} major") for i in range(12)] +
              [(np.corrcoef(prof, np.roll(mnr, i))[0, 1], f"{NAMES[i]} minor") for i in range(12)], reverse=True)
print("key candidates:", ", ".join(f"{k} ({s:.2f})" for s, k in keys[:4]))
_, scale, key_label = parse_key(a.key or keys[0][1])

templates = []
for r in range(12):
    for q, iv in QUAL.items():
        t = np.zeros(12); t[[(r + i) % 12 for i in iv]] = 1
        if len(iv) == 4:
            t[(r + iv[-1]) % 12] = 0.7                         # 7ths count less
        pen = 0.03 if len(iv) > 3 or q.startswith("sus") or q in ("5", "dim") else 0
        templates.append((r, q, t / np.linalg.norm(t), pen))


def label(cv, broot):
    cv = cv / (np.linalg.norm(cv) + 1e-9)
    return max(((float(cv @ t) - pen + (0.06 if broot == r else 0), r, q) for r, q, t, pen in templates))


def simplify(r, q):
    if q in ("7", "maj7", "sus2", "sus4"):
        return r, ""
    if q == "m7":
        return r, "m"
    if q == "5":
        return r, ("m" if (r + 3) % 12 in scale and (r + 4) % 12 not in scale else "")
    return r, q


bars, chart_lines = [], []
nbars = int(tm.to_midi_time(len(y) / sr) / tm.bar) + 1
for bar in range(1, nbars + 1):
    halves = []
    for h in range(a.per_bar):
        t0 = (bar - 1) * tm.bar + h * tm.bar / a.per_bar
        sel = (ft >= t0) & (ft < t0 + tm.bar / a.per_bar)
        if sel.sum() < 4:
            halves.append(None); continue
        bp = bass_pc[sel]; bp = bp[bp >= 0]
        broot = collections.Counter(bp.tolist()).most_common(1)[0][0] if len(bp) > sel.sum() * 0.3 else -1
        s, r, q = label(chroma[:, sel].mean(1), broot)
        if a.triads:
            r, q = simplify(r, q)
        slash = broot if broot >= 0 and broot != r else None
        name = NAMES[r] + q + (f"/{NAMES[slash]}" if slash is not None else "")
        halves.append({"name": name, "root": r, "quality": q, "bass": slash, "fit": round(s, 3)})
    bars.append([bar, halves])
    if any(halves):
        fit = min(c["fit"] for c in halves if c)
        chart_lines.append(f"bar {bar:3d}: " + " | ".join(f"{c['name'] if c else '-':8s}" for c in halves)
                           + f"  fit {fit:.2f}")

print(f"key used: {key_label}\n" + "\n".join(chart_lines))
json.dump({"bpm": tm.bpm, "beats_per_bar": tm.bpb, "per_bar": a.per_bar, "key": key_label,
           "qualities": QUAL, "bars": bars}, open(a.json, "w"), indent=1)
print("saved", a.json)

if a.out:
    seq = []                                                  # (start in bars from 0, chord)
    for bar, halves in bars:
        for h, c in enumerate(halves):
            if c and (not seq or seq[-1][1]["name"] != c["name"]):    # repeats merge into one
                seq.append(((bar - 1) + h / a.per_bar, c))
    end = len(bars)
    ppq = 960
    mf = mido.MidiFile(ticks_per_beat=ppq)
    for tname in ("Chords", "Bass roots"):
        tr = mido.MidiTrack(); mf.tracks.append(tr)
        tr.append(mido.MetaMessage("track_name", name=tname))
        if tname == "Chords":
            tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tm.bpm)))
            tr.append(mido.MetaMessage("time_signature", numerator=tm.bpb, denominator=4))
        ev = []
        for i, (start, c) in enumerate(seq):
            stop = seq[i + 1][0] if i + 1 < len(seq) else end
            t0 = int(start * tm.bpb * ppq); t1 = int(stop * tm.bpb * ppq) - 10
            if tname == "Chords":
                root = 52 + (c["root"] - 4) % 12                 # root between E3 and Eb4
                notes = [root + iv for iv in QUAL[c["quality"]]]
            else:
                pc = c["bass"] if c["bass"] is not None else c["root"]
                notes = [36 + pc if pc >= 2 else 48 + pc]        # D2 .. C#3
            for n in notes:
                ev += [(t0, 1, n), (t1, 0, n)]
        ev.sort(key=lambda e: (e[0], e[1])); last = 0
        for t, on, n in ev:
            tr.append(mido.Message("note_on" if on else "note_off", note=n, velocity=80 if on else 0,
                                   time=t - last)); last = t
    mf.save(a.out)
    print("saved", a.out)
