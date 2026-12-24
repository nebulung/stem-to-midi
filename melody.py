"""Transcribe a sung (or other single-line) melody to MIDI, quantised to 16th notes.

Works best on a separated vocal stem. pyin pitch tracking -> notes split at syllable onsets and pitch
changes -> 1/16 grid -> octave-error repair -> legato -> MIDI.

Example:
  python melody.py vocals.wav --bpm 120 --downbeat 0.85 -o melody.mid --key "D major"
"""
import argparse
import numpy as np
import scipy.signal as sg
import librosa
from common import (timing_args, Timing, load_mono, parse_key, quantise, drop_before_zero,
                    write_midi, print_bars, note_name, in_key_share)

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("audio", help="WAV/FLAC/etc. holding the melody (ideally a vocal stem)")
p.add_argument("-o", "--out", default="melody.mid", help="MIDI file to write. Default melody.mid")
timing_args(p)
p.add_argument("--key", help="optional, e.g. 'D major': reports how much of the melody is in that key")
p.add_argument("--low", default="C2", help="lowest note to look for. Default C2")
p.add_argument("--high", default="C6", help="highest note to look for. Default C6")
p.add_argument("--legato", type=float, default=1.0,
               help="stretch each note to the next one when the gap is at most this many beats "
                    "(pitch is lost on consonants and reverb tails). 0 = off. Default 1")
p.add_argument("--quiet", action="store_true", help="don't print the bar-by-bar view")
a = p.parse_args()
tm = Timing(a)

sr, hop = 22050, 256
y = load_mono(a.audio, sr)
f0, vflag, vprob = librosa.pyin(y, fmin=librosa.note_to_hz(a.low), fmax=librosa.note_to_hz(a.high),
                                sr=sr, frame_length=2048, hop_length=hop)
ft = tm.to_midi_time(librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop))
rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0][:len(f0)]
rdb = 20 * np.log10(rms + 1e-9)
loud = np.percentile(rdb[rdb > -70], 95) if np.any(rdb > -70) else -20
voiced = vflag & (vprob > 0.3) & (rdb > loud - 30)
midi = np.where(voiced, librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0)), 0)
print(f"loud level {loud:.1f} dB; pitched sound in {voiced.mean() * 100:.0f}% of frames")

# onsets (syllable starts) split repeated notes of the same pitch
oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
on_t = set(librosa.onset.onset_detect(onset_envelope=oenv, sr=sr, hop_length=hop, delta=0.3,
                                      wait=int(0.1 * sr / hop)).tolist())

# segment: new note at an onset or a stable pitch change > 0.7 semitone
pm = sg.medfilt(midi, 5)
segs, cur = [], None
for i in range(len(pm)):
    v = voiced[i] and pm[i] > 0
    if cur and (not v or abs(pm[i] - np.median(cur["p"][-4:])) > 0.7 or (i in on_t and len(cur["p"]) > 3)):
        if len(cur["p"]) * hop / sr >= 0.07:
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
    if merged and n[0] == merged[-1][0]:                      # two notes on one 16th: keep the longer
        if n[1] - n[0] > merged[-1][1] - merged[-1][0]:
            merged[-1] = n
        continue
    if merged and n[0] < merged[-1][1]:                       # no overlaps
        merged[-1][1] = n[0]
    merged.append(n)
notes = drop_before_zero([n for n in merged if n[1] > n[0]], "notes")
if not notes:
    raise SystemExit("no notes found: check the file is a melody and the --low/--high range")

# octave errors: a note 10+ semitones from the median of its 4 neighbours moves an octave toward them
for i, n in enumerate(notes):
    nb = [m[2] for m in notes[max(0, i - 2):i] + notes[i + 1:i + 3]]
    if len(nb) >= 2:
        med = np.median(nb)
        while n[2] - med >= 10: n[2] -= 12
        while med - n[2] >= 10: n[2] += 12
if a.legato > 0:
    for x, nxt in zip(notes, notes[1:]):
        if 0 < nxt[0] - x[1] <= a.legato * 4:
            x[1] = nxt[0]

msg = f"{len(notes)} notes; range {note_name(min(n[2] for n in notes))} - {note_name(max(n[2] for n in notes))}"
if a.key:
    _, scale, label = parse_key(a.key)
    msg += f"; in {label}: {in_key_share(notes, scale):.0f}% of note time"
print(msg)
if not a.quiet:
    print_bars(notes, tm)
write_midi(notes, a.out, "Melody", tm)
print("saved", a.out)
