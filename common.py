"""Shared helpers: command-line timing options, audio loading, grid maths, MIDI writing, bar printout."""
import argparse
import collections
import numpy as np
import soundfile as sf
import librosa
import mido

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]


def timing_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("timing (how the audio lines up with bars)")
    g.add_argument("--bpm", type=float, required=True, help="tempo of the audio, e.g. 120 or 82.102")
    g.add_argument("--downbeat", type=float, default=0.0,
                   help="time in seconds, in the audio file, of a downbeat (beat 1 of a bar). Default 0")
    g.add_argument("--downbeat-bar", type=int, default=1,
                   help="bar number that downbeat should land on in the MIDI. Use 2 or more if the song "
                        "has a pickup before it. Default 1")
    g.add_argument("--beats-per-bar", type=int, default=4, help="default 4 (4/4 time)")


class Timing:
    """Maps audio-file time to MIDI time. MIDI bar 1 starts at 0."""

    def __init__(self, a):
        self.bpm, self.bpb = a.bpm, a.beats_per_bar
        self.beat = 60.0 / a.bpm
        self.bar = self.beat * self.bpb
        self.slot = self.beat / 4                               # one 16th note
        self.offset = (a.downbeat_bar - 1) * self.bar - a.downbeat   # midi time = file time + offset
        self.slots_per_bar = self.bpb * 4

    def to_midi_time(self, file_t):
        return file_t + self.offset

    def to_file_time(self, midi_t):
        return midi_t - self.offset

    def slot_of(self, midi_t):
        return int(round(midi_t / self.slot))


def load_mono(path, sr):
    y, s0 = sf.read(path, always_2d=True, dtype="float32")
    return librosa.resample(y.mean(1), orig_sr=s0, target_sr=sr)


def parse_key(text):
    """'D major', 'F# minor', 'Bbm' -> (root pitch class, set of scale pitch classes, label)."""
    t = text.strip().replace("minor", "m").replace("major", "").replace(" ", "")
    minor = t.endswith("m")
    root_txt = t[:-1] if minor else t
    alias = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb"}
    root_txt = alias.get(root_txt, root_txt)
    if root_txt not in NAMES:
        raise SystemExit(f"can't read key '{text}': use e.g. 'D major' or 'F# minor'")
    r = NAMES.index(root_txt)
    scale = {(r + i) % 12 for i in (MINOR if minor else MAJOR)}
    return r, scale, f"{root_txt} {'minor' if minor else 'major'}"


def quantise(segments, ft, hop, sr, timing):
    """segments: dicts with i0, i1, p (pitch list), e (level list) -> [start_slot, end_slot, pitch, level_db]."""
    q = []
    for n in segments:
        p = int(round(np.median(n["p"])))
        s = timing.slot_of(ft[n["i0"]])
        e = timing.slot_of(ft[n["i1"]] + hop / sr)
        if e <= s:
            e = s + 1
        q.append([s, e, p, float(np.max(n["e"]))])
    return q


def drop_before_zero(notes, what):
    kept = [n for n in notes if n[0] >= 0]
    if len(kept) < len(notes):
        print(f"note: {len(notes) - len(kept)} {what} before MIDI bar 1 were left out "
              f"(raise --downbeat-bar to keep them)")
    return kept


def write_midi(notes, path, name, timing, channel=0):
    """notes: [start_slot, end_slot, pitch, level_db]; velocity follows level (loudest = 100)."""
    ppq = 960
    mf = mido.MidiFile(ticks_per_beat=ppq)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("track_name", name=name))
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(timing.bpm)))
    tr.append(mido.MetaMessage("time_signature", numerator=timing.bpb, denominator=4))
    top = max(n[3] for n in notes)
    ev = []
    for s, e, p, lv in notes:
        v = int(np.clip(100 + (lv - top) * 2, 50, 120))
        ev += [(s * ppq // 4, 1, p, v), (e * ppq // 4 - 10, 0, p, 0)]
    ev.sort(key=lambda x: (x[0], x[1]))
    last = 0
    for t, on, p, v in ev:
        tr.append(mido.Message("note_on" if on else "note_off", channel=channel, note=p,
                               velocity=v, time=t - last))
        last = t
    mf.save(path)


def note_name(p):
    return librosa.midi_to_note(p, unicode=False)


def print_bars(notes, timing):
    """One line per bar: 16th cells, note name at its start, '-' while it holds, '.' for silence."""
    spb = timing.slots_per_bar
    bars = collections.defaultdict(list)
    for s, e, p, _ in notes:
        bars[s // spb + 1].append((s % spb, e - s, p))
    last = max(bars) if bars else 0
    for b in range(1, last + 1):
        cells = ["  ."] * spb
        for pos, ln, p in bars[b]:
            cells[pos] = f"{note_name(p):>3s}"
            for k in range(pos + 1, min(spb, pos + ln)):
                cells[k] = "  -"
        print(f"{b:3d} {len(bars[b]):2d} " + "|".join("".join(cells[i:i + 4]) for i in range(0, spb, 4)))


def in_key_share(notes, scale):
    tot = sum(e - s for s, e, *_ in notes)
    ink = sum(e - s for s, e, p, _ in notes if p % 12 in scale)
    return ink / max(tot, 1) * 100
