# stem-to-midi

Three small Python scripts that turn separated stems of a song into MIDI you can drop into a DAW:

| Script | Input | Output |
|---|---|---|
| `melody.py` | a vocal (or other single-line melody) stem | melody MIDI |
| `bass.py` | a bass stem | bassline MIDI |
| `chords.py` | an "other"/music stem, plus the bass stem if you have it | the key, a bar-by-bar chord chart, `chords.json`, and chord + bass-root MIDI |

All notes are snapped to a 16th-note grid at the song's tempo and land on the right bars, so the MIDI lines up with the song when both start at bar 1 in your DAW.

They were written to rebuild one song by ear and then made general. Expect a good first draft that saves hours, not a perfect transcription: listen and fix by hand.

## What you need

- Python 3.10 or later, and the packages: `pip install -r requirements.txt`
- **Stems.** The scripts work much better on separated parts than on a full mix. Make them first with a stem splitter, such as [Demucs](https://github.com/adefossez/demucs) (its default gives 4 stems: drums, bass, other, vocals) or any other tool you like.
- **The tempo**, and **where a downbeat is** in the audio file (see below). Most DAWs can show you both: line the audio up with the grid by ear, or use a tempo detector and check it by ear.

## Lining up with bars

Every script takes the same timing options:

| Option | Meaning |
|---|---|
| `--bpm 120` | Tempo (required). Decimals are fine: `82.102`. The song must hold a steady tempo. |
| `--downbeat 0.85` | Time in seconds, in the audio file, of any beat 1. Default 0. |
| `--downbeat-bar 2` | Which bar that downbeat becomes in the MIDI. Default 1. If the song has a pickup (notes before the first full bar), set this to 2 so the pickup lands in bar 1 instead of being left out. |
| `--beats-per-bar 3` | For 3/4 and so on. Default 4. |

Example: the first full bar starts 1.671 s into the file and there is a one-bar pickup before it, so use `--downbeat 1.671 --downbeat-bar 2`.

Use the same timing options for all three scripts, so their MIDI files line up with each other.

## Usage

```
python chords.py other.wav --bass bass.wav --bpm 120 --downbeat 0.85 -o chords.mid --triads
python bass.py   bass.wav   --bpm 120 --downbeat 0.85 -o bass.mid --chords chords.json
python melody.py vocals.wav --bpm 120 --downbeat 0.85 -o melody.mid --key "D major"
```

Each script also prints what it found, so you can check it before opening the MIDI: the chord chart, and for bass and melody a bar-by-bar view on the 16th grid (`D3` = a note starts, `-` = it holds, `.` = silence). `--quiet` turns the bar view off. Run any script with `--help` for all options.

### Useful options

- `chords.py --triads` simplifies for playing: 7ths and sus chords become triads, power chords become major or minor to fit the key, and repeated chords merge. Without it you get the raw best match (`Gmaj7`, `A5`, `Asus4` ...).
- `chords.py --per-bar 1` gives one chord per bar instead of two.
- `chords.py --key "D major"` overrides the detected key (used by `--triads`). The top four key guesses are always printed.
- `bass.py --chords chords.json` reports how much of the bass sits on chord tones. Around 90% or more is a good sign that both the bass and the chords are right.
- `melody.py --key "D major"` reports how much of the melody is in the key; a low number points to wrong notes.
- `melody.py --low A2 --high E5` narrows the pitch range, which avoids octave mistakes.
- `melody.py --legato 0` keeps notes exactly as detected. By default each note is stretched to the next one when the gap is up to a beat, because pitch tracking drops out on consonants and reverb tails.

## How it works

- **Melody:** pYIN pitch tracking (librosa), notes split at syllable onsets and at pitch changes over 0.7 semitone, quantised, then octave jumps of 10+ semitones away from the neighbouring notes are folded back.
- **Bass:** a constant-Q spectrum with harmonic summation picks the fundamental (more robust than pYIN on distorted or synth bass), gated against the local level so quiet sections still register, split at onsets from a low-passed envelope, and folded into E1-G3.
- **Chords:** chroma from the harmonic part of the stem, matched against major, minor, 7th, maj7, m7, sus, power and diminished templates per bar or half bar, with a small bonus for chords whose root matches the bass. The key comes from the Krumhansl-Schmuckler profiles.

## Limits

- Steady tempo only: no tempo changes or rubato.
- One note at a time for melody and bass. Harmonies and doubles in a vocal stem confuse it; the loudest voice usually wins.
- Chords are estimated per bar or half bar, so quick passing chords are missed, and inversions only show when a bass stem is given.
- Fast runs, slides and vibrato get simplified to the 16th grid.

## License

MIT. See `LICENSE`.
