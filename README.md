# audiofix

Fixes crackly, clipped audio in a video without re-creating anything.

When the gain is set too high, the loudest parts of the waveform get cut flat.
That's the crackle you hear. This finds those flattened peaks and rebuilds
just them. Every other sample stays exactly as it was recorded, so it's still
the real voice, music and room sound. The picture is never re-encoded either,
so it's quick and you lose no quality.

```
.venv/bin/python main.py my_video.mp4
# → my_video_fixed.mp4

# make it sound like another video from the same channel
.venv/bin/python main.py my_video.mp4 --reference good_video.mp4
```

## Before / after

Five seconds of the real video, played once as it was and once after the fix
(declipped, then matched to the tone and loudness of
[one of his other videos](https://youtu.be/da2qrrv7XgY)). Both halves are at
the same loudness, so you're not just hearing one of them louder. Turn the
sound on.

[![Before/after comparison video, click to play](docs/compare_before.png)](docs/before_after.mp4)

▶ [Watch the comparison (10 s, with sound)](docs/before_after.mp4)

In the original, the waveform hits a ceiling at about 0.74 and stays there.
After the fix, the peaks go past it again:

![Waveform before and after](docs/waveform.png)

Up close, you can see that only the flat tops change. Everything below the
clip level lines up exactly:

![Close-up of clipped peaks before and after](docs/closeup.png)

## Why this exists

I built this for one job: fixing the audio on
[this video](https://www.youtube.com/watch?v=mHME5PnGXoc) by Tanka Dahal. The
voice in it is saturated, crunchy and crackling all the way through, and it's
been through YouTube's compression on top of that. The music and background
sound are fine, so they needed to stay exactly as they were.

The first version was a chain of FFmpeg filters (declip, declick, denoise,
compress). It barely helped, and I took that to mean the damage couldn't be
repaired. So I tried re-synthesising the voice with a speech-restoration
model ([VoiceFixer](https://github.com/haoheliu/voicefixer)) instead. That
sounded clean, but it was a re-created voice, not his.

Zooming into the waveform showed what was actually wrong. The voice was
hard-clipped (cut flat) at one fixed level. The volume was turned down
afterwards, which is why the flat tops sit at about 0.74 and not at full
scale, and YouTube's encoder rounded their edges a little. About 11% of the
samples in the video are stuck on that ceiling.

Flat-topped clipping is something you can repair directly:

```
video ──► extract audio ──► find samples stuck at the clip level
                                        │
                     rebuild only those samples (declipping)
                                        │
                     loudness master (one gain change, −14 LUFS)
                                        │
                              put back into the video
```

- **Finding the clip level:** clipped audio piles up just under the ceiling,
  so it shows up as a spike in the histogram of sample levels. You can also
  set it yourself with `--clip-level`.
- **Rebuilding the peaks:** the audio is processed in 2-second blocks. Each
  block is filled in with the simplest signal (fewest frequency components)
  that matches every untouched sample exactly and is at least as loud as the
  flat top at every clipped sample. Samples below the clip level come out
  bit-for-bit identical.
- **Loudness:** one plain volume change to −14 LUFS by default. No limiter is
  needed at that level, so the rebuilt peaks stay as they are.

On speech that I clipped on purpose (so the right answer was known), this got
about 10 dB closer to the original than the clipped version, at both 5% and
10% of samples clipped.

### Making it sound like the rest of the channel

Fixing the clipping isn't the whole job. The video also has to sound like the
channel's other uploads, so `--reference` takes one of those and copies two
things from it:

- **Tone.** It compares the average speech spectrum of both, from 200 Hz to
  16 kHz, and applies the difference as a smooth EQ (at most ±6 dB). Below
  200 Hz is left alone, because in a finished video that's mostly music, not
  voice. On this video the correction came out small: about +1 to +2 dB
  around 2 kHz and 6-11 kHz, everything else within a dB.
- **Loudness.** It hits the reference's loudness (−10 LUFS here, where
  YouTube's own reference is −14). Getting that loud needs about 3 dB of
  peak limiting on the loudest syllables, done with a look-ahead limiter that
  turns peaks down smoothly instead of cutting them flat.

One thing it can't copy is the background music. His other videos have music
about 13 dB under the voice. This one barely has any, and there's nothing to
bring up.

The old re-synthesis pipeline is still there as `--method rebuild` (Demucs to
split off the voice, VoiceFixer to re-create it, then remix).

Everything runs locally. Nothing gets uploaded anywhere.

## Setup

You need a Mac (or Linux) with [Homebrew](https://brew.sh), then:

```bash
brew install ffmpeg uv
./setup.sh
```

`setup.sh` creates a Python 3.11 environment in `.venv` and downloads the two
models used by `--method rebuild` (about 700 MB, one time only; they live in
`~/.cache`). The default declip method only needs numpy, scipy and soundfile.

Python 3.11 is on purpose. VoiceFixer breaks on newer PyTorch, so torch is
pinned to 2.4.1, and that version doesn't support the newest Pythons.

## Usage

The basic case:

```bash
.venv/bin/python main.py interview.mp4
```

You get `interview_fixed.mp4` next to the original. Pass a second path if you
want it somewhere else:

```bash
.venv/bin/python main.py interview.mp4 ~/Desktop/interview_clean.mp4
```

Audio-only files work too (`.wav`, `.mp3`, `.m4a`...). You get a `.wav` back.

### Options

| Option | Default | What it does |
|---|---|---|
| `--method declip\|rebuild` | `declip` | `declip` repairs the clipped peaks and keeps everything else. `rebuild` re-creates the voice with VoiceFixer. |
| `--reference F` | off | A video or audio file that sounds right. Copies its tone (EQ, 200 Hz-16 kHz, max ±6 dB) and loudness. |
| `--clip-level L` | detected | The level the audio was cut flat at (0-1). Only needed if detection gets it wrong. It's printed on every run. |
| `--lufs L` | `-14` | Final loudness. −14 is what YouTube normalises to. With `--reference`, the default is the reference's loudness. |
| `--stems DIR` | off | Also save the in-between files. Declip: `orig.wav`, `declipped.wav`, `mix.wav` (plus `matched.wav` with `--reference`). Rebuild: voice, background, fixed voice, mix. |
| `--jobs N` | see below | Parallel workers. Declip uses every core by default and needs very little RAM. Rebuild defaults to (free RAM − 2 GB) ÷ 4 GB, because each VoiceFixer worker needs 3-4 GB. |

Rebuild only:

| Option | Default | What it does |
|---|---|---|
| `--mode 0\|1\|2` | `0` | VoiceFixer strength. `2` for badly damaged speech. |
| `--bg-gain DB` | `0` | Raise or lower the background when it's remixed. |
| `--chunk S` | `20` | Restore chunk length in seconds (2-30). |
| `--device cpu\|mps` | `cpu` | Device for the voice split. CPU was faster than the Apple GPU in testing. |

### Things I'd actually try first

```bash
# keep the in-between files and compare orig.wav with declipped.wav
.venv/bin/python main.py clip.mp4 --stems stems/

# match another upload from the same channel
.venv/bin/python main.py clip.mp4 --reference good_video.mp4

# detected clip level looks wrong? set it
.venv/bin/python main.py clip.mp4 --clip-level 0.74
```

Tip: cut a 30-60 second clip first and tune on that.

```bash
ffmpeg -ss 60 -t 45 -i long_video.mp4 -c copy clip.mp4
```

## How long it takes

On an M5 MacBook (10 cores, 17 GB RAM), the 10.5 minute video took
**under 2 minutes** with declip (with or without `--reference`), almost all of
it the peak repair. The old rebuild
method took about 6 minutes and needs 3-4 GB of RAM per worker.

## What it can't do

- **It only fixes clipping.** If the distortion came from something else (a
  saturating preamp, a broken cable, heavy compression), there are no flat
  tops to find and the output will sound much like the input.
- **Some roughness can stay.** If the clipped audio was then compressed again
  (like a YouTube upload), the encoder has already added its own artefacts on
  top of the distortion. Declipping can't undo those.
- **The more that's clipped, the harder it gets.** Around 10% of samples
  works well. Far beyond that, there isn't enough untouched audio to rebuild
  the peaks from.

## Avoiding this next time

The real fix happens before you hit record: turn the mic or interface gain down
so your loudest moments peak around −12 to −6 dBFS. Clean but quiet audio is
easy to bring up. Clipped audio can only be repaired, and never perfectly.

## Files

| File | |
|---|---|
| `main.py` | The pipeline (declip by default, rebuild as an option). |
| `setup.sh` | One-time environment and model setup. |
| `main_ffmpeg_only.py` | The original filter-only attempt. Kept for reference. It's fine for mild clicks, useless for real distortion. |
| `docs/` | The before/after video and plots used in this README. |

## Troubleshooting

**It says almost nothing is clipped**
The audio probably isn't clipped, or the detected level is off. Look at the
level it prints, and try `--clip-level` with the value where the waveform
flattens out (open `orig.wav` from `--stems` in any audio editor).

**`AttributeError: module 'torch.jit' has no attribute 'script'`** (rebuild)
Your torch is too new. Re-run `./setup.sh`, or install `torch==2.4.1` into `.venv`.

**The Mac gets slow and the run takes forever** (rebuild)
You're out of memory. Use `--jobs 2`.

**The output video won't play somewhere**
The audio is AAC (or Opus for `.webm`) and the video is copied untouched, so
anything that played the original should play this. If it doesn't, compare
`ffprobe` on both files to see what changed.
