# audiofix

Fixes bad voice audio in a video without wrecking everything else in it.

You give it a video where the voice is crackly, distorted or clipped. It pulls
the voice out, repairs it, puts it back over the original background (music,
room sound, whatever was there) and gives you the video back. The picture is
never re-encoded, so it's quick and you lose no quality.

```
.venv/bin/python main.py my_video.mp4
# → my_video_fixed.mp4
```

## Before / after

Eight seconds of the real video, played once as it was recorded and once
after the fix. Turn the sound on.

[![Before/after comparison video, click to play](docs/compare_before.png)](docs/before_after.mp4)

▶ [Watch the comparison (16 s, with sound)](docs/before_after.mp4)

The original voice was clipped flat against full scale for long stretches.
After the fix, the peaks are back to a normal shape:

![Waveform before and after](docs/waveform.png)

In the spectrogram, the original has distortion smeared over the whole
frequency range, so it looks like solid vertical bars. After the fix you can
see the harmonics of the voice again, with quieter gaps between words:

![Spectrogram before and after](docs/spectrogram.png)

Both plots cover the same eight seconds as the video (6:38–6:46). The
"after" side is also louder, because the output is mastered to −14 LUFS.

## Why this exists

I built this for one job: fixing the audio on
[this video](https://www.youtube.com/watch?v=mHME5PnGXoc) by Tanka Dahal. The
voice in it is saturated, crunchy and crackling all the way through, and it's
been through YouTube's compression on top of that. The music and background
sound are fine, so they needed to stay exactly as they were.

The first version of this was a chain of FFmpeg filters (declip, declick,
denoise, compress). It didn't work. Those filters fix flat-topped clipping and
the odd click, but this distortion was baked into the waveform itself, so all
the chain really did was turn the same damaged audio down.

Running a speech-restoration model over the whole track fixed the voice, but
it also "fixed" everything that wasn't a voice. Sounds in the background
just disappeared.

So now it works on the voice only:

```
video ──► extract audio ──► split into voice + background
                                  │            │
                           restore voice       │ (left alone)
                                  │            │
                                  └── remix ───┘
                                        │
                               loudness master (−14 LUFS)
                                        │
                              put back into the video
```

- **Splitting** uses [Demucs](https://github.com/facebookresearch/demucs) (`htdemucs`).
- **Restoring** uses [VoiceFixer](https://github.com/haoheliu/voicefixer). It
  doesn't filter the old voice, it re-synthesises a clean one, which is why it
  can undo distortion that filters can't touch.
- **Everything else** (EQ, de-essing, compression, loudness, muxing) is plain FFmpeg.

Everything runs locally. Nothing gets uploaded anywhere.

## Setup

You need a Mac (or Linux) with [Homebrew](https://brew.sh), then:

```bash
brew install ffmpeg uv
./setup.sh
```

`setup.sh` creates a Python 3.11 environment in `.venv` and downloads the two
models (about 700 MB, one time only; they live in `~/.cache`).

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
| `--bg-gain DB` | `0` | Raise or lower the background when it's remixed. `-6` tucks music and ambience under the voice. |
| `--mode 0\|1\|2` | `0` | VoiceFixer strength. Try `2` if the voice is really badly damaged, `1` if `0` leaves hiss behind. |
| `--stems DIR` | off | Also save the voice, background, fixed voice and final mix as separate WAVs. Great for checking what each step did. |
| `--lufs L` | `-14` | Final loudness. −14 is what YouTube normalises to. |
| `--jobs N` | fits in free RAM | Parallel restore workers. Each one needs ~3-4 GB, so the default is (free RAM − 2 GB) ÷ 4 GB, checked after separation finishes. Asking for more prints a warning. |
| `--chunk S` | `20` | Restore chunk length in seconds (2-30). Chunks are crossfaded, so seams shouldn't be audible. |
| `--device cpu\|mps` | `cpu` | Device for the voice split. CPU was actually faster than the Apple GPU in testing. |

### Things I'd actually try first

```bash
# hear every stage separately before trusting the result
.venv/bin/python main.py clip.mp4 --stems stems/

# background too loud or too messy? push it down
.venv/bin/python main.py clip.mp4 --bg-gain -6

# voice still sounds rough
.venv/bin/python main.py clip.mp4 --mode 2
```

Tip: cut a 30-60 second clip first and tune on that. It takes seconds instead
of minutes.

```bash
ffmpeg -ss 60 -t 45 -i long_video.mp4 -c copy clip.mp4
```

## How long it takes

On an M5 MacBook (10 cores, 17 GB RAM), a 10.5 minute video took about
6 minutes:

| Step | Time |
|---|---|
| Split voice / background | ~2.5 min |
| Restore voice | ~3 min |
| Remix, master, mux | ~30 s |

More `--jobs` doesn't help much here. PyTorch already uses several cores per
process, and going past what fits in RAM makes it swap. 10 workers was *twice
as slow* as 4.

## What it can't do

- **It can't un-distort the background.** If the music or ambience was clipped
  in the original recording, it stays clipped. Only the voice gets repaired.
  `--bg-gain` helps hide it.
- **VoiceFixer re-creates the voice.** Most of the time that sounds clean, but
  on some voices or moments it can sound slightly synthetic. Listen to the
  whole thing before you publish.
- **Separation isn't perfect.** Laughter, singing or shouting sometimes ends up
  partly in the "background" side and doesn't get fixed.

## Avoiding this next time

The real fix happens before you hit record: turn the mic or interface gain down
so your loudest moments peak around −12 to −6 dBFS. Clean but quiet audio is
easy to bring up. Distorted audio has to be rebuilt.

## Files

| File | |
|---|---|
| `main.py` | The pipeline. |
| `setup.sh` | One-time environment and model setup. |
| `main_ffmpeg_only.py` | The original filter-only attempt. Kept for reference. It's fine for mild clicks, useless for real distortion. |
| `docs/` | The before/after video and plots used in this README. |

## Troubleshooting

**`AttributeError: module 'torch.jit' has no attribute 'script'`**
Your torch is too new. Re-run `./setup.sh`, or install `torch==2.4.1` into `.venv`.

**The Mac gets slow and the run takes forever**
You're out of memory. Use `--jobs 2`.

**The voice is too quiet or too loud next to the music**
Use `--bg-gain`. Negative numbers push the background down.

**The output video won't play somewhere**
The audio is AAC (or Opus for `.webm`) and the video is copied untouched, so
anything that played the original should play this. If it doesn't, compare
`ffprobe` on both files to see what changed.
