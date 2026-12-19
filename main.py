#!/usr/bin/env python3
"""
Fix clipped, crackly audio in a video (or audio file) and put it back.

Default method (declip): repair the clipped peaks in place.

  video ─► extract audio ─► find clipped samples ─► rebuild only those samples
        ─► loudness master ─► mux into video

Every sample that wasn't clipped is kept exactly as recorded, so the voice,
music and room sound are all the original audio.

Old method (--method rebuild): separate the voice and re-synthesise it with
VoiceFixer. Cleaner on wrecked speech, but it's a re-created voice.

Usage:
  .venv/bin/python main.py input.mp4 [output.mp4] [options]

Options:
  --method declip|rebuild   default declip
  --clip-level L   level the audio was clipped at, 0-1 (default: detected)
  --reference F    a video/audio file that sounds right (e.g. another upload from the same
                   channel). Copies its tone (EQ, 200 Hz-16 kHz, max ±6 dB) and its loudness
  --jobs N         parallel workers. declip: default all cores (light on RAM).
                   rebuild: default as many as fit in free RAM, ~4 GB each

Rebuild-only options:
  --mode 0|1|2     VoiceFixer mode: 0 default, 1 extra pre-cleaning, 2 very damaged speech
  --chunk S        chunk length in seconds, 2-30 (default 20). Shorter = more parallel, more seams
  --bg-gain DB     background level change in dB when remixing (default 0 = original balance;
                   e.g. -6 to push music/ambience under the voice)
  --device cpu|mps separation device (default cpu; it was faster than mps on an M5)

Both:
  --lufs L         final loudness target (default -14, or the reference's loudness)
  --stems DIR      also save intermediate files here (declip: original, declipped, mix;
                   rebuild: voice, background, fixed voice, mix)

Output defaults to <input>_fixed.<ext>. Video is stream-copied (not re-encoded).

Setup (once):
  uv venv -p 3.11 .venv
  VIRTUAL_ENV=.venv uv pip install voicefixer "torch==2.4.1" "torchaudio==2.4.1" "numpy<2" soundfile scipy
  VIRTUAL_ENV=.venv uv pip install --no-deps demucs==4.0.1
  VIRTUAL_ENV=.venv uv pip install dora-search einops julius lameenc openunmix pyyaml tqdm
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore")

SR = 44100            # Demucs and VoiceFixer both work at 44.1 kHz
OVERLAP = 1.0         # seconds of extra context on each side of a restore chunk
MAX_CHUNK = 30        # VoiceFixer hard-cuts internally every 30 s; stay below that
GB_PER_WORKER = 4     # measured ~3-3.7 GB peak per VoiceFixer worker


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── 1. ingest ────────────────────────────────────────────────────────────────
def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path],
                         check=True, capture_output=True, text=True).stdout
    streams = json.loads(out)["streams"]
    has_video = any(s["codec_type"] == "video" and
                    s.get("disposition", {}).get("attached_pic", 0) == 0 for s in streams)
    has_audio = any(s["codec_type"] == "audio" for s in streams)
    return has_video, has_audio


def extract_audio(src, dst):
    ffmpeg("-i", src, "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(SR),
           "-c:a", "pcm_f32le", dst)


# ── 2. separate ──────────────────────────────────────────────────────────────
def separate(path, device):
    """Return (voice, background) as float32 arrays shaped (samples, 2)."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    model.eval()
    x, _ = sf.read(path, dtype="float32")
    wav = torch.from_numpy(x.T.copy())
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.inference_mode():
        out = apply_model(model, ((wav - mean) / std)[None], device=device,
                          split=True, overlap=0.25, progress=False)[0]
    out = out * std + mean
    vi = model.sources.index("vocals")
    voice = out[vi]
    background = out.sum(0) - voice   # drums + bass + other
    return voice.numpy().T.copy(), background.numpy().T.copy()


# ── 3a. declip (default method) ─────────────────────────────────────────────
DECLIP_SR = 48000     # work at the source rate so resampling doesn't smear the flat tops
DECLIP_NPER, DECLIP_HOP = 1024, 256
DECLIP_ITERS = 150
DECLIP_BLOCK, DECLIP_OVERLAP = 2.0, 0.25   # seconds


def detect_clip_level(x):
    """The level the waveform was cut flat at.

    Clipped audio piles up just under the clip level, so the histogram of |x|
    has a spike there. Lossy encoding after the clip smears it a little, which
    is why the threshold used for repair sits a bit under the detected level.
    """
    a = np.abs(x).ravel()
    a = a[a > 0.25 * a.max()]
    hist, edges = np.histogram(a, bins=400, range=(0, a.max()))
    top = edges[:-1] > 0.5 * a.max()
    return float(edges[np.argmax(hist * top)])


def _declip_block(x, theta):
    """Consistent iterative hard thresholding on one block.

    Trusted samples (|x| < theta) are copied back unchanged on every pass.
    Clipped ones are re-estimated as the sparsest STFT signal that agrees with
    the trusted samples and never comes out smaller than the clipped value.
    """
    from scipy.signal import istft, stft
    trusted = np.abs(x) < theta
    pos, neg = x >= theta, x <= -theta
    if not (pos.any() or neg.any()):
        return x.copy()
    n, y = len(x), x.astype(np.float64)
    kw = dict(nperseg=DECLIP_NPER, noverlap=DECLIP_NPER - DECLIP_HOP)
    for k in range(DECLIP_ITERS):
        _, _, Z = stft(y, boundary="even", padded=True, **kw)
        keep = 0.002 * (0.25 / 0.002) ** (k / (DECLIP_ITERS - 1))   # 0.2% → 25% of coefficients
        mag = np.abs(Z)
        Z[mag < np.quantile(mag, 1 - keep)] = 0
        _, y = istft(Z, boundary=True, **kw)
        y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
        y[trusted] = x[trusted]
        y[pos] = np.maximum(y[pos], x[pos])   # the real peak was at least this high
        y[neg] = np.minimum(y[neg], x[neg])
    return y


def _declip_job(args):
    i, ch, a, b, block, theta = args
    return i, ch, a, b, _declip_block(block, theta)


def declip(x, theta, jobs):
    """x: float array (samples, channels). Returns the declipped array."""
    n, nch = x.shape
    B, ov = int(DECLIP_BLOCK * DECLIP_SR), int(DECLIP_OVERLAP * DECLIP_SR)
    spans = [(max(0, s - ov), min(n, s + B + ov)) for s in range(0, n, B)]
    tasks = [(i, ch, a, b, x[a:b, ch], theta) for i, (a, b) in enumerate(spans) for ch in range(nch)]
    log(f"declipping: {n / DECLIP_SR:.0f}s, {nch} ch, {len(tasks)} blocks, {jobs} workers")
    out, wsum = np.zeros((n, nch)), np.zeros(n)
    for a, b in spans:
        w = np.ones(b - a)
        r = min(2 * ov, b - a)
        if a > 0:
            w[:r] = np.linspace(0, 1, r, endpoint=False)
        if b < n:
            w[-r:] = np.minimum(w[-r:], np.linspace(1, 0, r, endpoint=False))
        wsum[a:b] += w
    done, step = 0, max(1, len(tasks) // 10)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for i, ch, a, b, y in ex.map(_declip_job, tasks, chunksize=4):
            w = np.ones(b - a)
            r = min(2 * ov, b - a)
            if a > 0:
                w[:r] = np.linspace(0, 1, r, endpoint=False)
            if b < n:
                w[-r:] = np.minimum(w[-r:], np.linspace(1, 0, r, endpoint=False))
            out[a:b, ch] += y * w
            done += 1
            if done % step == 0 or done == len(tasks):
                print(f"    {done}/{len(tasks)} blocks", flush=True)
    return (out / np.maximum(wsum, 1e-9)[:, None]).astype(np.float32)


# ── 3c. match a reference (tone + loudness) ────────────────────────────────
MATCH_BAND = (200, 16000)   # below 200 Hz a reference is mostly music/room, not voice
MATCH_MAX_DB = 6.0


def speech_spectrum(x, sr):
    """Average spectrum (dB) of the louder half of 100 ms frames, i.e. mostly speech."""
    from scipy.signal import welch
    m = x.mean(1) if x.ndim > 1 else x
    hop = sr // 10
    f = m[: len(m) // hop * hop].reshape(-1, hop)
    rms = np.sqrt((f ** 2).mean(1))
    sel = f[rms > np.percentile(rms, 50)].ravel()
    fr, p = welch(sel, sr, nperseg=8192)
    return fr, 10 * np.log10(p + 1e-20)


def match_eq_curve(ours, ref, sr):
    """Smoothed dB correction that moves our tone towards the reference's."""
    fr, a = speech_spectrum(ours, sr)
    _, b = speech_spectrum(ref, sr)
    centres = np.geomspace(MATCH_BAND[0], MATCH_BAND[1], 24)        # ~1/3 octave
    diff = np.array([np.mean((b - a)[(fr >= c / 2 ** (1 / 6)) & (fr < c * 2 ** (1 / 6))])
                     for c in centres])
    mid = (centres > 300) & (centres < 3000)
    diff -= diff[mid].mean()               # tone only; loudness is matched separately
    diff = np.convolve(np.pad(diff, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    return centres, np.clip(diff, -MATCH_MAX_DB, MATCH_MAX_DB)


def apply_eq(x, sr, centres, gains_db, taps=4097):
    """Linear-phase FIR, flat outside the matched band."""
    from scipy.signal import fftconvolve, firwin2
    f = np.r_[0, MATCH_BAND[0] / 2, centres, min(sr / 2 - 1, MATCH_BAND[1] * 1.15), sr / 2]
    g = np.r_[0, 0, gains_db, 0, 0]
    h = firwin2(taps, f, 10 ** (g / 20), fs=sr)
    return np.stack([fftconvolve(x[:, c], h, mode="same") for c in range(x.shape[1])], 1)


def master(src, dst, lufs, tp_db=-1.5):   # -1.5 leaves room for AAC overshoot
    """Gain to the target loudness; a look-ahead limiter catches only the peaks
    that would go over tp_db (turned down smoothly, never cut flat)."""
    gain = lufs - measure_lufs(src)
    for _ in range(3):   # the limiter takes a little loudness off; correct for it
        lim = 10 ** (tp_db / 20)
        ffmpeg("-i", src, "-af",
               f"volume={gain:.2f}dB,alimiter=limit={lim:.4f}:attack=5:release=80:level=disabled",
               "-ar", "48000", "-c:a", "pcm_s24le", dst)
        miss = lufs - measure_lufs(dst)
        if abs(miss) < 0.2:
            break
        gain += miss


def run_declip(a, P, has_video, dst):
    log("1/4 ingest: " + a.src + (" (video)" if has_video else " (audio only)"))
    ffmpeg("-i", a.src, "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(DECLIP_SR),
           "-c:a", "pcm_f32le", P("orig.wav"))
    x, _ = sf.read(P("orig.wav"), dtype="float32")

    level = a.clip_level or detect_clip_level(x)
    theta = 0.94 * level
    frac = np.mean(np.abs(x) >= theta) * 100
    log(f"2/4 clip level {level:.3f}{' (detected)' if not a.clip_level else ''}; "
        f"{frac:.1f}% of samples treated as clipped")
    if frac < 0.05:
        log("    almost nothing is clipped; output will be close to the input")
    y = declip(x, theta, a.jobs or os.cpu_count() or 1)
    sf.write(P("declipped.wav"), y, DECLIP_SR, subtype="FLOAT")

    lufs = a.lufs
    if a.reference:
        log(f"3/4 matching tone and loudness to {a.reference}")
        ffmpeg("-i", a.reference, "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(DECLIP_SR),
               "-c:a", "pcm_f32le", P("ref.wav"))
        ref, _ = sf.read(P("ref.wav"), dtype="float32")
        centres, gains = match_eq_curve(y, ref, DECLIP_SR)
        log("    EQ: " + "  ".join(f"{c / 1000:.1f}k {g:+.1f}" if c >= 1000 else f"{c:.0f} {g:+.1f}"
                                    for c, g in zip(centres[::3], gains[::3])))
        y = apply_eq(y, DECLIP_SR, centres, gains).astype(np.float32)
        sf.write(P("matched.wav"), y, DECLIP_SR, subtype="FLOAT")
        if a.lufs is None:
            lufs = measure_lufs(P("ref.wav"))
        src = P("matched.wav")
    else:
        log("3/4 loudness master")
        src = P("declipped.wav")
    lufs = -14.0 if lufs is None else lufs
    log(f"    target {lufs:.1f} LUFS, peaks limited to -1.5 dBFS")
    master(src, P("mix.wav"), lufs)
    finish(a, P, has_video, dst, "4/4",
           ("orig.wav", "declipped.wav", "mix.wav") + (("matched.wav",) if a.reference else ()))


# ── 3b. rebuild voice (VoiceFixer, chunked + parallel) ──────────────────────
_vf = None
_mode = 0


def _init_worker(mode, threads):
    global _vf, _mode
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(threads)
    from voicefixer import VoiceFixer
    _vf, _mode = VoiceFixer(), mode


def _restore_chunk(idx, audio):
    import torch
    with torch.inference_mode():
        out = _vf.restore_inmem(audio, cuda=False, mode=_mode)
    out = np.asarray(out, dtype=np.float32).reshape(-1)
    if len(out) < len(audio):
        out = np.pad(out, (0, len(audio) - len(out)))
    return idx, out[: len(audio)]


def restore_voice(x, mode, jobs, chunk_s):
    """x: mono float32 at SR. Returns restored mono of the same length."""
    n = len(x)
    C, ov = int(chunk_s * SR), int(OVERLAP * SR)
    nchunks = max(1, -(-n // C))
    spans = [(max(0, i * C - ov), min(n, (i + 1) * C + ov)) for i in range(nchunks)]
    jobs = max(1, min(jobs, nchunks))
    threads = max(1, (os.cpu_count() or 1) // jobs)
    log(f"restoring voice: {n / SR:.0f}s in {nchunks} chunks of {chunk_s:g}s, "
        f"{jobs} workers x {threads} threads")

    y = np.zeros(n)
    wsum = np.zeros(n)
    done = 0
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker,
                             initargs=(mode, threads)) as ex:
        futs = [ex.submit(_restore_chunk, i, x[a:b]) for i, (a, b) in enumerate(spans)]
        for f in as_completed(futs):
            i, out = f.result()
            a, b = spans[i]
            # complementary linear ramps across the 2*OVERLAP zone at each boundary
            w = np.ones(b - a)
            r = min(2 * ov, b - a)
            if a > 0:
                w[:r] = np.linspace(0, 1, r, endpoint=False)
            if b < n:
                w[-r:] = np.minimum(w[-r:], np.linspace(1, 0, r, endpoint=False))
            y[a:b] += out * w
            wsum[a:b] += w
            done += 1
            print(f"    {done}/{nchunks} chunks", flush=True)
    return (y / np.maximum(wsum, 1e-9)).astype(np.float32)


def measure_lufs(path):
    """Integrated loudness (EBU R128, gated, so silence doesn't skew it)."""
    res = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af", "ebur128",
                          "-f", "null", "-"], capture_output=True, text=True, check=True)
    line = [l for l in res.stderr.splitlines() if l.strip().startswith("I:")][-1]
    return float(line.split()[1])


# ── 4. remix + master ────────────────────────────────────────────────────────
VOICE_POLISH = ",".join([
    "highpass=f=80:poles=2",                              # rumble
    "deesser=i=0.4:m=0.5:f=0.5",                          # sibilance the restorer can exaggerate
    "equalizer=f=200:t=q:w=1:g=1.5",                      # warmth
    "equalizer=f=3000:t=q:w=1.2:g=1",                     # presence
    "acompressor=threshold=-24dB:ratio=2.5:attack=15:release=200",
])


def loudnorm_two_pass(src, dst, lufs, tp=-2.0, lra=11):  # -2 leaves room for AAC overshoot
    """Measure, then apply a single linear gain (no pumping) to hit the target."""
    first = f"loudnorm=I={lufs}:TP={tp}:LRA={lra}:print_format=json"
    res = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", src, "-af", first,
                          "-f", "null", "-"], check=True, capture_output=True, text=True)
    stats = json.loads(res.stderr[res.stderr.rindex("{"):res.stderr.rindex("}") + 1])
    second = (f"loudnorm=I={lufs}:TP={tp}:LRA={lra}:linear=true"
              f":measured_I={stats['input_i']}:measured_TP={stats['input_tp']}"
              f":measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}"
              f":offset={stats['target_offset']}")
    ffmpeg("-i", src, "-af", second, "-ar", "48000", "-c:a", "pcm_s24le", dst)


# ── 5. mux ───────────────────────────────────────────────────────────────────
def mux(video_src, audio, dst):
    ext = os.path.splitext(dst)[1].lower()
    acodec = ["-c:a", "libopus", "-b:a", "192k"] if ext == ".webm" else \
             ["-c:a", "aac", "-b:a", "320k"]
    extra = ["-movflags", "+faststart"] if ext in (".mp4", ".mov", ".m4v") else []
    ffmpeg("-i", video_src, "-i", audio,
           "-map", "0:v", "-map", "1:a", "-map", "0:s?",   # keep subtitles if any
           "-c:v", "copy", "-c:s", "copy", *acodec, "-ar", "48000",
           "-map_metadata", "0", "-shortest", *extra, dst)


# ── main ─────────────────────────────────────────────────────────────────────
def available_ram_gb():
    """RAM the system can hand out right now (free + reclaimable), not total RAM."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        page = int(out.split("page size of ")[1].split()[0])
        pages = {k.strip(): int(v.strip().rstrip(".")) for k, v in
                 (l.split(":") for l in out.splitlines()[1:] if ":" in l)}
        free = sum(pages.get(k, 0) for k in
                   ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))
        return free * page / 1e9
    except Exception:
        try:  # Linux
            with open("/proc/meminfo") as f:
                return int(next(l for l in f if l.startswith("MemAvailable")).split()[1]) / 1e6
        except Exception:
            return 8.0


def default_jobs():
    # keep ~2 GB back for the OS and the main process; going over this swapped
    # hard and once took the whole machine down
    usable = available_ram_gb() - 2
    return max(1, min(os.cpu_count() or 1, int(usable // GB_PER_WORKER)))


def finish(a, P, has_video, dst, step, stems):
    if has_video:
        log(f"{step} muxing into video: {dst}")
        mux(a.src, P("mix.wav"), dst)
    else:
        log(f"{step} no video stream; writing audio: {dst}")
        shutil.copy(P("mix.wav"), dst)
    if a.stems:
        os.makedirs(a.stems, exist_ok=True)
        for n in stems:
            shutil.copy(P(n), os.path.join(a.stems, n))
        log(f"stems saved in {a.stems}")


def run_rebuild(a, P, has_video, dst):
    log(f"1/5 ingest: {a.src} ({'video' if has_video else 'audio only'})")
    extract_audio(a.src, P("orig.wav"))

    log("2/5 separating voice from background (Demucs htdemucs)")
    voice, bg = separate(P("orig.wav"), a.device)
    sf.write(P("voice.wav"), voice, SR, subtype="FLOAT")
    sf.write(P("background.wav"), bg, SR, subtype="FLOAT")

    log("3/5 rebuilding voice (VoiceFixer)")
    vmono = voice.mean(1)
    sf.write(P("voice_mono.wav"), vmono, SR, subtype="FLOAT")
    voice_lufs = measure_lufs(P("voice_mono.wav"))
    pre_gain = 10 ** ((-23 - voice_lufs) / 20)   # feed the model a sane, unclipped level
    jobs = a.jobs or default_jobs()   # measured now, after Demucs, against free RAM
    if a.jobs and a.jobs > default_jobs():
        print(f"warning: --jobs {a.jobs} needs ~{a.jobs * GB_PER_WORKER} GB but only "
              f"~{available_ram_gb():.1f} GB is free; expect heavy swapping", file=sys.stderr)
    fixed = restore_voice((vmono * pre_gain).astype(np.float32), a.mode, jobs, a.chunk)
    sf.write(P("voice_restored.wav"), fixed, SR, subtype="FLOAT")
    ffmpeg("-i", P("voice_restored.wav"), "-af", VOICE_POLISH, "-c:a", "pcm_f32le",
           P("voice_polished.wav"))
    # put the fixed voice back at the original voice loudness, so the
    # voice/background balance matches the source (adjust with --bg-gain)
    gain_db = voice_lufs - measure_lufs(P("voice_polished.wav"))
    ffmpeg("-i", P("voice_polished.wav"), "-af", f"volume={gain_db:.2f}dB",
           "-c:a", "pcm_f32le", P("voice_fixed.wav"))

    log("4/5 remixing with original background + loudness master")
    bg_lin = 10 ** (a.bg_gain / 20)
    ffmpeg("-i", P("voice_fixed.wav"), "-i", P("background.wav"), "-filter_complex",
           f"[0:a]pan=stereo|c0=c0|c1=c0[v];[1:a]volume={bg_lin:.4f}[b];"
           f"[v][b]amix=inputs=2:normalize=0:duration=longest",
           "-c:a", "pcm_f32le", P("mix_raw.wav"))
    loudnorm_two_pass(P("mix_raw.wav"), P("mix.wav"), -14.0 if a.lufs is None else a.lufs)
    finish(a, P, has_video, dst, "5/5", ("voice.wav", "background.wav", "voice_fixed.wav", "mix.wav"))


def main():
    p = argparse.ArgumentParser(description="Fix clipped, crackly audio in a video and put it back.")
    p.add_argument("src")
    p.add_argument("dst", nargs="?")
    p.add_argument("--method", default="declip", choices=["declip", "rebuild"])
    p.add_argument("--clip-level", type=float)
    p.add_argument("--mode", type=int, default=0, choices=[0, 1, 2])
    p.add_argument("--jobs", type=int)
    p.add_argument("--chunk", type=float, default=20.0)
    p.add_argument("--bg-gain", type=float, default=0.0)
    p.add_argument("--lufs", type=float)
    p.add_argument("--reference")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument("--stems")
    a = p.parse_args()
    if not 2 <= a.chunk <= MAX_CHUNK:
        sys.exit(f"--chunk must be between 2 and {MAX_CHUNK} seconds")
    if a.clip_level is not None and not 0 < a.clip_level <= 1.5:
        sys.exit("--clip-level must be between 0 and 1.5")

    has_video, has_audio = probe(a.src)
    if not has_audio:
        sys.exit("input has no audio stream")
    stem, ext = os.path.splitext(a.src)
    dst = a.dst or f"{stem}_fixed{ext if has_video else '.wav'}"
    t0 = time.time()

    with tempfile.TemporaryDirectory() as tmp:
        P = lambda name: os.path.join(tmp, name)
        (run_declip if a.method == "declip" else run_rebuild)(a, P, has_video, dst)

    log(f"done in {time.time() - t0:.0f}s → {dst}")


if __name__ == "__main__":
    main()
