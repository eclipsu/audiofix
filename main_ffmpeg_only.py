#!/usr/bin/env python3
"""
Usage: python3 main_ffmpeg_only.py input.(wav|mp3|m4a|mp4) output.wav
"""
import subprocess
import sys

if len(sys.argv) != 3:
    sys.exit(__doc__)
src, dst = sys.argv[1], sys.argv[2]

filters = ",".join([
    "highpass=f=90:poles=2",                 # plosive / rumble removal
    "adeclip=threshold=8:window=55:overlap=75",   # rebuild flat-topped peaks
    "adeclick=threshold=6:window=55:overlap=75",  # remove remaining pops
    "afftdn=nr=8:nf=-35",                    # light hiss reduction
    "equalizer=f=4500:t=q:w=1.5:g=-2",       # tame harshness from distortion
    "acompressor=threshold=-20dB:ratio=3:attack=10:release=150",
    "loudnorm=I=-16:TP=-1.5:LRA=9",          # YouTube-ish loudness
])

cmd = ["ffmpeg", "-y", "-i", src, "-vn", "-af", filters, "-ar", "48000", dst]
subprocess.run(cmd, check=True)
print("wrote", dst)