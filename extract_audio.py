"""
1_extract_audio.py  [v4 — Two-Pass Loudnorm + SWR Resampler Fix]
--------------------------------------------------------------
Step 1 of 4: Extract audio from a .mp4 video and apply a multi-stage filter chain.

Usage:
    python 1_extract_audio.py <input_video.mp4> [output_audio.wav]

─── WHAT CHANGED FROM v3 AND WHY ────────────────────────────────────────────

  1. TWO-PASS LOUDNORM  ← MOST IMPORTANT FIX
     v3 used single-pass loudnorm, which estimates loudness on the fly as it
     reads through the audio. For a 1-hour meeting it has already made
     irreversible decisions about gain before it reaches the midpoint.
     In practice this means:
       • Speakers who start quiet remain slightly under-normalised
       • Sudden loud sections cause the gain to overcorrect mid-sentence
       • The "1" in "180" or the "h" in "Hall" — already weak — can fall
         below the noise floor at the gain level chosen by the first pass

     Two-pass loudnorm:
       Pass 1: reads the entire file with print_format=json — no output,
               just measurement. Returns the true integrated loudness,
               loudness range, true peak, and the threshold/offset values.
       Pass 2: feeds those measured values back in with linear=true.
               The gain is now a single fixed scalar derived from the whole
               file, applied uniformly. Every weak consonant gets lifted
               by exactly the right amount everywhere.

  2. SWR RESAMPLER FIX
     Whisper requires 16 kHz mono. The previous version used SoXR which caused
     errors on FFmpeg "essential" builds. This version uses the default SWR
     resampler, avoiding the "Requested resampling engine is unavailable" error.

  3. FILTER ORDER REFINEMENT
     Moved resampling to the very end of the chain, after all processing,
     so every intermediate filter operates at the original sample rate
     (typically 44.1 or 48 kHz). Running anlmdn, equalizer, and compand
     at full bandwidth before downsampling preserves more of the
     consonant-onset transients that would otherwise be smoothed away.

─── FILTER CHAIN SUMMARY ────────────────────────────────────────────────────

  highpass=f=200          Cut sub-speech rumble (room, desk vibration)
  lowpass=f=8000          Cut high-freq hiss above speech band
  afftdn=nf=-20:nt=w      FFT denoiser — broadband noise suppression
  anlmdn=s=5:p=0.004      Non-local means — keyboard/click suppression
  equalizer boost 2.5kHz  +4 dB presence — lifts h, f, s, t consonants
  compand                 Dynamic compression — raises weak consonants
  loudnorm (pass 2)       Exact EBU R128 normalisation from measured values
  aresample               Downsample to 16 kHz using standard SWR

─── TUNING GUIDE ────────────────────────────────────────────────────────────

  Still mishearing soft consonants  → raise compand -45/-25 to -45/-15
  Audio sounds hollow or tinny      → lower highpass back to f=150
  Transcription gets worse          → remove equalizer first, then compand
  Typing/click noise still present  → lower anlmdn s from 5 to 3
  Speakers still uneven             → lower loudnorm LRA from 11 to 7
  Two-pass is too slow              → set TWO_PASS_LOUDNORM = False below

Requirements:
    FFmpeg 4.4+ on PATH  (anlmdn was introduced in 4.4)
    Windows: https://ffmpeg.org/download.html
    Linux:   sudo apt install ffmpeg
"""

import subprocess
import sys
import os
import re
import json


# ─── CONFIG ───────────────────────────────────────────────────────────────────
FFMPEG_EXE = (
    r"C:\ffmpeg\ffmpeg-2026-03-18-git-106616f13d-essentials_build\bin\ffmpeg.exe"
)

# Set False to skip measurement pass and fall back to single-pass loudnorm.
# Single-pass is fine for short clips (< 5 min); two-pass is better for
# long meetings with uneven speakers.
TWO_PASS_LOUDNORM = True

# EBU R128 loudnorm targets — safe to leave as-is
LOUDNORM_I  = -16    # integrated loudness target (LUFS)
LOUDNORM_LRA = 11    # loudness range target (LU)
LOUDNORM_TP = -1.5   # true peak ceiling (dBTP)
# ─────────────────────────────────────────────────────────────────────────────


# ─── PROCESSING FILTERS (applied before loudnorm and resampling) ─────────────
PRE_LOUDNORM_FILTERS = ",".join([
    "highpass=f=200",                               # 1. Cut sub-speech rumble
    "lowpass=f=8000",                               # 2. Cut high-freq hiss ceiling
    "afftdn=nf=-20:nt=w",                           # 3. FFT broadband denoiser
    "anlmdn=s=5:p=0.004:r=0.004",                  # 4. Non-local means click/tap remover
    "equalizer=f=2500:width_type=o:width=3:g=4",   # 5. +4 dB presence boost (consonants)
    "compand=attacks=0.01:decays=0.3:"
    "points=-80/-80|-45/-25|-15/-15|0/-6",         # 6. Dynamic compression (lifts weak sounds)
])
# ─────────────────────────────────────────────────────────────────────────────


def build_filter_chain(loudnorm_params: str) -> str:
    """
    Assemble the full filter chain:
      pre-processing → loudnorm → resample to 16kHz mono.

    loudnorm_params is the complete loudnorm=... string, either:
      • single-pass:  loudnorm=I=-16:LRA=11:TP=-1.5
      • two-pass:     loudnorm=I=-16:...:measured_I=...:linear=true
    """
    return ",".join([
        PRE_LOUDNORM_FILTERS,
        loudnorm_params,
        # Standard SWR resampler fallback (fixes the SoXR missing engine error)
        "aresample=16000",
    ])


def measure_loudnorm(input_path: str) -> dict | None:
    """
    Pass 1: run the pre-processing chain + loudnorm with print_format=json
    into a null sink. Parse and return the measured loudness values.
    Returns None if measurement fails (caller falls back to single-pass).
    """
    print("[loudnorm] Pass 1 — measuring loudness across full file...")

    measure_filter = ",".join([
        PRE_LOUDNORM_FILTERS,
        f"loudnorm=I={LOUDNORM_I}:LRA={LOUDNORM_LRA}:TP={LOUDNORM_TP}:print_format=json",
    ])

    cmd = [
        FFMPEG_EXE,
        "-y",
        "-i", input_path,
        "-af", measure_filter,
        "-f", "null",
        "-",
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    # FFmpeg prints the loudnorm JSON to stderr
    stderr = result.stderr

    # Extract the JSON block from the loudnorm output
    json_match = re.search(r"\{[^{}]+\}", stderr, re.DOTALL)
    if not json_match:
        print("[WARN] Could not parse loudnorm measurement — falling back to single-pass.")
        return None

    try:
        data = json.loads(json_match.group())
        print(
            f"[loudnorm] Measured:  I={data.get('input_i')} LUFS  "
            f"LRA={data.get('input_lra')} LU  "
            f"TP={data.get('input_tp')} dBTP  "
            f"thresh={data.get('input_thresh')}  "
            f"offset={data.get('target_offset')}"
        )
        return data
    except json.JSONDecodeError:
        print("[WARN] loudnorm JSON parse error — falling back to single-pass.")
        return None


def extract_and_denoise(input_path: str, output_path: str) -> None:
    if not os.path.isfile(input_path):
        print(f"[ERROR] File not found: {input_path}")
        sys.exit(1)

    print(f"[INFO] Source       : {input_path}")
    print(f"[INFO] Output       : {output_path}")
    print(f"[INFO] Two-pass     : {TWO_PASS_LOUDNORM}")
    print(f"[INFO] Resampler    : SWR Default → 16 kHz mono")
    print()

    # ── Choose loudnorm mode ──────────────────────────────────────────────────
    if TWO_PASS_LOUDNORM:
        measured = measure_loudnorm(input_path)
    else:
        measured = None

    if measured:
        # Two-pass: use exact measured values for perfectly uniform gain
        loudnorm_str = (
            f"loudnorm=I={LOUDNORM_I}:LRA={LOUDNORM_LRA}:TP={LOUDNORM_TP}"
            f":measured_I={measured['input_i']}"
            f":measured_LRA={measured['input_lra']}"
            f":measured_TP={measured['input_tp']}"
            f":measured_thresh={measured['input_thresh']}"
            f":offset={measured['target_offset']}"
            f":linear=true"   # apply as a single fixed gain scalar
        )
        print("[loudnorm] Pass 2 — applying exact gain correction...")
    else:
        # Single-pass fallback
        loudnorm_str = (
            f"loudnorm=I={LOUDNORM_I}:LRA={LOUDNORM_LRA}:TP={LOUDNORM_TP}"
        )
        print("[loudnorm] Single-pass mode — applying loudnorm...")

    filter_chain = build_filter_chain(loudnorm_str)
    print(f"[INFO] Filter chain : {filter_chain}")
    print()

    # ── Main encode pass ──────────────────────────────────────────────────────
    cmd = [
        FFMPEG_EXE,
        "-y",
        "-i", input_path,
        "-vn",                    # no video
        "-af", filter_chain,
        "-acodec", "pcm_s16le",   # 16-bit PCM — required by whisperx
        "-ac", "1",               # mono
        "-ar", "16000",           # 16 kHz — whisperx native sample rate
        output_path,
    ]

    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        if result.returncode != 0:
            print("[ERROR] FFmpeg failed:")
            print(result.stderr[-3000:])
            _suggest_fix(result.stderr)
            sys.exit(1)

        size_mb  = os.path.getsize(output_path) / (1024 * 1024)
        duration = _parse_duration(result.stderr)
        mode_tag = "two-pass" if measured else "single-pass"
        print(
            f"\n[OK] Done ({mode_tag} loudnorm).  "
            f"Size: {size_mb:.1f} MB  |  Duration: {duration or 'unknown'}"
        )
        print(f"\n>>> Next step: python 2_transcribe_diarize.py {output_path}")

    except FileNotFoundError:
        print(f"[ERROR] FFmpeg not found at: {FFMPEG_EXE}")
        print("        Update FFMPEG_EXE at the top of this script, or add ffmpeg to PATH.")
        sys.exit(1)


def _parse_duration(stderr: str) -> str | None:
    match = re.search(r"Duration:\s*(\d{2}:\d{2}:\d{2})", stderr)
    return match.group(1) if match else None


def _suggest_fix(stderr: str) -> None:
    hints = {
        "soxr":      (
            "[HINT] SoXR not available in this FFmpeg build.\n"
            "       In build_filter_chain(), replace the aresample line with:\n"
            "           'aresample=16000'\n"
            "       Or install a full FFmpeg build that includes libsoxr."
        ),
        "anlmdn":    (
            "[HINT] anlmdn requires FFmpeg 4.4+. "
            "Remove 'anlmdn=...' from PRE_LOUDNORM_FILTERS."
        ),
        "loudnorm":  (
            "[HINT] loudnorm not found. Use a full FFmpeg build, not a lite/static version."
        ),
        "equalizer": (
            "[HINT] equalizer filter missing. "
            "Remove 'equalizer=...' from PRE_LOUDNORM_FILTERS."
        ),
        "compand":   (
            "[HINT] compand filter missing. "
            "Remove 'compand=...' from PRE_LOUDNORM_FILTERS."
        ),
    }
    for keyword, hint in hints.items():
        if keyword in stderr and "No such" in stderr:
            print()
            print(hint)
            return


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python 1_extract_audio.py <input_video.mp4> [output_audio.wav]")
        sys.exit(1)

    input_video = sys.argv[1]
    output_wav  = (
        sys.argv[2] if len(sys.argv) >= 3
        else os.path.splitext(os.path.basename(input_video))[0] + "_clean.wav"
    )

    extract_and_denoise(input_video, output_wav)
