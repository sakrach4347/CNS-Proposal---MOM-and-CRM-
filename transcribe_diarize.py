"""
Generic transcription + diarization script.

Step 2 of 4: Transcribe audio and label each line with its speaker.

Usage:
    python 2_transcribe_diarize.py <input_audio.wav> [output_transcript.txt]

What this version changes:
  - Removes hardcoded proper nouns from the transcription prompt.
  - Removes hardcoded post-processing substitutions.
  - Keeps all fixes optional through external files only.
  - Produces a plain, general transcript suitable for reusable pipelines.

Requirements:
    pip install whisperx torch torchaudio speechbrain scikit-learn
"""

from __future__ import annotations

import sys
import os
import gc
import re
import json

# ── Windows: make sure FFmpeg DLL is visible to Python ───────────────────────
_FFMPEG_BIN = r"C:\ffmpeg\bin"  # adjust or remove if ffmpeg is on PATH
if os.name == "nt" and os.path.isdir(_FFMPEG_BIN):
    try:
        os.add_dll_directory(_FFMPEG_BIN)
    except AttributeError:
        pass
# ─────────────────────────────────────────────────────────────────────────────

import torch
import whisperx


# ═════════════════════════════════════════════════════════════════════════════
#  USER CONFIG
# ═════════════════════════════════════════════════════════════════════════════

# Leave empty for a fully general transcription run.
# You can optionally put domain-specific nouns here when you actually need them.
INITIAL_PROMPT = ""

# Optional file containing extra vocabulary hints, one line or JSON list.
# Set to None to disable external hints.
VOCAB_HINTS_FILE: str | None = None

# Optional substitutions loaded from a JSON file with {"wrong": "right"} pairs.
# Leave empty by default so the transcript stays general and unforced.
WORD_SUBSTITUTIONS: dict[str, str] = {}

# Optional file containing extra substitutions.
SUBSTITUTIONS_FILE: str | None = "word_substitutions.json"

# ═════════════════════════════════════════════════════════════════════════════
#  WHISPER / DIARIZATION CONFIG
# ═════════════════════════════════════════════════════════════════════════════

WHISPER_MODEL = "medium"
COMPUTE_TYPE = "int8"    # "int8" (faster) or "float32" (slightly more accurate)
BATCH_SIZE = 1              # keep at 1 for CPU
LANGUAGE = None             # None = auto-detect; "en" to force English
MIN_SPEAKERS = 1
MAX_SPEAKERS = 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Merge consecutive same-speaker segments closer than this many seconds.
MERGE_GAP_SECONDS = 1.5

# Path to optional speaker name map (produced by 2b_map_speakers.py)
SPEAKER_NAMES_FILE = "speaker_names.json"
# ─────────────────────────────────────────────────────────────────────────────


# ─── Helpers ─────────────────────────────────────────────────────────────────

def load_speaker_names() -> dict[str, str]:
    """Load SPEAKER_XX → real name mapping if the file exists."""
    if os.path.isfile(SPEAKER_NAMES_FILE):
        with open(SPEAKER_NAMES_FILE, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        print(f"[INFO] Loaded speaker name map: {mapping}")
        return mapping
    return {}


def _load_vocab_hints_from_file(path: str) -> str:
    """
    Load optional vocabulary hints from a text file or JSON list.
    Returns a comma-separated string suitable for Whisper's initial_prompt.
    """
    if not os.path.isfile(path):
        return ""

    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()

    if not raw:
        return ""

    # JSON list support: ["Alice", "Bob", ...]
    if raw.startswith("["):
        try:
            items = json.loads(raw)
            if isinstance(items, list):
                return ", ".join(str(x).strip() for x in items if str(x).strip())
        except json.JSONDecodeError:
            pass

    # Otherwise treat as plain text: one item per line or comma-separated text
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) > 1:
        return ", ".join(lines)
    return raw


def build_initial_prompt() -> str:
    """
    Construct the initial prompt from the configured string plus optional file.
    Kept empty by default for general pipelines.
    """
    parts: list[str] = []

    if INITIAL_PROMPT.strip():
        parts.append(INITIAL_PROMPT.strip())

    if VOCAB_HINTS_FILE:
        hints = _load_vocab_hints_from_file(VOCAB_HINTS_FILE)
        if hints:
            parts.append(hints)

    # Remove duplicates while keeping order.
    seen = set()
    unique_parts = []
    for part in parts:
        if part not in seen:
            seen.add(part)
            unique_parts.append(part)

    return ", ".join(unique_parts)


def load_substitutions() -> dict[str, str]:
    """
    Merge WORD_SUBSTITUTIONS (hardcoded above) with any entries from
    SUBSTITUTIONS_FILE (if it exists). File entries take precedence.
    """
    subs = dict(WORD_SUBSTITUTIONS)
    if SUBSTITUTIONS_FILE and os.path.isfile(SUBSTITUTIONS_FILE):
        with open(SUBSTITUTIONS_FILE, "r", encoding="utf-8") as f:
            extra = json.load(f)
        if isinstance(extra, dict):
            subs.update(extra)
            print(f"[INFO] Loaded {len(extra)} substitution(s) from {SUBSTITUTIONS_FILE}")
        else:
            print(f"[WARN] {SUBSTITUTIONS_FILE} does not contain a JSON object. Ignoring it.")
    if subs:
        print(f"[INFO] Active substitutions ({len(subs)}):")
        for wrong, right in subs.items():
            print(f"         '{wrong}'  →  '{right}'")
    return subs


def apply_substitutions(text: str, subs: dict[str, str]) -> str:
    """
    Replace all occurrences of each wrong phrase (case-insensitive) with the
    correct phrase. Longer keys are applied first.
    """
    for wrong in sorted(subs, key=len, reverse=True):
        right = subs[wrong]
        text = re.sub(re.escape(wrong), right, text, flags=re.IGNORECASE)
    return text


def merge_consecutive_segments(segments: list, gap_threshold: float) -> list:
    """
    Join consecutive segments from the same speaker if the gap between them
    is below gap_threshold seconds.
    """
    if not segments:
        return segments

    merged = [segments[0].copy()]

    for seg in segments[1:]:
        prev = merged[-1]
        same_speaker = seg.get("speaker") == prev.get("speaker")
        gap = seg.get("start", 0) - prev.get("end", 0)

        if same_speaker and gap <= gap_threshold:
            prev["end"] = seg["end"]
            prev["text"] = prev["text"].rstrip() + " " + seg["text"].lstrip()
        else:
            merged.append(seg.copy())

    return merged


def _fmt(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


# ─── Main pipeline ────────────────────────────────────────────────────────────

def transcribe_and_diarize(audio_path: str, output_path: str) -> None:
    if not os.path.isfile(audio_path):
        print(f"[ERROR] Audio file not found: {audio_path}")
        sys.exit(1)

    speaker_names = load_speaker_names()
    substitutions = load_substitutions()
    initial_prompt = build_initial_prompt()

    print(f"\n[INFO] Device        : {DEVICE}")
    print(f"[INFO] Model         : {WHISPER_MODEL}  |  compute_type: {COMPUTE_TYPE}")
    print(f"[INFO] Audio file    : {audio_path}")
    if initial_prompt:
        print(f"[INFO] Initial prompt: {initial_prompt[:120]}{'...' if len(initial_prompt) > 120 else ''}")
    else:
        print("[INFO] Initial prompt: <empty>")
    print()

    # ── STAGE 1 : Transcription ───────────────────────────────────────────────
    print("[1/3] Loading Whisper model...")
    model = whisperx.load_model(
        WHISPER_MODEL,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
        language=LANGUAGE,
        asr_options={
            "initial_prompt": initial_prompt,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.6,
            "compression_ratio_threshold": 2.4,
            "log_prob_threshold": -1.0,
        }
    )

    print("[1/3] Transcribing audio...")
    audio = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, batch_size=BATCH_SIZE)

    detected_language = result.get("language", "unknown")
    print(f"[1/3] Language detected: {detected_language}  |  {len(result.get('segments', []))} raw segments")

    del model
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    print("[1/3] Transcription complete. Memory flushed.\n")

    # ── STAGE 2 : Word-level alignment ───────────────────────────────────────
    print("[2/3] Loading alignment model...")
    align_model, align_metadata = whisperx.load_align_model(
        language_code=detected_language,
        device=DEVICE,
    )

    print("[2/3] Aligning transcript...")
    result = whisperx.align(
        result["segments"],
        align_model,
        align_metadata,
        audio,
        DEVICE,
        return_char_alignments=False,
    )

    del align_model, align_metadata
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    print("[2/3] Alignment complete. Memory flushed.\n")

    # ── STAGE 3 : Speaker diarization ────────────────────────────────────────
    print("[3/3] Running speaker diarization (SpeechBrain)...")

    import numpy as np
    from sklearn.cluster import AgglomerativeClustering
    from speechbrain.inference.speaker import EncoderClassifier

    encoder = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=os.path.join(os.path.expanduser("~"), ".cache", "speechbrain"),
        run_opts={"device": DEVICE},
    )

    segments = result.get("segments", [])
    SR = 16000

    if not segments:
        print("[WARN] No segments to diarize.")
    else:
        embeddings = []
        valid_indices = []

        for i, seg in enumerate(segments):
            start_sample = int(seg.get("start", 0) * SR)
            end_sample = int(seg.get("end", 0) * SR)

            if end_sample - start_sample < int(0.3 * SR):
                continue

            chunk = audio[start_sample:end_sample]
            chunk_tensor = torch.tensor(chunk).unsqueeze(0)

            with torch.no_grad():
                emb = encoder.encode_batch(chunk_tensor)

            embeddings.append(emb.squeeze().cpu().numpy())
            valid_indices.append(i)

        if len(embeddings) < 2:
            for seg in segments:
                seg["speaker"] = "SPEAKER_00"
            print("[WARN] Too few segments for clustering — all labelled SPEAKER_00.")
        else:
            X = np.stack(embeddings)

            clustering = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=0.65,
                metric="cosine",
                linkage="average",
            )
            labels = clustering.fit_predict(X)
            labels = np.clip(labels, 0, MAX_SPEAKERS - 1)

            for seg in segments:
                seg["speaker"] = "UNKNOWN"

            for idx, label in zip(valid_indices, labels):
                segments[idx]["speaker"] = f"SPEAKER_{label:02d}"

            n_found = len(set(labels))
            print(f"[3/3] Detected {n_found} speaker(s) across {len(valid_indices)} segments.")

    result["segments"] = segments

    del encoder
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    print("[3/3] Diarization complete. Memory fully flushed.\n")

    # ── Post-process : merge fragments ───────────────────────────────────────
    segments = result.get("segments", [])
    pre_merge_count = len(segments)
    segments = merge_consecutive_segments(segments, MERGE_GAP_SECONDS)
    print(f"[INFO] Segment merge: {pre_merge_count} → {len(segments)} (removed {pre_merge_count - len(segments)} fragments)")

    # ── Post-process : word substitutions ────────────────────────────────────
    if substitutions:
        fix_count = 0
        for seg in segments:
            original = seg.get("text", "")
            fixed = apply_substitutions(original, substitutions)
            if fixed != original:
                seg["text"] = fixed
                fix_count += 1
        print(f"[INFO] Word substitutions applied to {fix_count} segment(s).")

    # ── Post-process : speaker name substitution ──────────────────────────────
    if speaker_names:
        for seg in segments:
            raw_label = seg.get("speaker", "UNKNOWN")
            seg["speaker"] = speaker_names.get(raw_label, raw_label)

    # ── Write transcript ──────────────────────────────────────────────────────
    print(f"[INFO] Writing transcript → {output_path}")
    if not segments:
        print("[WARN] No segments found. Audio may be silent or too short.")

    with open(output_path, "w", encoding="utf-8") as f:
        current_speaker = None
        for seg in segments:
            speaker = seg.get("speaker", "UNKNOWN")
            start = seg.get("start", 0.0)
            end = seg.get("end", 0.0)
            text = seg.get("text", "").strip()

            if not text:
                continue

            if speaker != current_speaker:
                f.write("\n")
                current_speaker = speaker

            ts = f"[{_fmt(start)} --> {_fmt(end)}]"
            f.write(f"{speaker} {ts}: {text}\n")

    unique_speakers = len({s.get("speaker", "UNKNOWN") for s in segments})
    print(f"\n[OK] Saved: {len(segments)} segments, {unique_speakers} speaker(s)  →  {output_path}")
    print("\n>>> Optional : python 2b_map_speakers.py  (rename SPEAKER_XX to real names)")
    print(f">>> Next step: python 3_generate_mom.py {output_path}")


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python 2_transcribe_diarize.py <audio.wav> [transcript.txt]")
        sys.exit(1)

    transcribe_and_diarize(
        audio_path=sys.argv[1],
        output_path=sys.argv[2] if len(sys.argv) >= 3 else "transcript.txt",
    )
