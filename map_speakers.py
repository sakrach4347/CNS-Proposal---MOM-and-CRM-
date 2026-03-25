"""
2b_map_speakers.py  [NEW UTILITY]
----------------------------------
Optional step between Step 2 and Step 3.

Reads transcript.txt, finds all SPEAKER_XX labels, and lets you type
a real name for each one. Saves the mapping to speaker_names.json
and rewrites the transcript with real names in place.

Usage:
    python 2b_map_speakers.py [transcript.txt]

Why this matters:
    An MoM that says "SPEAKER_02 agreed to send the proposal" is useless.
    One that says "Rahul agreed to send the proposal" is ready to share.
    The LLM also extracts tasks and decisions far more accurately when
    it sees real names — it stops treating pronoun references as ambiguous.

This does not re-run any model. It is just a text substitution utility.
"""

import sys
import os
import json
import re


SPEAKER_NAMES_FILE = "speaker_names.json"


def extract_speakers(transcript_path: str) -> list[str]:
    """Pull every unique SPEAKER_XX label from the transcript."""
    with open(transcript_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Match SPEAKER_00, SPEAKER_01 ... SPEAKER_99
    labels = sorted(set(re.findall(r"SPEAKER_\d{2}", content)))
    return labels


def apply_names(transcript_path: str, mapping: dict) -> None:
    """Replace speaker labels in the transcript file with real names."""
    with open(transcript_path, "r", encoding="utf-8") as f:
        content = f.read()

    for label, name in mapping.items():
        content = content.replace(label, name)

    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(content)


def map_speakers(transcript_path: str) -> None:
    if not os.path.isfile(transcript_path):
        print(f"[ERROR] Transcript not found: {transcript_path}")
        sys.exit(1)

    speakers = extract_speakers(transcript_path)

    if not speakers:
        print("[INFO] No SPEAKER_XX labels found in transcript.")
        print("       Either diarization already used real names, or Step 2 hasn't run yet.")
        sys.exit(0)

    print(f"\nFound {len(speakers)} speaker(s) in {transcript_path}:\n")

    # Show a short preview of what each speaker said for context
    with open(transcript_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    mapping = {}

    for label in speakers:
        # Find a sample line from this speaker
        sample = next(
            (l.strip() for l in lines if l.startswith(label)),
            "(no sample found)"
        )
        # Trim long samples
        if len(sample) > 100:
            sample = sample[:100] + "..."

        print(f"  {label}")
        print(f"  Sample: \"{sample}\"")
        name = input(f"  Enter real name (or press Enter to keep '{label}'): ").strip()
        print()

        mapping[label] = name if name else label

    # Save the mapping for use by steps 3 and 4
    with open(SPEAKER_NAMES_FILE, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)

    print(f"[OK] Saved name map → {SPEAKER_NAMES_FILE}")

    # Ask before modifying the transcript in place
    rewrite = input("Rewrite transcript.txt with real names now? [Y/n]: ").strip().lower()
    if rewrite in ("", "y", "yes"):
        apply_names(transcript_path, mapping)
        print(f"[OK] Transcript rewritten with real names.")
    else:
        print("[INFO] Transcript not modified. Steps 3 and 4 will still use the name map.")

    print(f"\n>>> Next step: python 3_generate_mom.py {transcript_path}")


if __name__ == "__main__":
    transcript_path = sys.argv[1] if len(sys.argv) >= 2 else "transcript.txt"
    map_speakers(transcript_path)