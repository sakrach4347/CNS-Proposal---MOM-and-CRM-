"""
4_generate_crm.py [combined and repaired]
------------------------------------------
Generate a CRM worklist from a transcript.

Usage:
    python 4_generate_crm.py [transcript.txt] [crm_worklist.csv] [crm_worklist.xlsx]

Dependencies:
    pip install ollama pandas openpyxl sentence-transformers
    ollama serve
"""

import gc
import json
import os
import re
import sys
from difflib import SequenceMatcher

import ollama
import pandas as pd


# ─── CONFIG ──────────────────────────────────────────────────────────────────
OLLAMA_MODEL = "llama3.1:8b"
TRANSCRIPT_FILE = "transcript.txt"
OUTPUT_CSV = "crm_worklist.csv"
OUTPUT_XLSX = "crm_worklist.xlsx"
SPEAKER_NAMES_FILE = "speaker_names.json"
MOM_LINK_FILE = "mom_link.txt"
MOM_FILE = "mom_summary.md"

CHUNK_WORDS = 1000
OVERLAP_TURNS = 2
NUM_CTX = 8192
SEMANTIC_THRESHOLD = 0.85
# ─────────────────────────────────────────────────────────────────────────────


METADATA_SCHEMA = """{
  "name_of_company":     "client or prospect company name — look for introductions, 'our company', 'your company', letterhead mentions",
  "name_of_poc":         "client-side point of contact — name and role (e.g. Ravi Sharma – COO). The person from the client side.",
  "eh_name":             "engagement head — the consultant or internal account owner running this meeting.",
  "date_of_meeting":     "meeting date if explicitly stated, else null",
  "phase":               "Discovery | Proposal | Negotiation | Implementation | Closed | Unknown",
  "next_follow_up_date": "follow-up date or timeframe if explicitly mentioned, else null",
  "one_line_summary":    "A detailed 50 to 100 word summary of the meeting. Explain what the meeting was about, the main bottlenecks, and context. CRITICAL: You MUST use the exact 'name_of_company' and 'name_of_poc' you extracted above.",
  "num_speakers":        "integer count of unique speakers detected in the transcript"
}"""

JSON_SCHEMA = """{
  "tasks": [
    {
      "action_required":     "concrete action item — [who] will [do what] by [when if stated]",
      "next_follow_up_date": "follow-up date if stated in this chunk, else null"
    }
  ]
}"""

CRM_COLUMNS = [
    "name_of_company",
    "name_of_poc",
    "eh_name",
    "date_of_meeting",
    "action_required",
    "one_line_summary",
    "phase",
    "next_follow_up_date",
    "mom_attached",
]

CRM_HEADERS = {
    "name_of_company": "Name of Company",
    "name_of_poc": "Name of POC",
    "eh_name": "EH Name",
    "date_of_meeting": "Date of Meeting",
    "action_required": "Action Required",
    "one_line_summary": "1 Line Summary",
    "phase": "Phase",
    "next_follow_up_date": "Next Follow Up Date",
    "mom_attached": "MOM Attached",
}

PHASE_COLOURS = {
    "Discovery": "E8F4FD",
    "Proposal": "FFF9E6",
    "Negotiation": "FFF2CC",
    "Implementation": "E6F4EA",
    "Closed": "E8E8E8",
}


def _default_metadata() -> dict:
    return {
        "name_of_company": "—",
        "name_of_poc": "—",
        "eh_name": "—",
        "date_of_meeting": "—",
        "phase": "Unknown",
        "next_follow_up_date": "—",
        "one_line_summary": "—",
        "num_speakers": 2,
    }


def load_mom_link() -> str:
    """Return the Google Docs link for the MoM if available."""
    candidates = [MOM_LINK_FILE, MOM_FILE]
    url_pattern = re.compile(r"https://docs\.google\.com/document/d/[A-Za-z0-9_-]+/edit")

    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().strip()
        except Exception:
            continue

        if not content:
            continue

        match = url_pattern.search(content)
        if match:
            return match.group(0)

        if content.startswith("https://docs.google.com/document/"):
            return content

        # If the file contains the full MoM text, do not embed it in CRM.
        # Keep the column as a link-only field.
    return "MOM link not found"


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text)
    return text.strip()


def _safe_json_loads(text: str):
    text = _strip_code_fences(text)
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group())
        raise


def parse_turns(transcript_text: str) -> list[str]:
    """
    Split transcript into turn-like chunks.

    Supports:
    - SPEAKER_00: ...
    - Name: ...
    - fallback to paragraph blocks
    """
    text = transcript_text.strip()
    if not text:
        return []

    speaker_pattern = re.compile(
        r"(?m)^(?:"
        r"SPEAKER_\d+"
        r"|[A-Z][A-Za-z0-9 .'\-]{0,60}"
        r")\s*:\s*"
    )
    if speaker_pattern.search(text):
        parts = speaker_pattern.split(text)
        labels = speaker_pattern.findall(text)
        turns = []
        for label, content in zip(labels, parts[1:]):
            turn = f"{label.strip()} {content.strip()}".strip()
            if turn:
                turns.append(turn)
        if turns:
            return turns

    # Fallback: split by blank lines
    return [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]


def chunk_by_turns(turns: list[str], chunk_words: int, overlap_turns: int) -> list[str]:
    if not turns:
        return []

    chunks = []
    current = []
    current_words = 0

    for turn in turns:
        turn_words = len(turn.split())

        if current and current_words + turn_words > chunk_words:
            chunks.append("\n\n".join(current).strip())
            if overlap_turns > 0:
                current = current[-overlap_turns:]
                current_words = sum(len(t.split()) for t in current)
            else:
                current = []
                current_words = 0

        current.append(turn)
        current_words += turn_words

    if current:
        chunks.append("\n\n".join(current).strip())

    return chunks


def extract_meeting_metadata(transcript_text: str) -> dict:
    prompt = f"""Read this meeting transcript carefully.

Extract the following meeting-level facts and return ONLY a valid JSON object.
No explanation, no markdown, no preamble.

Schema:
{METADATA_SCHEMA}

Rules:
- "name_of_company": If two companies are present, use the CLIENT company, not the consulting firm.
- "name_of_poc": The person on the client side. Not the consultant.
- "eh_name": The person leading the meeting from the consulting / service side.
- "phase": Base this on the conversation tone and content. First discussion of problems = Discovery.
- "one_line_summary": Write a detailed paragraph (~100 words). It MUST explain the bottlenecks and what concretely moved forward. It MUST use the correct Company name and POC name exactly as extracted above.
- "num_speakers": Count distinct speaker labels (SPEAKER_00, SPEAKER_01, or real names).

Transcript:
\"\"\"
{transcript_text[:6000]}
\"\"\"

JSON:"""

    meta = _default_metadata()
    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={
                "temperature": 0.1,
                "num_predict": 600,
                "num_ctx": NUM_CTX,
            },
        )
        raw = response["message"]["content"]
        cleaned = _strip_code_fences(raw)
        data = _safe_json_loads(cleaned)
        if isinstance(data, dict):
            meta.update({k: v for k, v in data.items() if k in meta or k == "num_speakers"})
    except Exception as e:
        print(f"[WARN] Metadata extraction failed: {e}")

    # Normalize values
    for key in ["name_of_company", "name_of_poc", "eh_name", "date_of_meeting", "phase", "next_follow_up_date", "one_line_summary"]:
        if not meta.get(key):
            meta[key] = "—"
    if not isinstance(meta.get("num_speakers"), int):
        try:
            meta["num_speakers"] = int(meta.get("num_speakers", 2))
        except Exception:
            meta["num_speakers"] = 2

    return meta


def query_ollama(chunk_text: str) -> list[dict]:
    prompt = f"""Read the transcript chunk and extract only concrete action items.

Return ONLY valid JSON matching this schema:
{JSON_SCHEMA}

Rules:
- Include only actionable tasks.
- Keep each action brief but specific.
- If a follow-up date is stated, include it; otherwise null.
- Return an empty tasks array if none are present.

Transcript chunk:
\"\"\"
{chunk_text}
\"\"\"

JSON:"""

    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={
                "temperature": 0.1,
                "num_predict": 500,
                "num_ctx": NUM_CTX,
            },
        )
        raw = response["message"]["content"]
        cleaned = _strip_code_fences(raw)
        data = _safe_json_loads(cleaned)
        if isinstance(data, dict) and isinstance(data.get("tasks"), list):
            return data["tasks"]
    except Exception:
        pass

    # Fallback: try to salvage action_required strings from raw output
    try:
        print("    [WARN] JSON parse failed — regex fallback active.")
    except Exception:
        pass
    tasks = []
    for t in re.findall(r'"action_required"\s*:\s*"([^"]{10,})"', raw if 'raw' in locals() else ""):
        tasks.append({"action_required": t, "next_follow_up_date": None})
    return tasks


def semantic_deduplicate(tasks: list[dict], threshold: float) -> list[dict]:
    try:
        from sentence_transformers import SentenceTransformer, util
    except ImportError:
        print("[WARN] sentence-transformers not installed — using SequenceMatcher fallback.")
        return _sequence_matcher_dedup(tasks, threshold)

    if not tasks:
        return tasks

    descriptions = [t.get("action_required", "") for t in tasks]
    print("    [Dedup] Loading all-MiniLM-L6-v2 (CPU)...")
    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    embeddings = model.encode(descriptions, convert_to_tensor=True, show_progress_bar=False)

    keep = [True] * len(tasks)
    for i in range(len(tasks)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(tasks)):
            if not keep[j]:
                continue
            if float(util.cos_sim(embeddings[i], embeddings[j])) >= threshold:
                keep[j] = False

    del model
    gc.collect()
    return [t for t, k in zip(tasks, keep) if k]


def _sequence_matcher_dedup(tasks: list[dict], threshold: float) -> list[dict]:
    unique = []
    for candidate in tasks:
        c = candidate.get("action_required", "").lower()
        is_dup = any(
            SequenceMatcher(None, c, u.get("action_required", "").lower()).ratio() >= threshold
            for u in unique
        )
        if not is_dup:
            unique.append(candidate)
    return unique


def generate_crm(transcript_path: str, output_csv: str, output_xlsx: str) -> None:
    if not os.path.isfile(transcript_path):
        print(f"[ERROR] Transcript not found: {transcript_path}")
        sys.exit(1)

    with open(transcript_path, "r", encoding="utf-8") as f:
        transcript_text = f.read().strip()

    if not transcript_text:
        print("[ERROR] Transcript is empty.")
        sys.exit(1)

    speaker_names = {}
    if os.path.isfile(SPEAKER_NAMES_FILE):
        try:
            with open(SPEAKER_NAMES_FILE, "r", encoding="utf-8") as f:
                speaker_names = json.load(f)
            print(f"[INFO] Speaker names loaded: {speaker_names}")
        except Exception as e:
            print(f"[WARN] Could not load speaker name map: {e}")
            speaker_names = {}

    unique_names = set()
    if isinstance(speaker_names, dict):
        unique_names = set(v for v in speaker_names.values() if isinstance(v, str) and v.strip())

    print("[0/2] Extracting meeting metadata (company, POC, EH, phase)...")
    meta = extract_meeting_metadata(transcript_text)

    if unique_names:
        row_cap = len(unique_names)
    else:
        row_cap = meta.get("num_speakers", 2)
    row_cap = max(int(row_cap), 1)

    if speaker_names:
        for field in ("name_of_poc", "eh_name"):
            meta[field] = speaker_names.get(meta[field], meta[field])

    print(f"    Company        : {meta['name_of_company']}")
    print(f"    POC            : {meta['name_of_poc']}")
    print(f"    EH             : {meta['eh_name']}")
    print(f"    Date           : {meta['date_of_meeting']}")
    print(f"    Phase          : {meta['phase']}")
    print(f"    Speakers       : {row_cap} unique people (forcing exactly {row_cap} row(s))")

    turns = parse_turns(transcript_text)
    chunks = chunk_by_turns(turns, CHUNK_WORDS, OVERLAP_TURNS)

    total_words = len(transcript_text.split())
    print(f"\n[1/2] Extracting action items...")
    print(f"[INFO] Transcript : {total_words:,} words | {len(turns)} turns | {len(chunks)} chunk(s)")
    print(f"[INFO] Model      : {OLLAMA_MODEL} | num_ctx: {NUM_CTX}")

    all_tasks = []
    for i, chunk in enumerate(chunks, start=1):
        wc = len(chunk.split())
        print(f"    [Chunk {i}/{len(chunks)}] {wc} words...", end=" ", flush=True)
        tasks = query_ollama(chunk)
        all_tasks.extend(tasks)
        print(f"→ {len(tasks)} action(s)")

    print(f"\n[INFO] Raw actions : {len(all_tasks)}")
    unique = semantic_deduplicate(all_tasks, SEMANTIC_THRESHOLD)
    print(f"[INFO] After dedup : {len(unique)}  ({len(all_tasks) - len(unique)} removed)")

    if len(unique) > row_cap:
        merged_tasks = []
        for i in range(row_cap):
            tasks_for_this_row = unique[i::row_cap]
            combined_action = "\n\n".join(
                t.get("action_required", "") for t in tasks_for_this_row if t.get("action_required")
            )
            followup = tasks_for_this_row[0].get("next_follow_up_date") if tasks_for_this_row else None
            merged_tasks.append(
                {
                    "action_required": combined_action or "—",
                    "next_follow_up_date": followup,
                }
            )
        unique = merged_tasks
    elif len(unique) < row_cap:
        while len(unique) < row_cap:
            unique.append({"action_required": "—", "next_follow_up_date": None})

    mom_link = load_mom_link()

    final_rows = []
    for task in unique:
        followup = task.get("next_follow_up_date") or meta["next_follow_up_date"] or "—"
        final_rows.append(
            {
                "name_of_company": meta["name_of_company"],
                "name_of_poc": meta["name_of_poc"],
                "eh_name": meta["eh_name"],
                "date_of_meeting": meta["date_of_meeting"],
                "action_required": task.get("action_required", "—"),
                "one_line_summary": meta["one_line_summary"],
                "phase": meta["phase"],
                "next_follow_up_date": followup,
                "mom_attached": mom_link,
            }
        )

    print(f"[2/2] Building output — exactly {len(final_rows)} row(s)")

    df = pd.DataFrame(final_rows)
    for col in CRM_COLUMNS:
        if col not in df.columns:
            df[col] = "—"
    df = df[CRM_COLUMNS].fillna("—")
    df = df.rename(columns=CRM_HEADERS)
    df.index = range(1, len(df) + 1)
    df.index.name = "#"

    df.to_csv(output_csv, encoding="utf-8")
    print(f"\n[OK] CSV   → {output_csv}")

    try:
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

        with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="CRM Worklist", index=True)
            ws = writer.sheets["CRM Worklist"]

            col_widths = {
                "A": 4,
                "B": 60,
                "C": 24,
                "D": 24,
                "E": 22,
                "F": 16,
                "G": 55,
                "H": 18,
                "I": 20,
                "J": 45,
            }
            for col_letter, width in col_widths.items():
                ws.column_dimensions[col_letter].width = width

            header_fill = PatternFill("solid", fgColor="1F4E79")
            thin_border = Border(
                bottom=Side(style="thin", color="CCCCCC"),
                right=Side(style="thin", color="CCCCCC"),
            )

            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF", size=10, name="Calibri")
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                cell.border = thin_border
            ws.row_dimensions[1].height = 32

            fill_alt = PatternFill("solid", fgColor="F2F7FC")
            fill_plain = PatternFill("solid", fgColor="FFFFFF")

            for row_idx, row in enumerate(ws.iter_rows(min_row=2, max_row=ws.max_row), start=2):
                phase_val = str(row[8].value or "").strip()
                phase_color = PHASE_COLOURS.get(phase_val)
                for cell in row:
                    if phase_color:
                        cell.fill = PatternFill("solid", fgColor=phase_color)
                    elif row_idx % 2 == 0:
                        cell.fill = fill_alt
                    else:
                        cell.fill = fill_plain
                    cell.alignment = Alignment(vertical="top", wrap_text=True)
                    cell.border = thin_border
                    cell.font = Font(size=9, name="Calibri")

                mom_cell = ws.cell(row=row_idx, column=10)
                if isinstance(mom_cell.value, str) and mom_cell.value.startswith("https://docs.google.com/document/"):
                    mom_cell.hyperlink = mom_cell.value
                    mom_cell.style = "Hyperlink"
                    mom_cell.alignment = Alignment(vertical="top", wrap_text=False)

            ws.freeze_panes = "C2"

        print(f"[OK] Excel → {output_xlsx}")
    except ImportError:
        print("[WARN] openpyxl not installed — Excel skipped. pip install openpyxl")
    except Exception as e:
        print(f"[WARN] Excel generation failed: {e}")

    print("\n>>> Pipeline complete.")
    print(f"    CRM Worklist       → {output_csv} / {output_xlsx}")


if __name__ == "__main__":
    generate_crm(
        transcript_path=sys.argv[1] if len(sys.argv) >= 2 else TRANSCRIPT_FILE,
        output_csv=sys.argv[2] if len(sys.argv) >= 3 else OUTPUT_CSV,
        output_xlsx=sys.argv[3] if len(sys.argv) >= 4 else OUTPUT_XLSX,
    )
