"""
3_generate_mom.py  [v4 — Google Docs + TXT export]
---------------------------------------------------
Step 3 of 4: Generate Meeting Minutes from the transcript.

Usage:
    python 3_generate_mom.py [transcript.txt] [output_mom.txt]

Requirements:
    pip install ollama google-api-python-client google-auth-httplib2 google-auth-oauthlib
    ollama pull llama3.1:8b
    ollama serve   ← keep running in a separate terminal
"""

import sys
import os
from pathlib import Path
import ollama

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

# ─── CONFIG ──────────────────────────────────────────────────────────────────
OLLAMA_MODEL         = "llama3.1:8b"
TRANSCRIPT_FILE      = "transcript.txt"
OUTPUT_FILE          = "mom_summary.txt"
NUM_CTX              = 8192
MAX_TRANSCRIPT_WORDS = 5000
CONSULTING_FIRM_NAME = "180 Degrees Consulting IIT Kharagpur"

# Use absolute paths so the script finds the credentials no matter where you run it from
SCRIPT_DIR              = Path(__file__).parent.absolute()
GOOGLE_CREDENTIALS_FILE = str(SCRIPT_DIR / "credentials.json")
GOOGLE_TOKEN_FILE       = str(SCRIPT_DIR / "token.json")
SCOPES = ["https://www.googleapis.com/auth/documents"]
# ─────────────────────────────────────────────────────────────────────────────


SYSTEM_PROMPT = """\
You are a senior operational consultant with 20 years of experience writing \
engagement documentation for strategy and operations projects. \
You write in plain, direct English — no buzzwords, no filler, no corporate nonsense. \
You never write "synergize", "leverage", "it was discussed that", "the team aligned on", \
"going forward", or any similar filler. Every sentence carries a specific fact. \
You write the way a sharp senior partner would — clear, human, and professional.
- DO NOT use Markdown formatting (no **, *, #, or bullet symbols like "*").
- Use plain text with clean section titles and hyphen (-) bullet points only.
- Output must be directly readable in Google Docs without formatting issues.
"""


MOM_TEMPLATE = """\
Minutes of Meeting (MoM)

Client Company: [Client Company]
Date: [date]
Time: [time]
Mode: [In-person / Video / Phone]

--------------------------------------------------

COMPANY OVERVIEW

What they do:
[description]

Scale:
[size if mentioned]

Current context:
[context]

--------------------------------------------------

OPERATIONAL MODEL

Core delivery process:
[details]

Key functions discussed:
[details]

Systems and tools:
[details]

Organisational structure:
[details]

--------------------------------------------------

PAIN POINTS AND BOTTLENECKS

- [Pain point]: [explanation]

Root causes:
[details]

--------------------------------------------------

KEY DISCUSSION POINTS

- [Topic]: [summary]

--------------------------------------------------

DECISIONS MADE

- [Decision]

--------------------------------------------------

ACTION ITEMS

- [Action] — Owner: [name] — Due: [date]

--------------------------------------------------

NEXT STEPS

Next meeting:
[details]

Materials to be shared:
[details]

--------------------------------------------------

CONSULTANT NOTES

[observations]
"""

def trim_transcript_if_needed(text: str, max_words: int) -> tuple[str, bool]:
    words = text.split()
    if len(words) <= max_words:
        return text, False

    keep_start = int(max_words * 0.6)
    keep_end = max_words - keep_start
    trimmed = (
        " ".join(words[:keep_start])
        + "\n\n[... middle section trimmed to fit context window ...]\n\n"
        + " ".join(words[-keep_end:])
    )
    return trimmed, True


def call_ollama(messages: list[dict], num_predict: int = 1024) -> str:
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=messages,
        options={
            "temperature": 0.25,
            "num_predict": num_predict,
            "num_ctx": NUM_CTX,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
        },
    )
    return response["message"]["content"].strip()


def get_google_docs_service():
    creds = None

    if os.path.exists(GOOGLE_TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(GOOGLE_TOKEN_FILE, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(GOOGLE_CREDENTIALS_FILE):
                raise FileNotFoundError(
                    f"\n\n[ERROR] Missing File: {GOOGLE_CREDENTIALS_FILE}\n"
                    "Google Docs requires an authentication file to upload documents.\n"
                    "1. Go to https://console.cloud.google.com/\n"
                    "2. Create a project and enable 'Google Docs API'.\n"
                    "3. Go to APIs & Services > Credentials > Create 'OAuth client ID' (Desktop app).\n"
                    "4. Download the JSON file, rename it exactly to 'credentials.json', and put it in this folder.\n"
                )
            
            print("\n[INFO] Authenticating with Google via browser...")
            flow = InstalledAppFlow.from_client_secrets_file(GOOGLE_CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)

        with open(GOOGLE_TOKEN_FILE, "w", encoding="utf-8") as token_file:
            token_file.write(creds.to_json())

    return build("docs", "v1", credentials=creds)


def export_to_google_doc(title: str, content: str) -> str:
    service = get_google_docs_service()

    doc = service.documents().create(body={"title": title}).execute()
    doc_id = doc["documentId"]

    service.documents().batchUpdate(
        documentId=doc_id,
        body={
            "requests": [
                {
                    "insertText": {
                        "location": {"index": 1},
                        "text": content,
                    }
                }
            ]
        },
    ).execute()

    return f"https://docs.google.com/document/d/{doc_id}/edit"


def generate_mom(transcript_path: str, output_path: str) -> None:
    if not os.path.isfile(transcript_path):
        print(f"[ERROR] Transcript not found: {transcript_path}")
        sys.exit(1)

    with open(transcript_path, "r", encoding="utf-8") as f:
        raw_transcript = f.read().strip()

    if not raw_transcript:
        print("[ERROR] Transcript is empty.")
        sys.exit(1)

    transcript, was_trimmed = trim_transcript_if_needed(raw_transcript, MAX_TRANSCRIPT_WORDS)

    if was_trimmed:
        original_words = len(raw_transcript.split())
        print(f"[WARN] Transcript is {original_words:,} words — exceeds {MAX_TRANSCRIPT_WORDS:,} limit.")
        print(f"[WARN] Middle section trimmed. Raise NUM_CTX + MAX_TRANSCRIPT_WORDS for full coverage.")
    else:
        print(f"[INFO] Transcript : {len(transcript.split()):,} words — fits in context window.")

    print(f"[INFO] Model      : {OLLAMA_MODEL}  |  num_ctx: {NUM_CTX}")

    print("\n[1/2] Grounding pass — extracting facts, bottlenecks, and operational context...")

    grounding_prompt = f"""<transcript>
{transcript}
</transcript>

Read the full transcript above carefully, including the middle sections.

Extract and list the following. If something is not mentioned, write "Not found" — do not guess.

1. Names of all participants, their companies, and their roles
2. Meeting date and time (only if explicitly stated)
3. What the client company does and how large they are (if mentioned)
4. How their operations work — processes, tools, teams, structure (anything said)
5. Pain points, bottlenecks, or problems they described — be specific, include any numbers or timelines mentioned
6. Main topics discussed (max 8 bullet points)
7. Any decisions made
8. Action items with owners
9. Anything agreed for next steps or follow-up

Be precise. Only write what the transcript actually says. No inference, no elaboration."""

    grounding_output = call_ollama(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": grounding_prompt},
        ],
        num_predict=800,
    )

    print(f"[1/2] Grounding complete — {len(grounding_output.split())} words of extracted facts.")

    print("[2/2] Writing Meeting Minutes...")

    mom_prompt = f"""Here are the verified facts extracted from the meeting transcript:

{grounding_output}

---

<transcript>
{transcript}
</transcript>

---

Now write the formal Meeting Minutes using the template below.

Use the verified facts above to fill in all fields — names, roles, companies, dates, operational details,
pain points, and action items. Do not invent or infer anything not in the transcript.

PREFERRED FORMAT:
{MOM_TEMPLATE}

WRITING RULES (non-negotiable):
- Fill in every section with real content from the transcript. No placeholders in the final output.
- If a section has no content from the transcript (e.g. Operational Model was not discussed),
  write "Not discussed in this meeting" under that section heading — do not delete the heading.
- If date/time was not stated, write "Not specified".
- Plain, direct English only. No AI-speak, no filler phrases.
- If this is an informal meeting (standup, quick check-in), keep the structure but trim
  sections that genuinely don't apply. The goal is a document someone would actually send to a colleague.
- The Consultant's Notes section is for internal use — write anything that would help the next
  person reading this file understand context, risk, or opportunity that the structured sections don't capture.

Write the MoM now:"""

    mom_text = call_ollama(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": mom_prompt},
        ],
        num_predict=1800,
    )

    # Save TXT
    txt_path = Path(output_path)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(mom_text)

    print(f"\n[OK] TXT saved → {txt_path}  ({len(mom_text.split())} words)")

    # Save Google Doc
    doc_title = txt_path.stem.replace("_", " ").title()
    try:
        google_doc_url = export_to_google_doc(doc_title, mom_text)
        print(f"[OK] Google Doc created → {google_doc_url}")
    except Exception as e:
        print(f"[WARN] Google Docs export failed: {e}")

    print(f"\n>>> Next step: python 4_generate_crm.py transcript.txt")


if __name__ == "__main__":
    generate_mom(
        transcript_path=sys.argv[1] if len(sys.argv) >= 2 else TRANSCRIPT_FILE,
        output_path=sys.argv[2] if len(sys.argv) >= 3 else OUTPUT_FILE,
    )
