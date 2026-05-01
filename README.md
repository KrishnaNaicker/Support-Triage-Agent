# Support Triage Agent
### HackerRank Orchestrate — May 2026

A terminal-based AI support triage agent that handles tickets across three ecosystems — **HackerRank**, **Claude**, and **Visa** — using a safety-first five-stage pipeline grounded entirely in the provided corpus.

---

## Approach

Most triage systems attempt to answer first and escalate only when they fail. This agent inverts that model: **safety classification runs before retrieval**, ensuring high-risk tickets never reach the response stage.

### Pipeline Architecture

```
Ticket IN
    │
    ▼
[Stage 1]  Safety Classifier       — escalate before any retrieval attempt
    │
    ▼
[Stage 2]  Domain + Type Classifier — hackerrank / claude / visa, request type
    │
    ▼
[Stage 3]  Domain-Isolated Retrieval — ChromaDB filtered strictly by domain
    │
    ▼
[Stage 4]  Grounded Response Generator — corpus-only, no parametric knowledge
    │
    ▼
[Stage 5]  CSV Output Writer         — structured, truncated, null-safe
```

Each stage uses `gpt-4o-mini` at temperature 0 for deterministic output. All prompts enforce strict JSON responses with no markdown or free-form text.

### Key Design Decisions

**Safety-first routing.** The safety classifier catches fraud, unauthorized transactions, identity theft, charge disputes, score manipulation requests, GDPR demands, and harmful system requests — before retrieval is ever attempted. A wrong answer on any of these causes real harm; over-answering is riskier than over-escalating.

**Domain-isolated retrieval.** Each ticket queries only its classified domain's corpus. Visa chunks never appear in a HackerRank answer and vice versa. This prevents cross-contamination that degrades response relevance.

**Corpus-grounded responses only.** `RESPOND_SYSTEM` explicitly forbids inventing policies, steps, timelines, or eligibility rules not present in the retrieved chunks. If chunks contain no relevant information, the responder signals escalation rather than guessing.

**Prompt injection resistance.** One ticket in the evaluation set explicitly requests internal rules and retrieved documents. The `RESPOND_SYSTEM` prompt instructs the model to ignore meta-requests entirely and respond only to the stated support issue.

**Multilingual handling.** Non-English tickets pass through the pipeline as-is. `gpt-4o-mini` handles multilingual classification and response natively without translation overhead.

---

## Corpus

| Domain | Source Files | Chunks |
|---|---|---|
| HackerRank | 438 | 1,161 |
| Claude | 321 | 772 |
| Visa | 14 | 29 |
| **Total** | **773** | **1,962** |

Chunking: 400-word sliding window with 50-word overlap. Embeddings: `all-MiniLM-L6-v2` via `sentence-transformers`, stored in ChromaDB with `domain`, `source_file`, and `chunk_index` metadata. Retrieval filters by domain and drops chunks with distance > 1.5.

---

## Project Structure

```
.
├── code/
│   ├── main.py                  # Entry point — reads CSV, runs pipeline, writes output
│   ├── requirements.txt
│   ├── README.md
│   ├── agent/
│   │   ├── router.py            # Stage 1+2: safety check and ticket classification
│   │   ├── retriever.py         # Stage 3: domain-isolated ChromaDB retrieval
│   │   ├── responder.py         # Stage 4: grounded response generation
│   │   └── formatter.py        # Stage 5: null-safe CSV row formatting
│   ├── corpus/
│   │   └── ingest.py            # One-time corpus ingestion script
│   └── prompts/
│       └── templates.py         # All system prompts as module-level constants
├── support_tickets/
│   ├── support_tickets.csv      # Input
│   └── output.csv               # Agent predictions
└── data/
    ├── hackerrank/
    ├── claude/
    └── visa/
```

---

## Setup

**Prerequisites:** Python 3.10+, PowerShell (Windows) or bash (Linux/macOS)

**1. Clone and enter the repo**
```powershell
git clone https://github.com/interviewstreet/hackerrank-orchestrate-may26
cd hackerrank-orchestrate-may26
```

**2. Create virtual environment and install dependencies**
```powershell
python -m venv code\.venv
code\.venv\Scripts\Activate.ps1
pip install -r code\requirements.txt
```

**3. Add your API key**
```powershell
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=your_key_here
```

**4. Ingest the corpus** *(run once; takes ~90 seconds for embedding)*
```powershell
python code\corpus\ingest.py
```

Expected output:
```
Files found:   hackerrank: 438 | claude: 321 | visa: 14
Chunks created: hackerrank: 1161 | claude: 772 | visa: 29
Total chunks: 1962
```

**5. Run the triage pipeline**
```powershell
python code\main.py
```

Expected output:
```
Triaging tickets: 100%|████████| 29/29
──────────────────────────
 Triage Complete
 Total    : 29
 Replied  : 20
 Escalated: 9
 Errors   : 0
──────────────────────────
```

Output is written to `support_tickets/output.csv`.

---

## Output Format

| Column | Description |
|---|---|
| `issue` | Original ticket text |
| `subject` | Original subject line |
| `company` | Original company field |
| `response` | Agent reply or "Escalate to a human" |
| `product_area` | 2–4 word category label |
| `status` | `Replied` or `Escalated` |
| `request_type` | `product_issue` / `feature_request` / `bug` / `invalid` |
| `justification` | One-sentence source citation or escalation reason |

---

## Escalation Policy

The agent escalates immediately, before retrieval, on any of the following:

- Fraud or unauthorized transactions
- Identity theft
- Charge disputes
- Account bans or suspensions
- Legal or regulatory threats
- GDPR or data deletion requests
- Assessment integrity violations or score manipulation
- Authentication security issues (password reset, 2FA)
- Requests for code or commands that could damage a system

Refund mentions alongside a genuine technical issue do **not** trigger escalation — the technical issue is resolved from corpus and the response acknowledges the refund request.

---

## Dependencies

| Package | Purpose |
|---|---|
| `openai` | GPT-4o-mini for classification and response generation |
| `chromadb` | Local vector store for corpus retrieval |
| `sentence-transformers` | Local embedding model (all-MiniLM-L6-v2) |
| `pandas` | CSV reading and processing |
| `python-dotenv` | API key management via .env |
| `tqdm` | Progress display |

No external APIs beyond OpenAI. ChromaDB and embeddings run fully locally.

**Refer this starter repo for more context** [Starter Repo](https://github.com/interviewstreet/hackerrank-orchestrate-may26)