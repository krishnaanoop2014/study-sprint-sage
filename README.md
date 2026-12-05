---
title: Study Sprint with Sage
emoji: 🦉
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# Study Sprint with Sage

Talk to Sage like you would talk to a friend: *"I'm studying maths, science and English, my exam is in 5 days and I can study 2 hours a day."* Sage asks only what is missing, checks what you already know with three easy questions, and builds a **personal plan** with a tick box beside every topic. When you're ready, take a **test**: topics you get wrong are named and revision steps are added to your plan automatically.

Built for the Zyrelyx Global AI Hackathon.

**Live demo:** https://study-sprint-sage.onrender.com/ (free hosting sleeps when idle, so the first load can take about a minute)

**Try it in 10 seconds:** open the app and press **▶ Watch a demo**. A simulated student does everything: chat, placement, ticking topics, asking Sage a question, taking a test and getting a revision plan. No typing needed.

## What the student sees

| Where | What |
|---|---|
| **Chat (left)** | Sage listens, asks one question about order ("does any topic need another first?"), asks 3 easy placement questions, then answers any question about the topics in plain words |
| **My plan (right)** | A table with a tick box beside each topic, the student's level, time, the day it is scheduled, and a one-line reason why it got that time ("You said this is hard", "You already know this, so I skipped it") |
| **Still to study** | Day-by-day list of what is left. It changes when topics are ticked or a test adds revision |
| **Test** | One question per topic. The result table names each topic, the idea that was missed, and what to revise |
| **📎 Upload (optional)** | Different schools have different syllabi. Upload a PDF, Word or text file and Sage plans, explains and tests from it |

## Why this is not a generic wrapper

The LLMs make *judgements*; deterministic code owns every *invariant*; and the **student, not the model, decides what depends on what**.

| Concern | LLM does | Code / student does |
|---|---|---|
| Listening | Extracts topics, days, hours, name and "hard" topics from free text | Code decides what is still missing and asks only for that; defaults after 3 turns so it never nags |
| Curriculum | Splits the subjects (or the uploaded syllabus) into topics | The student answers one question about order. Code validates, **breaks cycles**, **enforces the hour budget**, reserves 15% for revision |
| Placement | Writes three easy questions in plain words | Code maps scores to Beginner / Intermediate / Advanced, never rates an untested topic Advanced, skips mastered topics, scales time by level |
| Grading | Two independent judges (`gpt-oss-120b`, `gpt-oss-20b`) mark each idea covered / partial / missed, accepting short and simple answers | Code computes the score, averages the judges, applies the pass mark |
| Revision | Designs a tiny revision step for the exact idea that was missed | **Graph surgery**: inserts the step, rewires prerequisites, funds hours from the reserve then trims low-importance topics, recomputes the schedule |
| Reliability | n/a | Schema-constrained decoding, retries with backoff, model fallback, graceful degradation if one judge is down, a failed call never leaves a half-written chat |

## Architecture

```mermaid
flowchart TD
    U[Student chats: topics, days, hours, optional upload] --> L[Agent 1 · Listener]
    L --> M{Anything missing?}
    M -->|yes| Q1[Ask only for what is missing]
    Q1 --> L
    M -->|no| P[Agent 1 · Planner: topics from text or uploaded syllabus]
    P --> O1[One question: does any topic need another first?]
    O1 --> C[3 easy placement questions]
    C --> J1[Lenient judge]
    J1 --> PL[Guardrails: level, skip known topics, cycles, budget]
    PL --> PLAN[(Personal plan: ticks + reasons + schedule)]
    PLAN --> T1[Student ticks topics] --> PLAN
    PLAN --> QA[Agent 2 · Tutor: ask anything, uses the student's material]
    PLAN --> TEST[Agent 2 · Test writer: one question per topic]
    TEST --> JA[Judge A]
    TEST --> JB[Judge B]
    JA --> SC[Deterministic scoring + consensus]
    JB --> SC
    SC -->|wrong| REV[Agent 3 · Revision designer]
    REV --> GS[Graph surgery: insert step, rewire, rebalance hours]
    GS --> PLAN
    SC -->|right| OK[Topic marked done]
    OK --> PLAN
```

## Run locally

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key
python app.py
```

Run the tests (no API key needed, the LLM is mocked):

```bash
pip install pytest && python -m pytest -q
```

## Deploy for free on Render

1. Render → New → **Web Service** → connect this GitHub repo.
2. Runtime **Python 3**, build command `pip install -r requirements.txt`, start command `python app.py`, instance type **Free**.
3. Add an environment variable `GROQ_API_KEY` (never commit the key) and, optionally, `PYTHON_VERSION` = `3.12.7`.

Free Render services sleep after 15 minutes without visitors, so the first page load can take about a minute. The same files also run on Hugging Face Spaces (Gradio SDK) for accounts that have it.

## Files

- `engine.py`: LLM gateway, schemas, guardrails, conversation flow, tests and revision loop
- `app.py`: Gradio interface (chat, plan table with ticks, tabs, upload)
- `test_engine.py`: 20 tests covering intake, ordering, placement, ticks, uploads, tests, revision and the full demo
