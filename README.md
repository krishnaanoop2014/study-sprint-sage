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

A multi-agent tutor that turns a messy syllabus into an exam-ready study plan. It **asks the student what depends on what instead of guessing, runs a short warm-up chat to find their level, speaks in plain words, grades the idea rather than the vocabulary, and re-plans the dependency graph in real time when it finds a gap.**

Built for the Zyrelyx Global AI Hackathon.

**Try it in 10 seconds:** open the app, pick an example course, press **Watch a demo**. The AI answers the questions and plays a student, so you can watch the warm-up, the level summary, a live replan and the finished schedule with no typing.

**Try it for real:** press **Start**, tell Sage about yourself, answer three short warm-up questions in your own words, and see your level (Beginner, Intermediate or Advanced) per topic before the sprint begins. Nothing is auto-filled in this mode.

## The student journey

1. **Your course.** Paste a syllabus, days until the exam, hours per day.
2. **About you.** Confirm what must be learned first (the AI only proposes), rate how well you know each topic, choose a learning style (short, real-life examples, step by step), a goal (sets the pass mark), how you feel about the subject, and what the exam stresses.
3. **Warm-up.** Three easy questions spread across the course. Sage replies after each one, then shows a summary: *you are Beginner here, Intermediate there, we start from here.* Topics where you already show real understanding are skipped and their hours go back to the reserve.
4. **Study sprint.** One short question at a time, with a hint. Every question and answer is kept in a chat log. A weak answer triggers a replan.

## Why this is not a generic wrapper

The LLMs make *judgements*; deterministic code owns every *invariant*; and the **student, not the model, decides what depends on what**.

| Concern | LLM does | Code / student does |
|---|---|---|
| Curriculum | Splits the syllabus, *proposes* candidate prerequisite pairs with reasons | The student confirms or rejects each pair. Code validates, **breaks cycles**, **enforces the hour budget**, reserves 15% for remediation |
| Placement | Writes the warm-up questions and a friendly summary | Code maps warm-up scores and self-ratings to Beginner / Intermediate / Advanced, never rates an untested topic Advanced, skips mastered topics, scales hours by level |
| Language | Questions are one idea, at most 25 words, everyday words, adapted to the chosen style | Prompts are tested for these constraints |
| Grading | Two independent judges (`gpt-oss-120b`, `gpt-oss-20b`) mark each idea covered / partial / missed, accepting simple words and short answers | Code computes the score, averages the judges, applies the goal-based pass mark, reports agreement |
| Replanning | Designs a tiny practice step in plain words | **Graph surgery**: inserts the node, rewires prerequisites, funds hours from the reserve then trims low-importance topics, recomputes the schedule |
| Reliability | n/a | Schema-constrained decoding, retries with backoff, model fallback, graceful degradation if one judge is down, a topic is flagged for a human tutor after 3 failed attempts |

## Architecture

```mermaid
flowchart TD
    U[Student: syllabus + days + hours/day] --> A1[Agent 1 · Syllabus Analyzer]
    A1 -->|modules + candidate prerequisites| Q[About you: confirm prerequisites, comfort, style, goal, feeling]
    Q --> W[Warm-up: 3 easy questions]
    W --> J1[Judge · lenient idea-based grading]
    J1 --> PL[Placement: Beginner / Intermediate / Advanced per topic]
    PL --> G1[Guardrails: validate IDs, break cycles, enforce budget, skip mastered topics]
    G1 --> O{Orchestrator}
    O -->|next unlocked topic| A2[Agent 2 · Friendly Examiner]
    A2 --> S[Student answer]
    S --> JA[Judge A · gpt-oss-120b]
    S --> JB[Judge B · gpt-oss-20b]
    JA --> SC[Deterministic scoring + consensus]
    JB --> SC
    SC -->|score >= goal pass mark| OK[Mark mastered, unlock dependents]
    SC -->|below pass mark| A3[Agent 3 · Remediation Designer]
    A3 --> GS[Graph surgery: insert practice node, rewire, rebalance hours]
    GS --> SCH[Recompute schedule]
    OK --> O
    SCH --> O
    SC -->|3 failed attempts| FL[Flag for human tutor]
    FL --> O
    O --> T[(Chat log + execution trace + JSON export)]
```

## Features

- Four-step guided wizard with a friendly, professional design
- Plain-language questions and feedback; lenient grading that understands short and simple answers
- Personalisation: learning style, goal, feelings about the subject, comfort per topic, exam focus, teacher notes
- Placement summary with a level per topic and where the sprint starts
- Full conversation log (what Sage asked, what the student answered, Sage's feedback), included in the JSON export
- Live learning map, day-by-day schedule that recomputes after every replan, exam readiness score
- "Behind the scenes" panel: every agent call, model, latency, retries, tokens and guardrail event
- Hands-free demo mode for judges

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

## Deploy on Hugging Face Spaces

Create a Gradio Space, upload these files, and add `GROQ_API_KEY` under *Settings → Secrets*. Never commit the key.

## Files

- `engine.py`: LLM gateway, schemas, guardrails, placement, agents, orchestrator
- `app.py`: Gradio interface (wizard, chat log, learning map)
- `test_engine.py`: tests for guardrails, questionnaire, placement, simple-language prompts and a full mocked autopilot sprint
