"""app.py - Gradio UI for the Adaptive Study Sprint Orchestrator (a friendly 4-step wizard)."""
import html
import time

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from engine import (Orchestrator, build_schedule, MAX_QUESTIONS, MAX_MODULES,
                    FAMILIARITY, STYLES, GOALS, FEELINGS)

DEMOS = {
    "Deep Learning (CS301)": ("CS301: Deep Learning\nWeek 1: Linear algebra & calculus refresher\n"
        "Week 2: Perceptrons, activations (ReLU, Sigmoid, Softmax), loss functions (MSE, cross-entropy)\n"
        "Week 3: Backpropagation & optimizers (SGD, Momentum, Adam)\n"
        "Week 4: CNNs (convolution, pooling, padding/stride)\n"
        "Week 5: Sequence models & attention (RNNs, vanishing gradients, self-attention)", 5, 2.5),
    "Algorithms (CS210)": ("CS210: Algorithms\nTopic 1: Asymptotic analysis, Master theorem\n"
        "Topic 2: Divide & conquer, dynamic programming\nTopic 3: Graph traversals, Dijkstra, Bellman-Ford\n"
        "Topic 4: MST, max-flow min-cut", 4, 3.0),
    "Molecular Genetics (BIO204)": ("BIO204: Molecular Genetics\nUnit 1: DNA replication and proofreading\n"
        "Unit 2: Transcription, RNA processing, genetic code\nUnit 3: Gene regulation (lac operon, epigenetics)\n"
        "Unit 4: CRISPR-Cas9 and PCR", 6, 2.0),
}

EDGE_CHOICES = ["Yes", "No", "Not sure"]
STEPS = ["Your course", "About you", "Warm-up", "Study sprint"]
PHASE_STEP = {"setup": 0, "profile": 1, "warmup": 2, "summary": 2, "study": 3, "done": 3}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
:root, .gradio-container {
  --sage-ink:#1f2a44; --sage-soft:#5b6785; --sage-line:#e3e8f3; --sage-bg:#f5f8ff;
  --sage-blue:#4c7dff; --sage-teal:#19b3a6; --sage-coral:#ff7a59; --sage-sun:#ffb020; --sage-green:#2fbf8b;
  --button-primary-background-fill:#4c7dff; --button-primary-background-fill-hover:#3a6af0;
  --button-primary-text-color:#fff; --button-large-radius:14px; --button-large-text-weight:700;
}
.gradio-container { font-family:'Nunito', system-ui, -apple-system, 'Segoe UI', sans-serif !important; max-width:1180px !important; }
.gradio-container button.primary { border-radius:14px !important; font-weight:800 !important; letter-spacing:.2px; }
.gradio-container button.secondary { border-radius:14px !important; font-weight:700 !important; }
.sage-hero { display:flex; gap:18px; align-items:center; padding:22px 26px; border-radius:22px; color:#fff;
  background:linear-gradient(120deg,#4c7dff 0%,#7c5cff 55%,#19b3a6 120%); box-shadow:0 10px 30px rgba(76,125,255,.25); }
.sage-hero .owl { font-size:54px; line-height:1; background:rgba(255,255,255,.18); border-radius:20px; padding:10px 14px; }
.sage-hero h1, .gradio-container .sage-hero h1 { margin:0 0 4px 0; font-size:28px; font-weight:800; color:#fff !important; }
.sage-hero p, .gradio-container .sage-hero p { margin:0; font-size:16px; opacity:.95; color:#fff !important; }
.sage-steps { display:flex; gap:10px; margin:14px 0 4px 0; flex-wrap:wrap; }
.sage-step { flex:1; min-width:120px; padding:10px 12px; border-radius:14px; background:#fff; border:2px solid var(--sage-line);
  color:var(--sage-soft); font-weight:700; font-size:14px; display:flex; align-items:center; gap:10px; }
.sage-step b { display:inline-flex; width:26px; height:26px; border-radius:50%; align-items:center; justify-content:center;
  background:var(--sage-line); color:var(--sage-soft); font-size:13px; }
.sage-step.on { border-color:var(--sage-blue); color:var(--sage-ink); background:#eef3ff; }
.sage-step.on b { background:var(--sage-blue); color:#fff; }
.sage-step.done b { background:var(--sage-green); color:#fff; }
.sage-card { background:#fff; color:var(--sage-ink); border:1.5px solid var(--sage-line); border-radius:18px; padding:18px 20px;
  box-shadow:0 4px 14px rgba(31,42,68,.06); margin:6px 0; font-size:16px; line-height:1.5; }
.sage-card h3 { margin:0 0 8px 0; font-size:19px; font-weight:800; color:var(--sage-ink); }
.sage-card p { margin:6px 0; color:var(--sage-ink); }
.sage-muted { color:var(--sage-soft) !important; font-size:14px; }
.sage-pill { display:inline-block; padding:3px 11px; border-radius:999px; font-size:13px; font-weight:800; color:#fff; white-space:nowrap; }
.pill-Beginner { background:var(--sage-coral); } .pill-Intermediate { background:var(--sage-sun); color:#4a3200; }
.pill-Advanced { background:var(--sage-green); } .pill-done { background:var(--sage-green); }
.pill-active { background:var(--sage-blue); } .pill-pending { background:#cfd7ea; color:#33405f; }
.pill-flagged { background:var(--sage-sun); color:#4a3200; } .pill-fix { background:var(--sage-coral); }
.sage-card table, .sage-card th, .sage-card td, .sage-card tr { border:none !important; background:transparent; }
.sage-table { width:100%; border-collapse:separate !important; border-spacing:0 6px; }
.sage-card .sage-table th { text-align:left; font-size:13px; color:var(--sage-soft); font-weight:700; padding:0 10px; }
.sage-card .sage-table td { background:#f7f9ff !important; padding:10px; color:var(--sage-ink); font-size:15px; }
.sage-table td:first-child { border-radius:12px 0 0 12px; } .sage-table td:last-child { border-radius:0 12px 12px 0; }
.chat { display:flex; flex-direction:column-reverse; gap:10px; max-height:430px; overflow-y:auto; padding:6px 4px; }
.bubble { max-width:86%; padding:12px 15px; border-radius:18px; font-size:16px; line-height:1.45; color:var(--sage-ink); }
.bubble small { display:block; font-size:12px; font-weight:800; opacity:.7; margin-bottom:3px; letter-spacing:.3px; text-transform:uppercase; }
.bubble.coach { align-self:flex-start; background:#eef3ff; border:1.5px solid #d7e2ff; border-top-left-radius:6px; }
.bubble.me { align-self:flex-end; background:#e6faf3; border:1.5px solid #bfeedd; border-top-right-radius:6px; }
.bubble.coach.got_it { background:#e6faf3; border-color:#bfeedd; } .bubble.coach.almost { background:#fff6e0; border-color:#ffe3a3; }
.bubble.coach.not_yet { background:#fff0ec; border-color:#ffd0c4; }
.qcard { border-left:8px solid var(--sage-blue); }
.qtext { font-size:21px; font-weight:800; line-height:1.35; margin:8px 0; color:var(--sage-ink); }
.sage-card details { margin-top:8px; background:#fff9e8; border:1.5px solid #ffe6a8; border-radius:12px; padding:8px 12px; }
.sage-card details summary { cursor:pointer; font-weight:800; color:#7a5a00; }
.bar { height:12px; background:var(--sage-line); border-radius:999px; overflow:hidden; margin:8px 0; }
.bar > i { display:block; height:100%; background:linear-gradient(90deg,#4c7dff,#19b3a6); border-radius:999px; }
.big { font-size:44px; font-weight:800; color:var(--sage-blue); line-height:1; }
.day { display:flex; gap:10px; align-items:center; margin:6px 0; } .day b { min-width:58px; color:var(--sage-ink); }
.chip { background:#eef3ff; border:1.5px solid #d7e2ff; color:#27407f; border-radius:10px; padding:3px 10px; font-weight:700; font-size:14px; }
.fixbox { background:#fff6f3; border:1.5px solid #ffd7cc; border-radius:12px; padding:8px 12px; margin-top:8px; }
</style>
"""


def esc(s):
    return html.escape(str(s)).replace("\n", "<br>")


def card(inner, cls=""):
    return f'<div class="sage-card {cls}">{inner}</div>'


# ------------------------------------------------------------ HTML builders
def hero_html():
    return (CSS + '<div class="sage-hero"><div class="owl">🦉</div><div><h1>Study Sprint with Sage</h1>'
            "<p>Tell me what you're studying. I'll ask a few friendly questions, find your starting point, "
            "and build a plan that fits you.</p></div></div>")


def stepper_html(phase):
    cur = PHASE_STEP.get(phase, 0)
    items = []
    for i, label in enumerate(STEPS):
        cls = "on" if i == cur else "done" if i < cur else ""
        items.append(f'<div class="sage-step {cls}"><b>{"✓" if i < cur else i + 1}</b>{label}</div>')
    return f'<div class="sage-steps">{"".join(items)}</div>'


def transcript_html(o):
    if not o or not o.transcript:
        return card('<p class="sage-muted">Our chat will appear here once we start.</p>')
    bubbles = []
    for t in reversed(o.transcript):          # newest first in the DOM; column-reverse puts it at the bottom
        if t["role"] == "coach":
            who = "Sage" if t["tag"] not in ("feedback",) else "Sage · feedback"
            tag = f" · {esc(t['tag'])}" if t["tag"] not in ("feedback", "intro", "summary", "") else ""
            icon = {"got_it": "🎉 ", "almost": "🌱 ", "not_yet": "💡 "}.get(t["verdict"], "")
            bubbles.append(f'<div class="bubble coach {t["verdict"]}"><small>{who}{tag}</small>{icon}{esc(t["text"])}</div>')
        else:
            who = esc(o.profile.get("nickname") or "You")
            bubbles.append(f'<div class="bubble me"><small>{who}</small>{esc(t["text"])}</div>')
    return card(f'<h3>Our conversation</h3><div class="chat">{"".join(bubbles)}</div>')


def warm_progress_html(o):
    if not o or o.phase not in ("warmup", "summary"):
        return ""
    n, i = len(o.warm_ids), min(o.warm_idx + 1, len(o.warm_ids))
    pct = 100 if o.phase == "summary" else int(100 * o.warm_idx / max(1, n))
    label = "All done!" if o.phase == "summary" else f"Question {i} of {n}"
    return card(f'<h3>Quick warm-up · {label}</h3><div class="bar"><i style="width:{pct}%"></i></div>'
                '<p class="sage-muted">There are no wrong answers here. This just helps me start in the right place.</p>')


def question_card(o, warm=False):
    if not o or not o.question or o.phase not in (("warmup",) if warm else ("study",)):
        if not warm and o and o.phase == "done":
            return card("<h3>🎉 Sprint complete!</h3><p>You worked through every topic. Check your readiness score below.</p>")
        return card('<p class="sage-muted">Your next question will appear here.</p>')
    extra, tag = "", "Warm-up"
    if not warm:
        m = o.plan.get(o.active_id)
        tag = f"{m.module_id} · {esc(m.title)}"
        if m.is_remediation and m.micro_exercise:
            extra = f'<p><b>Try this first (10 minutes):</b> {esc(m.micro_exercise)}</p>'
    return card(f'<span class="chip">{tag}</span>{extra}<div class="qtext">{esc(o.question.question_text)}</div>'
                f'<details><summary>Need a hint?</summary><p>{esc(o.question.hint)}</p></details>', "qcard")


def placement_html(o):
    if not o or o.phase != "summary" or not o.placement:
        return ""
    p, rows = o.placement, []
    for m in o.plan.modules:
        lv = p["levels"].get(m.module_id, dict(level=m.level, basis=m.level_basis))
        note = "skipped, you already know it" if m.skipped else ("from your answer" if lv["basis"] == "tested"
                                                                  else "my estimate")
        rows.append(f'<tr><td><b>{esc(m.module_id)}</b> {esc(m.title)}</td>'
                    f'<td><span class="sage-pill pill-{lv["level"]}">{lv["level"]}</span></td>'
                    f'<td class="sage-muted">{note}</td></tr>')
    start = o.plan.get(p["start_with"]) if p["start_with"] else None
    start_txt = (f'<p><b>We will start from here:</b> {esc(start.module_id)} · {esc(start.title)}</p>'
                 if start else "<p><b>You already know everything here. Amazing!</b></p>")
    return card(f'<h3>Here is where you are, {esc(o.name)}</h3><p>{esc(p["summary"])}</p>'
                f'<table class="sage-table"><tr><th>Topic</th><th>Your level</th><th></th></tr>{"".join(rows)}</table>'
                f'{start_txt}')


def plan_html(o):
    if not o or not o.plan:
        return card('<p class="sage-muted">Your study plan will appear here.</p>')
    rows = []
    for m in o.plan.modules:
        if m.status == "completed":
            st = ("done", "Skipped" if m.skipped else "Done")
        elif m.status == "flagged":
            st = ("flagged", "Ask a tutor")
        elif m.module_id == o.active_id:
            st = ("active", "Now")
        else:
            st = ("pending", "Practice step" if m.is_remediation else "Next")
        lv = f'<span class="sage-pill pill-{m.level}">{m.level}</span>' if m.level else ""
        rows.append(f'<tr><td><span class="sage-pill pill-{st[0]}">{st[1]}</span></td>'
                    f'<td><b>{esc(m.module_id)}</b> {esc(m.title)}</td><td>{lv}</td><td>{m.estimated_hours}h</td>'
                    f'<td>{esc(", ".join(m.prerequisites) or "-")}</td><td>{m.score if m.score is not None else "-"}</td></tr>')
    p = o.plan
    return card(f'<h3>{esc(p.course_title)}</h3><p class="sage-muted">Time budget {p.total_hours}h · planned {p.allocated()}h · '
                f'pass mark {o.pass_mark}</p><table class="sage-table"><tr><th>Status</th><th>Topic</th><th>Level</th>'
                f'<th>Time</th><th>Learn first</th><th>Score</th></tr>{"".join(rows)}</table>')


def schedule_html(o):
    if not o or not o.plan:
        return ""
    by = {}
    for d, mid, h in build_schedule(o.plan, o.days, o.hpd):
        by.setdefault(d, []).append(f'<span class="chip">{esc(mid)} · {h}h</span>')
    if not by:
        return card("<h3>Your schedule</h3><p>Nothing left. Great work!</p>")
    days = "".join(f'<div class="day"><b>Day {d}</b>{" ".join(v)}</div>' for d, v in by.items())
    return card(f'<h3>Your schedule</h3><p class="sage-muted">It updates by itself when the plan changes.</p>{days}')


def eval_html(o, g):
    if not g:
        return card('<p class="sage-muted">After you answer, my feedback shows up here.</p>')
    head = "🎉 You've got this!" if g["passed"] else "🌱 Almost there. Let's fill the gaps."
    icon = {"covered": "✅ Got it", "partial": "◐ Partly", "missed": "🌱 Not yet"}
    rows = "".join(f'<tr><td>{esc(v["key_point"])}</td><td>{icon[v["verdict"]]}</td></tr>' for v in g["verdicts"])
    out = (f'<h3>{head}</h3><p>{esc(g["feedback"])}</p>'
           f'<table class="sage-table"><tr><th>Idea a good answer has</th><th>You</th></tr>{rows}</table>')
    if g["misconceptions"]:
        out += f'<div class="fixbox"><b>One thing to fix:</b> {esc(g["misconceptions"][0])}</div>'
    if g.get("replan"):
        out += f'<div class="fixbox"><b>Your plan just changed:</b> {esc(g["replan"])}</div>'
    out += (f'<details><summary>Behind the scenes</summary><p class="sage-muted">Score {g["score"]}/100 '
            f'(pass mark {g["pass_mark"]}). Checker scores {g["judge_scores"]}, agreement {g["agreement"]}%.</p></details>')
    return card(out)


def ready_html(o):
    if not o or not o.plan:
        return ""
    r = o.plan.readiness()
    fixes = "".join(f"<li>{esc(m)}</li>" for m in dict.fromkeys(o.misconceptions))
    fixes = f'<p><b>Things to remember:</b></p><ul>{fixes}</ul>' if fixes else ""
    return card(f'<h3>Exam readiness</h3><div class="big">{r}<span class="sage-muted"> / 100</span></div>'
                f'<div class="bar"><i style="width:{r}%"></i></div>{fixes}')


def draw_graph(o):
    plt.close("all")
    fig, ax = plt.subplots(figsize=(9, 3.5))
    fig.patch.set_alpha(0)
    ax.axis("off")
    if not o or not o.plan:
        ax.text(0.5, 0.5, "Your map appears here", ha="center", color="#5b6785")
        return fig
    colors = {"done": "#2fbf8b", "flagged": "#ffb020", "active": "#4c7dff", "fix": "#ff7a59", "pending": "#cfd7ea"}
    plan, depth = o.plan, {}
    order, _ = plan.order()
    for mid in order:
        depth[mid] = max([depth[p] + 1 for p in plan.get(mid).prerequisites if p in depth], default=0)
    layers = {}
    for mid in order:
        layers.setdefault(depth[mid], []).append(mid)
    pos = {}
    for d, ids in layers.items():
        for i, mid in enumerate(ids):
            pos[mid] = (d, -(i - (len(ids) - 1) / 2) * 1.1)
    for m in plan.modules:
        for p in m.prerequisites:
            if p in pos:
                ax.annotate("", xy=pos[m.module_id], xytext=pos[p], zorder=1,
                            arrowprops=dict(arrowstyle="-|>", color="#9aa6c4", lw=1.6, shrinkA=24, shrinkB=24))
    for m in plan.modules:
        key = ("done" if m.status == "completed" else "flagged" if m.status == "flagged" else
               "active" if m.module_id == o.active_id else "fix" if m.is_remediation else "pending")
        x, y = pos[m.module_id]
        ax.scatter([x], [y], s=2500, c=colors[key], zorder=2, edgecolors="white", linewidths=3)
        ax.text(x, y, f"{m.module_id}\n{m.estimated_hours}h", ha="center", va="center", fontsize=9,
                fontweight="bold", color="#14213d" if key in ("pending", "flagged") else "white", zorder=3)
        short = m.title if len(m.title) <= 22 else m.title[:20] + "…"
        ax.text(x, y - 0.42, short, ha="center", va="top", fontsize=8, color="#33405f", zorder=3)
    ax.set_xlim(-0.6, max(layers) + 0.6)
    ys = [p[1] for p in pos.values()]
    ax.set_ylim(min(ys) - 0.95, max(ys) + 0.6)
    ax.legend(handles=[Patch(color=colors[k], label=l) for k, l in
                       [("done", "Done"), ("active", "Now"), ("fix", "Practice step"), ("pending", "Next")]],
              loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=4, frameon=False, fontsize=9)
    return fig


# ------------------------------------------------------------ one function renders every screen
VIEW_KEYS = ["state", "stepper", "c_setup", "c_profile", "c_warm", "c_study", "warm_prog", "tr_warm", "warm_q",
             "warm_ans", "warm_send", "placement", "start_btn", "graph", "plan", "sched", "study_q", "ans", "sub", "ev",
             "ready", "tr_study", "export", "trace"]


def view(o, g=None, fill_warm="", fill_study=""):
    phase = o.phase if o else "setup"
    export = None
    if o and o.plan:
        export = "/tmp/session.json"
        with open(export, "w") as f:
            f.write(o.export())
    v = lambda b: gr.update(visible=b)
    d = dict(
        state=o, stepper=stepper_html(phase),
        c_setup=v(phase == "setup"), c_profile=v(phase == "profile"),
        c_warm=v(phase in ("warmup", "summary")), c_study=v(phase in ("study", "done")),
        warm_prog=warm_progress_html(o), tr_warm=transcript_html(o), warm_q=question_card(o, warm=True),
        warm_ans=gr.update(value=fill_warm, visible=phase == "warmup"), warm_send=v(phase == "warmup"),
        placement=gr.update(value=placement_html(o), visible=phase == "summary"), start_btn=v(phase == "summary"),
        graph=draw_graph(o), plan=plan_html(o), sched=schedule_html(o), study_q=question_card(o),
        ans=gr.update(value=fill_study, visible=phase == "study"), sub=v(phase == "study"), ev=eval_html(o, g), ready=ready_html(o),
        tr_study=transcript_html(o), export=export, trace=o.tracer.markdown() if o else "")
    return [d[k] for k in VIEW_KEYS]


# ------------------------------------------------------------ handlers
def load_demo(name):
    return DEMOS[name]


def on_analyze(syllabus, days, hpd):
    """Step 1: Agent 1 proposes modules; the student is then asked what depends on what."""
    if not syllabus.strip():
        raise gr.Error("Paste what you're studying, or pick an example.")
    o = Orchestrator()
    try:
        o.analyze(syllabus.strip(), int(days), float(hpd))
    except Exception as e:
        raise gr.Error(str(e))
    names = {m.module_id: m.title for m in o.analysis_modules}
    edges = []
    for i in range(MAX_QUESTIONS):
        if i < len(o.candidates):
            c = o.candidates[i]
            edges.append(gr.update(
                visible=True, value=None,
                label=f"Before learning \"{names[c['dep']]}\", do you first need \"{names[c['pre']]}\"?",
                info=f"My guess: {'probably yes' if c['ai_yes'] else 'probably not'}. {c['reason']} "
                     "(If you pick 'Not sure', I'll go with my guess.)"))
        else:
            edges.append(gr.update(visible=False, value=None))
    fams = []
    for i in range(MAX_MODULES):
        if i < len(o.analysis_modules):
            fams.append(gr.update(visible=True, value=None,
                                  label=f"How well do you already know \"{o.analysis_modules[i].title}\"?"))
        else:
            fams.append(gr.update(visible=False, value=None))
    listing = "".join(f"<li><b>{esc(m.module_id)}</b> {esc(m.title)} <span class='sage-muted'>(about {m.estimated_hours}h)</span></li>"
                      for m in o.analysis_modules)
    intro = card(f"<h3>I found {len(o.analysis_modules)} topics in {esc(o.course_title)}</h3><ul>{listing}</ul>"
                 "<p>I won't guess what depends on what. Please tell me about you, then press <b>Next</b>.</p>")
    emph = gr.update(choices=[f"{m.module_id}: {m.title}" for m in o.analysis_modules], value=[])
    return view(o) + [intro, *edges, *fams, gr.update(value=None), gr.update(value=None), gr.update(value=None),
                      gr.update(value=""), emph, gr.update(value="")]


def on_profile(o, *vals):
    """Step 2: the student's answers decide prerequisites and personalise the warm-up."""
    if o is None or not o.analysis_modules:
        raise gr.Error("Start with step 1 first.")
    n, k = len(o.candidates), len(o.analysis_modules)
    edges = list(vals[:MAX_QUESTIONS])[:n]
    fams = list(vals[MAX_QUESTIONS:MAX_QUESTIONS + MAX_MODULES])[:k]
    style, goal, feeling, nickname, emph, notes = vals[MAX_QUESTIONS + MAX_MODULES:]
    if any(a is None for a in edges):
        raise gr.Error(f"Please answer all {n} questions about what to learn first (pick 'Not sure' if you don't know).")
    if any(a is None for a in fams):
        raise gr.Error(f"Please tell me how well you know each of the {k} topics.")
    if not (style and goal and feeling):
        raise gr.Error("Please pick how you like to learn, your goal, and how you feel about this subject.")
    fam = {m.module_id: a for m, a in zip(o.analysis_modules, fams)}
    try:
        o.set_profile(edges, fam, [s.split(":")[0] for s in (emph or [])], notes or "",
                      dict(nickname=nickname, style=style, goal=goal, feeling=feeling))
    except Exception as e:
        raise gr.Error(str(e))
    return view(o)


def on_warm_send(o, answer):
    if o is None or o.phase != "warmup":
        raise gr.Error("There is no warm-up question right now.")
    if not (answer or "").strip():
        raise gr.Error("Type your answer first. A short one is fine!")
    try:
        o.submit_warmup(answer.strip())
    except Exception as e:
        raise gr.Error(str(e))
    return view(o)


def on_start_sprint(o):
    if o is None or o.phase != "summary":
        raise gr.Error("Finish the warm-up first.")
    try:
        o.start_sprint()
    except Exception as e:
        raise gr.Error(str(e))
    return view(o)


def on_submit(o, answer):
    if o is None or o.phase != "study":
        raise gr.Error("There is no question to answer right now.")
    if not (answer or "").strip():
        raise gr.Error("Type your answer in your own words first.")
    try:
        g = o.submit(answer.strip())
    except Exception as e:
        raise gr.Error(str(e))
    return view(o, g)


def on_autopilot(syllabus, days, hpd):
    """Hands-free demo: the AI answers the questions AND plays the student. Manual mode never does this."""
    if not syllabus.strip():
        raise gr.Error("Paste what you're studying, or pick an example.")
    o = Orchestrator()
    try:
        o.analyze(syllabus.strip(), int(days), float(hpd))
        o.set_profile(*o.auto_answers())
        yield view(o)
        last = None
        for event, ans, g in o.autopilot():
            if event == "warm_answer":
                yield view(o, fill_warm=ans)
            elif event == "summary":
                yield view(o)
                time.sleep(3)
            elif event == "answer":
                yield view(o, last, fill_study=ans)
            elif event == "graded":
                last = g
                yield view(o, g)
            else:
                yield view(o, last)
    except Exception as e:
        raise gr.Error(str(e))


# ------------------------------------------------------------ layout
with gr.Blocks(title="Study Sprint with Sage") as demo:
    state = gr.State(None)
    gr.HTML(hero_html())
    stepper = gr.HTML(stepper_html("setup"))

    # ---- Step 1
    with gr.Column(visible=True) as c_setup:
        preset = gr.Dropdown(list(DEMOS), value="Deep Learning (CS301)", label="Try an example course")
        syl = gr.Textbox(value=DEMOS["Deep Learning (CS301)"][0], lines=6,
                         label="What are you studying? (paste your syllabus or topic list)")
        with gr.Row():
            days = gr.Number(value=5, precision=0, minimum=1, label="Days until your exam")
            hpd = gr.Number(value=2.5, minimum=0.5, label="Hours you can study each day")
        with gr.Row():
            analyze = gr.Button("Start: ask me a few questions", variant="primary", scale=3)
            auto = gr.Button("▶ Watch a demo (hands-free)", scale=2)

    # ---- Step 2
    with gr.Column(visible=False) as c_profile:
        profile_intro = gr.HTML()
        edge_radios = [gr.Radio(EDGE_CHOICES, value=None, label="", visible=False) for _ in range(MAX_QUESTIONS)]
        gr.HTML(card("<h3>A bit about you</h3><p class='sage-muted'>This helps me pick the right questions and "
                     "give each topic the right amount of time.</p>"))
        fam_radios = [gr.Radio(FAMILIARITY, value=None, label="", visible=False) for _ in range(MAX_MODULES)]
        style_r = gr.Radio(STYLES, value=None, label="How do you like to learn?")
        goal_r = gr.Radio(list(GOALS), value=None, label="What is your goal?")
        feel_r = gr.Radio(FEELINGS, value=None, label="How do you feel about this subject?")
        nick = gr.Textbox(label="What should I call you? (optional)", max_lines=1)
        emph = gr.CheckboxGroup(choices=[], label="Which topics will the exam focus on most? (optional)")
        notes = gr.Textbox(lines=2, label="Did your teacher say anything important? (optional)")
        build = gr.Button("Next: quick warm-up", variant="primary")

    # ---- Step 3
    with gr.Column(visible=False) as c_warm:
        warm_prog = gr.HTML()
        with gr.Row():
            with gr.Column(scale=6):
                warm_q = gr.HTML()
                warm_ans = gr.Textbox(lines=3, label="Your answer (use your own words, short is fine)")
                warm_send = gr.Button("Send my answer", variant="primary")
                placement = gr.HTML(visible=False)
                start_btn = gr.Button("Start my study sprint ▶", variant="primary", visible=False)
            with gr.Column(scale=5):
                tr_warm = gr.HTML()

    # ---- Step 4
    with gr.Column(visible=False) as c_study:
        with gr.Row():
            with gr.Column(scale=6):
                study_q = gr.HTML()
                ans = gr.Textbox(lines=4, label="Your answer (use your own words, short is fine)")
                sub = gr.Button("Send my answer", variant="primary")
                ev = gr.HTML()
                ready = gr.HTML()
            with gr.Column(scale=5):
                tr_study = gr.HTML()
        graph = gr.Plot(label="Your learning map")
        with gr.Row():
            with gr.Column(scale=6):
                plan = gr.HTML()
            with gr.Column(scale=4):
                sched = gr.HTML()
        export = gr.File(label="Download your session (JSON)")

    restart = gr.Button("↻ Start over", size="sm")
    with gr.Accordion("🔧 Behind the scenes: every agent call, retry and safety check", open=False):
        trace = gr.Markdown()

    comps = dict(state=state, stepper=stepper, c_setup=c_setup, c_profile=c_profile, c_warm=c_warm, c_study=c_study,
                 warm_prog=warm_prog, tr_warm=tr_warm, warm_q=warm_q, warm_ans=warm_ans, warm_send=warm_send,
                 placement=placement, start_btn=start_btn, graph=graph, plan=plan, sched=sched, study_q=study_q,
                 ans=ans, sub=sub, ev=ev, ready=ready, tr_study=tr_study, export=export, trace=trace)
    VIEW_OUTS = [comps[k] for k in VIEW_KEYS]
    profile_outs = [profile_intro, *edge_radios, *fam_radios, style_r, goal_r, feel_r, nick, emph, notes]

    preset.change(load_demo, preset, [syl, days, hpd])
    analyze.click(on_analyze, [syl, days, hpd], VIEW_OUTS + profile_outs)
    build.click(on_profile, [state, *edge_radios, *fam_radios, style_r, goal_r, feel_r, nick, emph, notes], VIEW_OUTS)
    warm_send.click(on_warm_send, [state, warm_ans], VIEW_OUTS)
    start_btn.click(on_start_sprint, [state], VIEW_OUTS)
    sub.click(on_submit, [state, ans], VIEW_OUTS)
    auto.click(on_autopilot, [syl, days, hpd], VIEW_OUTS)
    restart.click(lambda: view(None), None, VIEW_OUTS)

if __name__ == "__main__":
    demo.queue().launch()
