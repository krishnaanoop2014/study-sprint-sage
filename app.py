"""app.py - Gradio UI: chat with Sage on the left; plan, ticks, remaining work and tests on the right."""
import html
import os
import re
import time

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from engine import Orchestrator, build_schedule, extract_text, mins, MAX_ROWS, MAX_TEST_Q

EXAMPLES = [
    "I'm studying maths, science and English. My exam is in 5 days and I can study 2 hours a day. Fractions are hard for me.",
    "Exam in a week. I have Chemistry, Physics and Biology and can study 3 hours every day.",
]
SCOPES = ["Topics I've finished", "All topics"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
.gradio-container { --button-primary-background-fill:#4c7dff; --button-primary-background-fill-hover:#3a6af0; --button-primary-text-color:#fff; --color-accent:#4c7dff; --checkbox-background-color-selected:#19b3a6; --checkbox-border-color-selected:#19b3a6; }
button[role=tab][aria-selected=true] { color:#4c7dff !important; border-color:#4c7dff !important; font-weight:800; }
.tickcol label span, .tickcol .label-text { display:none !important; }
.gradio-container { font-family:'Nunito', system-ui, -apple-system, 'Segoe UI', sans-serif !important; max-width:1240px !important; }
.gradio-container button.primary { border-radius:14px !important; font-weight:800 !important; }
.gradio-container button.secondary { border-radius:14px !important; font-weight:700 !important; }
.sage-hero { display:flex; gap:14px; align-items:center; padding:14px 20px; border-radius:20px; color:#fff;
  background:linear-gradient(120deg,#4c7dff 0%,#7c5cff 55%,#19b3a6 120%); box-shadow:0 8px 24px rgba(76,125,255,.22); }
.sage-hero .owl { font-size:38px; line-height:1; background:rgba(255,255,255,.18); border-radius:16px; padding:7px 11px; }
.sage-hero h1, .gradio-container .sage-hero h1 { margin:0; font-size:23px; font-weight:800; color:#fff !important; }
.sage-hero p, .gradio-container .sage-hero p { margin:2px 0 0 0; font-size:15px; color:#fff !important; opacity:.95; }
.sage-card { background:#fff; color:#1f2a44; border:1.5px solid #e3e8f3; border-radius:18px; padding:16px 18px;
  box-shadow:0 4px 14px rgba(31,42,68,.06); margin:6px 0; font-size:16px; line-height:1.5; }
.sage-card h3 { margin:0 0 8px 0; font-size:18px; font-weight:800; color:#1f2a44; }
.sage-card p { margin:6px 0; color:#1f2a44; }
.sage-muted { color:#5b6785 !important; font-size:14px; }
.chat { display:flex; flex-direction:column-reverse; gap:10px; height:470px; overflow-y:auto; padding:4px; }
.bubble { max-width:88%; padding:11px 15px; border-radius:18px; font-size:16px; line-height:1.5; color:#1f2a44; }
.bubble small { display:block; font-size:12px; font-weight:800; opacity:.65; margin-bottom:2px; }
.bubble.coach { align-self:flex-start; background:#eef3ff; border:1.5px solid #d7e2ff; border-top-left-radius:6px; }
.bubble.me { align-self:flex-end; background:#e6faf3; border:1.5px solid #bfeedd; border-top-right-radius:6px; }
.bubble.coach.got_it { background:#e6faf3; border-color:#bfeedd; } .bubble.coach.almost { background:#fff6e0; border-color:#ffe3a3; }
.bubble.coach.not_yet { background:#fff0ec; border-color:#ffd0c4; }
.bar { height:12px; background:#e3e8f3; border-radius:999px; overflow:hidden; margin:8px 0; }
.bar > i { display:block; height:100%; background:linear-gradient(90deg,#4c7dff,#19b3a6); border-radius:999px; }
.big { font-size:34px; font-weight:800; color:#4c7dff; line-height:1; }
.sage-pill { display:inline-block; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:800; color:#fff; white-space:nowrap; }
.pill-Beginner { background:#ff7a59; } .pill-Intermediate { background:#ffb020; color:#4a3200; } .pill-Advanced { background:#2fbf8b; }
.pill-Revision { background:#7c5cff; } .pill-Practice { background:#7c5cff; }
.thead, .trow { display:grid; grid-template-columns: 1fr 104px 66px 70px; gap:8px; align-items:center; }
.thead { padding:0 12px 0 4px; font-size:12px; font-weight:800; color:#5b6785; text-transform:uppercase; letter-spacing:.3px; }
.trow { background:#f7f9ff; border-radius:12px; padding:9px 12px; color:#1f2a44; font-size:15px; }
.trow.done { background:#eaf8f2; } .trow.done .ttitle b { text-decoration:line-through; opacity:.6; }
.trow.rev { background:#f3efff; }
.tsub { color:#5b6785; font-size:13px; margin-top:2px; line-height:1.35; }
.ttime, .tday { font-weight:700; color:#33405f; font-size:14px; }
.day { display:flex; gap:10px; align-items:flex-start; margin:8px 0; } .day > b { min-width:62px; color:#1f2a44; padding-top:3px; }
.items { display:flex; flex-wrap:wrap; gap:6px; }
.chip { background:#eef3ff; border:1.5px solid #d7e2ff; color:#27407f; border-radius:10px; padding:3px 10px; font-weight:700; font-size:14px; }
.chip.rev { background:#f3efff; border-color:#ddd2ff; color:#4b2fb3; }
.note { background:#f3efff; border:1.5px solid #ddd2ff; border-radius:12px; padding:8px 12px; margin-top:8px; }
.sage-table { width:100%; border-collapse:separate !important; border-spacing:0 6px; }
.sage-card table, .sage-card th, .sage-card td, .sage-card tr { border:none !important; background:transparent; }
.sage-card .sage-table th { text-align:left; font-size:12px; color:#5b6785; font-weight:800; padding:0 8px; text-transform:uppercase; }
.sage-card .sage-table td { background:#f7f9ff !important; padding:9px 8px; color:#1f2a44; font-size:15px; vertical-align:top; }
.sage-card .sage-table td:first-child { border-radius:10px 0 0 10px; } .sage-card .sage-table td:last-child { border-radius:0 10px 10px 0; }
.step { display:flex; gap:12px; align-items:flex-start; margin:10px 0; }
.step b.n { display:inline-flex; width:28px; height:28px; border-radius:50%; background:#4c7dff; color:#fff; align-items:center; justify-content:center; flex:none; }
.tickcol { min-width:46px !important; max-width:56px; align-self:center; }
@media (max-width: 700px) { .thead { display:none; } .trow { grid-template-columns: 1fr 1fr; } }
</style>
"""


def esc(s):
    return html.escape(str(s)).replace("\n", "<br>")


def fmt(s):
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(s))


def card(inner, cls=""):
    return f'<div class="sage-card {cls}">{inner}</div>'


# ------------------------------------------------------------ HTML builders
def hero_html():
    return (CSS + '<div class="sage-hero"><div class="owl">🦉</div><div><h1>Study Sprint with Sage</h1>'
            "<p>Tell me about your exam. I'll find your level, build your plan, and test what you've learned.</p></div></div>")


def chat_html(o):
    items = o.transcript if (o and o.transcript) else [dict(role="coach", text=__import__("engine").GREETING, verdict="")]
    name = (o.name if o and o.name else "You")
    out = []
    for t in reversed(items):                   # column-reverse keeps the newest message in view
        if t["role"] == "coach":
            out.append(f'<div class="bubble coach {t["verdict"]}"><small>🦉 Sage</small>{fmt(t["text"])}</div>')
        else:
            out.append(f'<div class="bubble me"><small>{esc(name)}</small>{esc(t["text"])}</div>')
    return f'<div class="sage-card"><div class="chat">{"".join(out)}</div></div>'


def material_html(o):
    if not o or not o.material_files:
        return '<p class="sage-muted">Nothing uploaded. That is fine, you can just chat.</p>'
    rows = "".join(f"<li>{esc(f['name'])} <span class='sage-muted'>({f['chars']:,} characters read)</span></li>"
                   for f in o.material_files)
    return f'<p><b>I will use your own material:</b></p><ul>{rows}</ul>'


def shown_modules(o):
    """Modules listed in the plan table (finished revision steps drop off to keep it short)."""
    if not o or not o.plan:
        return []
    order = o.plan.order()[0]
    mods = [o.plan.get(x) for x in order]
    return [m for m in mods if not (m.is_remediation and m.status == "completed")][:MAX_ROWS]


def first_day(o):
    days = {}
    if o and o.plan:
        for d, mid, _ in build_schedule(o.plan, o.days, o.hpd):
            days.setdefault(mid, d)
    return days


def summary_html(o):
    if not o or not o.plan:
        known = ""
        if o and (o.topics or o.days or o.hpd):
            bits = []
            if o.topics:
                bits.append("<b>Topics:</b> " + esc(", ".join(o.topics)))
            if o.days:
                bits.append(f"<b>Days left:</b> {o.days}")
            if o.hpd:
                bits.append(f"<b>Hours a day:</b> {o.hpd:g}")
            known = f'<p class="sage-muted">What I know so far → {" · ".join(bits)}</p>'
        steps = [("Tell me", "What you're studying, your exam date and how long you can study. Upload your syllabus if you like."),
                 ("A few easy questions", "I'll ask what depends on what, then check what you already know."),
                 ("Your personal plan", "Tick topics as you finish them, ask me anything, then take a test.")]
        body = "".join(f'<div class="step"><b class="n">{i+1}</b><div><b>{t}</b><br><span class="sage-muted">{d}</span></div></div>'
                       for i, (t, d) in enumerate(steps))
        return card(f"<h3>How it works</h3>{body}{known}")
    core = o.core()
    done = [m for m in core if m.status == "completed"]
    pct = int(100 * len(done) / max(1, len(core)))
    left_h = round(sum(m.estimated_hours for m in o.plan.pending()), 1)
    ready = o.readiness()
    ready_html = (f'<div style="text-align:right"><div class="sage-muted">Test readiness</div>'
                  f'<div class="big">{ready}<span class="sage-muted" style="font-size:16px"> / 100</span></div></div>'
                  if o.last_test and ready is not None else "")
    note = f'<div class="note">🔁 {esc(o.notice)}</div>' if o.notice else ""
    who = f"{esc(o.name)}'s plan" if o.name else "Your plan"
    return card(f'<div style="display:flex;justify-content:space-between;gap:12px;align-items:flex-end">'
                f'<div><h3>{who}: {esc(o.plan.course_title)}</h3>'
                f'<p class="sage-muted">{o.days} days · {o.hpd:g} h a day · about {left_h}h still to study</p></div>{ready_html}</div>'
                f'<div class="bar"><i style="width:{pct}%"></i></div>'
                f'<p><b>{len(done)} of {len(core)}</b> topics finished</p>{note}')


def head_html(o):
    return ('<div class="thead"><div>Tick when finished · Topic and why</div><div>Your level</div>'
            '<div>Time</div><div>When</div></div>') if o and o.plan else ""


def row_html(m, day):
    cls = "done" if m.status == "completed" else "rev" if m.is_remediation else ""
    pill = (f'<span class="sage-pill pill-Revision">{"Revision" if m.needs_revision or "revis" in m.reason.lower() else "Practice"}</span>'
            if m.is_remediation else
            f'<span class="sage-pill pill-{m.level}">{m.level}</span>' if m.level else "")
    when = "✓ Done" if m.status == "completed" else (f"Day {day}" if day else "-")
    tm = "-" if m.skipped else f"{mins(m.estimated_hours)} min"
    extra = f'<div class="tsub"><b>Try:</b> {esc(m.micro_exercise)}</div>' if m.is_remediation and m.micro_exercise else ""
    return (f'<div class="trow {cls}"><div class="ttitle"><b>{esc(m.title)}</b>'
            f'<div class="tsub">{esc(m.reason)}</div>{extra}</div><div>{pill}</div>'
            f'<div class="ttime">{tm}</div><div class="tday">{when}</div></div>')


def remaining_html(o):
    if not o or not o.plan:
        return card('<p class="sage-muted">Your remaining work will show up here after we chat.</p>')
    sched = build_schedule(o.plan, o.days, o.hpd)
    if not sched:
        return card("<h3>Nothing left to study 🎉</h3><p>Take the test to check what still needs revision.</p>")
    by = {}
    for d, mid, h in sched:
        m = o.plan.get(mid)
        by.setdefault(d, []).append(f'<span class="chip {"rev" if m.is_remediation else ""}">'
                                    f'{"🔁 " if m.is_remediation else ""}{esc(m.title)} · {mins(h)} min</span>')
    left = len({mid for _, mid, _ in sched})
    total = round(sum(m.estimated_hours for m in o.plan.pending()), 1)
    days = "".join(f'<div class="day"><b>Day {d}</b><div class="items">{"".join(v)}</div></div>' for d, v in by.items())
    return card(f'<h3>Still to study: {left} item{"s" if left != 1 else ""}, about {total}h</h3>'
                f'<p class="sage-muted">This list updates when you tick topics or take a test.</p>{days}')


def test_info_html(o):
    if not o or not o.plan:
        return card('<p class="sage-muted">Finish the chat first. Then you can test what you have learned.</p>')
    if not o.test:
        return card("<h3>Ready for a test? 📝</h3><p>I'll ask one question for each topic. Topics you get wrong will be "
                    "named, and I'll add revision steps to your plan.</p>")
    if not o.test_done:
        return card("<h3>Your test</h3><p>Answer in your own words. Short is fine. Skipped questions count as "
                    "<i>revise this</i>.</p>")
    return ""


def results_html(o):
    if not o or not o.last_test or not o.test_done:
        return ""
    t = o.last_test
    rows = []
    for r in t["rows"]:
        what = esc(r["feedback"])
        if not r["passed"]:
            what = ("<b>Revise:</b> " + (esc(" · ".join(r["missed"])) if r["missed"] else "go over the basics")
                    + (f"<br><span class='sage-muted'>Careful: {esc(r['misconception'])}</span>" if r["misconception"] else ""))
        rows.append(f'<tr><td><b>{esc(r["title"])}</b></td><td>{r["score"]}</td>'
                    f'<td>{"✅ Got it" if r["passed"] else "🔁 Revise"}</td><td>{what}</td></tr>')
    rev = (f'<div class="note">🔁 Added to your plan: {esc(", ".join(t["revise"]))}</div>' if t["revise"]
           else '<div class="note" style="background:#e6faf3;border-color:#bfeedd">Nothing needs revising. Great job!</div>')
    return card(f'<h3>Test result: {t["passed"]} of {t["total"]} topics</h3>'
                f'<table class="sage-table"><tr><th>Topic</th><th>Score</th><th>Result</th><th>What to remember</th></tr>'
                f'{"".join(rows)}</table>{rev}')


def draw_graph(o):
    plt.close("all")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    fig.patch.set_alpha(0)
    ax.axis("off")
    if not o or not o.plan:
        ax.text(0.5, 0.5, "The topic map appears here", ha="center", color="#5b6785")
        return fig
    colors = {"done": "#2fbf8b", "rev": "#7c5cff", "pending": "#cfd7ea"}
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
                            arrowprops=dict(arrowstyle="-|>", color="#9aa6c4", lw=1.6, shrinkA=22, shrinkB=22))
    for m in plan.modules:
        key = "done" if m.status == "completed" else "rev" if m.is_remediation else "pending"
        x, y = pos[m.module_id]
        ax.scatter([x], [y], s=2200, c=colors[key], zorder=2, edgecolors="white", linewidths=3)
        ax.text(x, y, m.module_id, ha="center", va="center", fontsize=9, fontweight="bold",
                color="#14213d" if key == "pending" else "white", zorder=3)
        ax.text(x, y - 0.4, m.title[:22], ha="center", va="top", fontsize=8, color="#33405f", zorder=3)
    ax.set_xlim(-0.6, max(layers) + 0.6)
    ys = [p[1] for p in pos.values()]
    ax.set_ylim(min(ys) - 0.9, max(ys) + 0.6)
    ax.legend(handles=[Patch(color=colors[k], label=l) for k, l in
                       [("done", "Finished"), ("rev", "Revision step"), ("pending", "To study")]],
              loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False, fontsize=9)
    return fig


# ------------------------------------------------------------ one function renders every screen
VIEW_KEYS = (["state", "chat", "upload_status", "examples", "summary", "head"]
             + [f"cb{i}" for i in range(MAX_ROWS)] + [f"row{i}" for i in range(MAX_ROWS)]
             + ["remaining", "test_info"] + [f"q{i}" for i in range(MAX_TEST_Q)]
             + ["test_submit", "test_results", "msg", "qr1", "qr2", "tabs", "graph", "trace", "export"])


def view(o, reset_boxes=False, fill=None, tab=None):
    phase = o.phase if o else "intake"
    export = None
    if o and o.plan:
        export = f"/tmp/session_{id(o)}.json"
        with open(export, "w") as f:
            f.write(o.export())
    d = dict(state=o, chat=chat_html(o), upload_status=material_html(o),
             examples=gr.update(visible=(o is None or len(o.transcript) <= 1)),
             summary=summary_html(o), head=head_html(o), remaining=remaining_html(o), test_info=test_info_html(o),
             test_results=results_html(o), graph=draw_graph(o), trace=o.tracer.markdown() if o else "",
             export=export, tabs=gr.update(selected=tab) if tab else gr.update())
    mods, days = shown_modules(o), first_day(o)
    for i in range(MAX_ROWS):
        if i < len(mods):
            m = mods[i]
            d[f"cb{i}"] = gr.update(value=(m.status == "completed"), visible=True, interactive=not m.skipped)
            d[f"row{i}"] = gr.update(value=row_html(m, days.get(m.module_id)), visible=True)
        else:
            d[f"cb{i}"] = gr.update(value=False, visible=False)
            d[f"row{i}"] = gr.update(value="", visible=False)
    tq = o.test if o else []
    for i in range(MAX_TEST_Q):
        if i < len(tq):
            u = dict(visible=True, label=f"{i + 1}. {tq[i]['title']}: {tq[i]['question']}")
            if reset_boxes:
                u["value"] = ""
            if fill is not None and i < len(fill):
                u["value"] = fill[i]
            d[f"q{i}"] = gr.update(**u)
        else:
            d[f"q{i}"] = gr.update(visible=False, value="")
    d["test_submit"] = gr.update(visible=bool(tq) and not o.test_done)
    place = {"intake": "Type here, like you're talking to a friend...",
             "prereq": "Type your answer, or press the button below...",
             "check": "Type your answer in your own words. Short is fine!",
             "plan": "Ask me anything about your topics..."}[phase]
    d["msg"] = gr.update(value="", placeholder=place)
    d["qr1"] = gr.update(visible=phase in ("prereq", "check", "plan"),
                         value={"prereq": "No, any order is fine", "check": "Give me a hint",
                                "plan": "Explain my next topic"}.get(phase, "Hint"))
    d["qr2"] = gr.update(visible=phase == "check", value="I don't know")
    return [d[k] for k in VIEW_KEYS]


# ------------------------------------------------------------ handlers
def _fresh(o):
    if o is None:
        o = Orchestrator()
    o.begin()
    return o


def on_send(o, text):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Type a message first.")
    o = _fresh(o)
    try:
        o.handle(text)
    except Exception as e:
        raise gr.Error(str(e))
    return view(o)


def on_tick(o, i, value):
    mods = shown_modules(o)
    if o is None or i >= len(mods):
        return view(o)
    o.set_done(mods[i].module_id, bool(value))
    return view(o)


def on_upload(o, files):
    o = _fresh(o)
    if not files:
        o.clear_material()
        return view(o)
    try:
        for f in files:
            path = f if isinstance(f, str) else getattr(f, "name", str(f))
            name = path.replace("\\", "/").split("/")[-1]
            if name in [x["name"] for x in o.material_files]:
                continue
            o.add_material(name, extract_text(path))
    except Exception as e:
        raise gr.Error(str(e))
    return view(o)


def on_build_test(o, scope):
    if o is None or not o.plan:
        raise gr.Error("Finish the chat first so I can build your plan.")
    try:
        o.build_test("done" if scope == SCOPES[0] else "all")
    except Exception as e:
        raise gr.Error(str(e))
    return view(o, reset_boxes=True)


def on_submit_test(o, *answers):
    if o is None or not o.test:
        raise gr.Error("Build a test first.")
    try:
        o.submit_test(list(answers))
    except Exception as e:
        raise gr.Error(str(e))
    return view(o, tab="plan")


def on_demo():
    """Hands-free demo: a simulated student does the whole thing so judges can watch."""
    o = Orchestrator()
    o.begin()
    yield view(o)
    try:
        for ev in o.autopilot():
            if ev == "test_built":
                yield view(o, reset_boxes=True, tab="test")
            elif isinstance(ev, tuple):
                yield view(o, fill=ev[1])
            elif ev == "test_graded":
                yield view(o, tab="test")
            else:
                yield view(o)
            time.sleep(0.4)
    except Exception as e:
        raise gr.Error(str(e))


# ------------------------------------------------------------ layout
with gr.Blocks(title="Study Sprint with Sage") as demo:
    state = gr.State(None)
    gr.HTML(hero_html())
    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            chat = gr.HTML(chat_html(None))
            with gr.Row() as examples:
                ex1 = gr.Button("Example: maths, science, English", size="sm")
                ex2 = gr.Button("Example: chemistry, physics, biology", size="sm")
                demo_btn = gr.Button("▶ Watch a demo", size="sm", variant="primary")
            with gr.Row():
                msg = gr.Textbox(show_label=False, container=False, lines=1, scale=8,
                                 placeholder="Type here, like you're talking to a friend...")
                send = gr.Button("Send", variant="primary", scale=1, min_width=80)
            with gr.Row():
                qr1 = gr.Button("Hint", visible=False, size="sm")
                qr2 = gr.Button("I don't know", visible=False, size="sm")
            with gr.Accordion("📎 Add my own syllabus or notes (optional)", open=False):
                gr.HTML('<p class="sage-muted">Different schools teach different things. Upload your syllabus or notes '
                        '(PDF, Word or text) and I will use them to plan, explain and write your tests.</p>')
                upload = gr.File(file_count="multiple", file_types=[".pdf", ".docx", ".txt", ".md"],
                                 label="Syllabus or notes")
                upload_status = gr.HTML(material_html(None))
        with gr.Column(scale=6):
            with gr.Tabs() as tabs:
                with gr.Tab("📋 My plan", id="plan"):
                    summary = gr.HTML(summary_html(None))
                    head = gr.HTML("")
                    cbs, rows = [], []
                    for i in range(MAX_ROWS):
                        with gr.Row(equal_height=True):
                            cb = gr.Checkbox(label="\u200b", show_label=False, container=False, visible=False,
                                             scale=1, min_width=46, elem_classes="tickcol")
                            rw = gr.HTML(visible=False, padding=False, scale=12)
                        cbs.append(cb)
                        rows.append(rw)
                with gr.Tab("⏳ Still to study", id="left"):
                    remaining = gr.HTML(remaining_html(None))
                with gr.Tab("📝 Test", id="test"):
                    test_info = gr.HTML(test_info_html(None))
                    scope = gr.Radio(SCOPES, value=SCOPES[0], label="Test me on")
                    build_test = gr.Button("Build my test", variant="primary")
                    qboxes = [gr.Textbox(label=f"Question {i + 1}", lines=2, visible=False) for i in range(MAX_TEST_Q)]
                    test_submit = gr.Button("Submit my test", variant="primary", visible=False)
                    test_results = gr.HTML()
    restart = gr.Button("↻ Start over", size="sm")
    with gr.Accordion("🔧 Behind the scenes: topic map and every agent call, retry and safety check", open=False):
        graph = gr.Plot(label="Topic map")
        export = gr.File(label="Download this session (JSON)")
        trace = gr.Markdown()

    comps = dict(state=state, chat=chat, upload_status=upload_status, examples=examples, summary=summary, head=head,
                 remaining=remaining, test_info=test_info, test_submit=test_submit, test_results=test_results,
                 msg=msg, qr1=qr1, qr2=qr2, tabs=tabs, graph=graph, trace=trace, export=export)
    for i in range(MAX_ROWS):
        comps[f"cb{i}"], comps[f"row{i}"] = cbs[i], rows[i]
    for i in range(MAX_TEST_Q):
        comps[f"q{i}"] = qboxes[i]
    OUTS = [comps[k] for k in VIEW_KEYS]

    msg.submit(on_send, [state, msg], OUTS)
    send.click(on_send, [state, msg], OUTS)
    qr1.click(on_send, [state, qr1], OUTS)
    qr2.click(on_send, [state, qr2], OUTS)
    ex1.click(lambda: EXAMPLES[0], None, msg)
    ex2.click(lambda: EXAMPLES[1], None, msg)
    demo_btn.click(on_demo, None, OUTS)
    upload.change(on_upload, [state, upload], OUTS)
    for i, cb in enumerate(cbs):
        cb.input(lambda o, v, i=i: on_tick(o, i, v), [state, cb], OUTS)
    build_test.click(on_build_test, [state, scope], OUTS)
    test_submit.click(on_submit_test, [state, *qboxes], OUTS)
    restart.click(lambda: view(None, reset_boxes=True) + [None], None, OUTS + [upload])

if __name__ == "__main__":
    # Works locally, on Hugging Face Spaces (port 7860) and on Render (PORT is set by the platform)
    demo.queue().launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
