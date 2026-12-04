"""engine.py - LLM gateway, deterministic guardrails, agents, orchestrator."""
import json, os, time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from groq import Groq

PRIMARY_MODEL = "openai/gpt-oss-120b"
SECONDARY_MODEL = "openai/gpt-oss-20b"
PASS_MARK = 70
RESERVE_FRAC = 0.15      # share of the time budget held back for remediation
MAX_ATTEMPTS = 3
MAX_MODULES = 7
MAX_QUESTIONS = 8        # max prerequisite questions asked of the student
WARMUP_COUNT = 3         # short placement chat before the plan is built

FAMILIARITY = ["New to me", "Some background", "Confident"]
STYLES = ["Short & simple", "Real-life examples", "Step by step"]
GOALS = {"Just pass": 60, "Do well": 70, "Top marks": 80}      # goal -> pass mark
FEELINGS = ["Nervous", "Okay", "Excited"]
LEVELS = ["Beginner", "Intermediate", "Advanced"]
LEVEL_MULT = {"Beginner": 1.25, "Intermediate": 1.0, "Advanced": 0.7}   # study-time multiplier
STYLE_HINT = {"Short & simple": "Keep everything very short.",
              "Real-life examples": "Use a small everyday example or comparison in the question or hint.",
              "Step by step": "Ask about one small step at a time."}

# ---------------------------------------------------------------- LLM gateway
_client = None


def client():
    global _client
    if _client is None:
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            try:
                from google.colab import userdata
                key = userdata.get("GROQ_API_KEY")
            except Exception:
                pass
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set.")
        _client = Groq(api_key=key)
    return _client


def strict_schema(model):
    schema = model.model_json_schema()

    def enforce(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"].keys())
            for v in node.values():
                enforce(v)
        elif isinstance(node, list):
            for v in node:
                enforce(v)

    enforce(schema)
    return schema


class Tracer:
    def __init__(self):
        self.events, self.t0 = [], time.time()

    def log(self, agent, model, latency, attempts, tokens, status, note=""):
        self.events.append(dict(t=round(time.time() - self.t0, 1), agent=agent, model=model,
                                latency=round(latency, 2), attempts=attempts, tokens=tokens,
                                status=status, note=note))

    def note(self, agent, text):
        self.log(agent, "-", 0, 0, 0, "GUARDRAIL", text)

    def markdown(self):
        if not self.events:
            return "_System idle._"
        rows = ["| # | t | Agent | Model | Latency | Tries | Tokens | Status / Note |",
                "|:-|:-|:-|:-|:-|:-|:-|:-|"]
        for i, e in enumerate(self.events, 1):
            note = f"{e['status']} {e['note']}".replace("|", "/")
            rows.append(f"| {i} | +{e['t']}s | {e['agent']} | {e['model']} | {e['latency']}s | "
                        f"{e['attempts']} | {e['tokens']} | {note} |")
        return "\n".join(rows)


def call_llm(schema, system, user, agent, tracer, model=PRIMARY_MODEL,
             fallback=SECONDARY_MODEL, temperature=0.3, retries=3):
    """Schema-constrained call with retry, exponential backoff and model fallback."""
    models = [model] * (retries - 1) + [fallback]
    t0, last = time.time(), None
    for i, m in enumerate(models, 1):
        try:
            r = client().chat.completions.create(
                model=m, temperature=temperature,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_schema", "json_schema": {
                    "name": schema.__name__.lower(), "strict": True, "schema": strict_schema(schema)}})
            obj = schema.model_validate_json(r.choices[0].message.content)
            tokens = r.usage.total_tokens if getattr(r, "usage", None) else 0
            tracer.log(agent, m, time.time() - t0, i, tokens, "ok",
                       f"(recovered from: {str(last)[:50]})" if last else "")
            return obj
        except Exception as e:
            last = e
            time.sleep(min(0.5 * 2 ** i, 4))
    tracer.log(agent, models[-1], time.time() - t0, retries, 0, "FAILED", str(last)[:80])
    raise RuntimeError(f"{agent} failed after {retries} attempts: {last}")


# ---------------------------------------------------------------- schemas (LLM-facing)
class AnalysisModule(BaseModel):
    module_id: str = Field(description="M1, M2, ... in learning order")
    title: str = Field(description="Short plain-words title a student would recognise")
    difficulty: Literal["Beginner", "Intermediate", "Advanced"]
    estimated_hours: float
    key_concepts: List[str] = Field(description="3 to 4 core ideas, in plain words")
    exam_weight: int = Field(description="Likely exam importance, 1 (minor) to 5 (critical)")


class DependencyCandidate(BaseModel):
    prerequisite_id: str = Field(description="The EARLIER module that might be needed first")
    dependent_id: str = Field(description="The LATER module that might depend on it")
    reason: str = Field(description="One short sentence in plain words")
    likely_required: bool = Field(description="Your best guess; the student will confirm")


class SyllabusAnalysis(BaseModel):
    course_title: str
    modules: List[AnalysisModule]
    candidate_dependencies: List[DependencyCandidate]


class ModuleDraft(BaseModel):
    module_id: str = Field(description="M1, M2, ...")
    title: str
    difficulty: Literal["Beginner", "Intermediate", "Advanced"]
    estimated_hours: float
    prerequisites: List[str] = Field(description="IDs of EARLIER modules only")
    key_concepts: List[str] = Field(description="3 to 4 core concepts")
    exam_weight: int = Field(description="Likely exam importance, 1 (minor) to 5 (critical)")


class PlanDraft(BaseModel):
    course_title: str
    modules: List[ModuleDraft]


class Question(BaseModel):
    question_text: str = Field(description="One short question in plain everyday words, max 25 words")
    hint: str = Field(description="One short, friendly sentence that nudges without giving the answer")
    expected_key_points: List[str] = Field(description="2 to 3 ideas a good answer includes, in plain words")


class PointVerdict(BaseModel):
    key_point: str
    verdict: Literal["covered", "partial", "missed"]
    evidence: str = Field(description="What the student said that shows this, in plain words, or 'absent'")


class Grade(BaseModel):
    verdicts: List[PointVerdict]
    misconception: str = Field(description="A specific factual mistake the student made, or 'none'")
    feedback: str = Field(description="At most 2 short, friendly sentences in plain words")


class Remediation(BaseModel):
    title: str = Field(description="Short plain-words title")
    key_concepts: List[str]
    micro_exercise: str = Field(description="One simple 10-minute activity, in plain words")
    estimated_hours: float = Field(description="0.5 to 1.0")


class PlacementNote(BaseModel):
    summary: str = Field(description="2-3 short friendly sentences in plain words")


class SimAnswer(BaseModel):
    answer: str


# ---------------------------------------------------------------- runtime state
class Module(BaseModel):
    module_id: str
    title: str
    difficulty: str
    estimated_hours: float
    prerequisites: List[str]
    key_concepts: List[str]
    exam_weight: int = 3
    status: str = "pending"          # pending | completed | flagged
    is_remediation: bool = False
    micro_exercise: str = ""
    score: Optional[int] = None
    attempts: int = 0
    level: str = ""                  # Beginner | Intermediate | Advanced (from the warm-up)
    level_basis: str = ""            # tested | estimated
    skipped: bool = False            # already shown mastery in the warm-up


class Plan(BaseModel):
    course_title: str
    total_hours: float
    modules: List[Module]

    def get(self, mid):
        return next(m for m in self.modules if m.module_id == mid)

    def allocated(self):
        return round(sum(m.estimated_hours for m in self.modules), 2)

    def done_ids(self):
        return {m.module_id for m in self.modules if m.status in ("completed", "flagged")}

    def order(self):
        return topo_order(self.modules)

    def next_module(self):
        done = self.done_ids()
        order, _ = self.order()
        for mid in order:
            m = self.get(mid)
            if m.status == "pending" and all(p in done for p in m.prerequisites):
                return m
        return None

    def readiness(self):
        core = [m for m in self.modules if not m.is_remediation]
        tw = sum(m.exam_weight for m in core) or 1
        got = sum(m.exam_weight * (m.score or 0) for m in core if m.status in ("completed", "flagged"))
        return round(got / tw)


# ---------------------------------------------------------------- deterministic guardrails
def topo_order(mods):
    idx = {m.module_id: i for i, m in enumerate(mods)}
    indeg = {m.module_id: len([p for p in m.prerequisites if p in idx]) for m in mods}
    ready = [k for k, v in indeg.items() if v == 0]
    order = []
    while ready:
        ready.sort(key=lambda x: idx[x])
        n = ready.pop(0)
        order.append(n)
        for m in mods:
            if n in m.prerequisites:
                indeg[m.module_id] -= 1
                if indeg[m.module_id] == 0:
                    ready.append(m.module_id)
    return order, [m.module_id for m in mods if m.module_id not in order]


def build_plan(draft: PlanDraft, budget: float, tracer: Tracer) -> Plan:
    """Validate and repair a draft plan. Never trust model output blindly."""
    if not draft.modules:
        raise RuntimeError("Agent 1 returned no modules.")
    mods, seen = [], set()
    for i, d in enumerate(draft.modules):
        mid = d.module_id.strip() or f"M{i+1}"
        if mid in seen:
            tracer.note("Guardrail", f"duplicate id {mid} -> renamed M{i+1}")
            mid = f"M{i+1}"
        seen.add(mid)
        mods.append(Module(module_id=mid, title=d.title, difficulty=d.difficulty,
                           estimated_hours=max(0.25, d.estimated_hours), prerequisites=list(d.prerequisites),
                           key_concepts=d.key_concepts[:4], exam_weight=min(5, max(1, d.exam_weight))))
    ids = {m.module_id for m in mods}
    for m in mods:
        clean = []
        for p in dict.fromkeys(m.prerequisites):
            if p == m.module_id or p not in ids:
                tracer.note("Guardrail", f"dropped invalid prerequisite {p} on {m.module_id}")
            else:
                clean.append(p)
        m.prerequisites = clean
    while True:  # cycle breaking
        _, left = topo_order(mods)
        if not left:
            break
        m = next(x for x in mods if x.module_id == left[0])
        removed = [p for p in m.prerequisites if p in left]
        m.prerequisites = [p for p in m.prerequisites if p not in left]
        tracer.note("Guardrail", f"cycle detected: removed {removed} from {m.module_id}")
    usable = round(budget * (1 - RESERVE_FRAC) * 4) / 4
    s = sum(m.estimated_hours for m in mods)
    for m in mods:
        m.estimated_hours = max(0.25, round(m.estimated_hours * usable / s * 4) / 4)
    drift = round(usable - sum(m.estimated_hours for m in mods), 2)
    if abs(drift) > 1e-6:
        big = max(mods, key=lambda m: m.estimated_hours)
        big.estimated_hours = max(0.25, round(big.estimated_hours + drift, 2))
    plan = Plan(course_title=draft.course_title, total_hours=budget, modules=mods)
    tracer.note("Guardrail", f"budget enforced: {plan.allocated()}h allocated, "
                             f"{round(budget - plan.allocated(), 2)}h reserved for remediation")
    return plan


def insert_remediation(plan: Plan, failed_id: str, rem: Remediation) -> str:
    """Deterministic graph surgery: insert R-module, rewire prerequisites, fund hours."""
    failed = plan.get(failed_id)
    n = 1 + sum(1 for m in plan.modules if m.module_id.startswith(failed_id + "-R"))
    rid = f"{failed_id}-R{n}"
    want = min(1.0, max(0.5, round(rem.estimated_hours * 4) / 4))
    free = max(0.0, plan.total_hours - plan.allocated())
    need, trimmed = max(0.0, want - free), []
    if need > 0:
        pool = [m for m in plan.modules if m.status == "pending" and not m.is_remediation
                and m.module_id != failed_id]
        for m in sorted(pool, key=lambda m: m.exam_weight):  # trim least important first
            if need <= 1e-9:
                break
            cut = round(min(m.estimated_hours * 0.4, need), 2)   # never below 60% of original
            if cut > 0:
                m.estimated_hours = round(m.estimated_hours - cut, 2)
                need = round(need - cut, 2)
                trimmed.append(f"{m.module_id}-{cut}h")
        if need > 1e-9:
            want = max(0.25, round(want - need, 2))
    r = Module(module_id=rid, title=rem.title, difficulty="Beginner", estimated_hours=want,
               prerequisites=list(failed.prerequisites), key_concepts=rem.key_concepts[:4],
               exam_weight=failed.exam_weight, is_remediation=True, micro_exercise=rem.micro_exercise,
               level="Beginner", level_basis="tested")
    failed.prerequisites = list(dict.fromkeys(failed.prerequisites + [rid]))
    plan.modules.insert(plan.modules.index(failed), r)
    _, left = plan.order()
    assert not left, "graph became cyclic"
    src = f"{round(min(free, want), 2)}h from reserve" + (f", trimmed {', '.join(trimmed)}" if trimmed else "")
    return f"Inserted {rid} ({want}h) before {failed_id}; funded: {src}. Total {plan.allocated()}h / {plan.total_hours}h."


def build_schedule(plan: Plan, days: int, hpd: float):
    order, _ = plan.order()
    out, day, cap = [], 1, hpd
    for mid in order:
        m = plan.get(mid)
        if m.status != "pending":
            continue
        h = m.estimated_hours
        while h > 1e-6:
            take = min(h, cap)
            out.append((day, mid, round(take, 2)))
            h -= take
            cap -= take
            if cap <= 1e-6:
                day, cap = day + 1, hpd
    return out


def score_grade(g: Grade) -> int:
    pts = {"covered": 1.0, "partial": 0.5, "missed": 0.0}
    if not g.verdicts:
        return 0
    s = 100 * sum(pts[v.verdict] for v in g.verdicts) / len(g.verdicts)
    if g.misconception.strip().lower() not in ("none", "", "n/a"):
        s -= 10
    return max(0, round(s))


def level_from_score(score: int) -> str:
    return "Beginner" if score < 40 else "Intermediate" if score < 80 else "Advanced"


# ---------------------------------------------------------------- orchestrator
class Orchestrator:
    """phase: setup -> profile -> warmup -> summary -> study -> done"""

    def __init__(self):
        self.tracer, self.plan, self.phase = Tracer(), None, "setup"
        self.days, self.hpd, self.budget = 0, 0.0, 0.0
        self.active_id, self.question = None, None
        self.history, self.misconceptions, self.last_score = [], [], None
        self.transcript: List[dict] = []
        # clarification / profile state
        self.course_title = ""
        self.analysis_modules: List[AnalysisModule] = []
        self.candidates: List[dict] = []
        self.familiarity, self.confirmed_edges, self.notes, self.emphasis = {}, [], "", []
        self.prereq: dict = {}
        self.profile = dict(nickname="", style=STYLES[0], goal="Do well", feeling="Okay")
        self.pass_mark = PASS_MARK
        # warm-up / placement state
        self.warm_ids: List[str] = []
        self.warm_idx = 0
        self.warm_results: List[dict] = []
        self.placement: dict = {}

    # ---- helpers
    @property
    def name(self):
        return self.profile.get("nickname") or "there"

    def _say(self, role, text, tag="", verdict=""):
        self.transcript.append(dict(role=role, text=text, tag=tag, verdict=verdict))

    def _analysis(self, mid):
        return next(m for m in self.analysis_modules if m.module_id == mid)

    # ---- Agent 1, step 1: analyze the syllabus. It PROPOSES; it does not decide prerequisites.
    def analyze(self, syllabus, days, hpd):
        self.days, self.hpd = days, hpd
        self.budget = round(days * hpd, 2)
        usable = round(self.budget * (1 - RESERVE_FRAC), 2)
        system = ("You are Agent 1 (Syllabus Analyzer) helping a school or university student. Split the syllabus "
                  "into 4-7 modules in learning order, IDs M1..Mn, with hours totalling about "
                  f"{usable}h and an exam_weight 1-5 each. Use short, plain-words titles and key ideas "
                  "(no jargon where an everyday word works). Do NOT decide prerequisites yourself. Instead list up "
                  "to 8 candidate_dependencies: pairs (an earlier prerequisite_id, a later dependent_id) where the "
                  "student might need the earlier module first. Give each a one-sentence reason in plain words and "
                  "your best guess in likely_required. The student will confirm every pair.")
        analysis = call_llm(SyllabusAnalysis, system, f"Days: {days}\nHours/day: {hpd}\n\nSyllabus:\n{syllabus}",
                            "Agent 1 · Analyzer", self.tracer)
        self._clean_analysis(analysis)
        self.phase = "profile"

    def _clean_analysis(self, analysis: SyllabusAnalysis):
        if not analysis.modules:
            raise RuntimeError("Agent 1 returned no modules.")
        if len(analysis.modules) > MAX_MODULES:
            self.tracer.note("Guardrail", f"{len(analysis.modules)} modules proposed; keeping first {MAX_MODULES}")
        idmap, clean = {}, []
        for i, m in enumerate(analysis.modules[:MAX_MODULES]):
            new = f"M{i+1}"
            idmap.setdefault(m.module_id.strip(), new)
            clean.append(m.model_copy(update=dict(
                module_id=new, exam_weight=min(5, max(1, m.exam_weight)),
                estimated_hours=max(0.25, m.estimated_hours), key_concepts=m.key_concepts[:4])))
        index = {m.module_id: i for i, m in enumerate(clean)}
        cands, seen = [], set()
        for c in analysis.candidate_dependencies:
            a, b = idmap.get(c.prerequisite_id.strip()), idmap.get(c.dependent_id.strip())
            if not a or not b or index[a] >= index[b] or (a, b) in seen:
                self.tracer.note("Guardrail", f"dropped invalid dependency candidate "
                                              f"{c.prerequisite_id}->{c.dependent_id}")
                continue
            seen.add((a, b))
            cands.append(dict(pre=a, dep=b, reason=c.reason, ai_yes=c.likely_required))
        if not cands and len(clean) > 1:
            self.tracer.note("Guardrail", "no usable dependency candidates; asking about adjacent modules")
            cands = [dict(pre=clean[i].module_id, dep=clean[i + 1].module_id,
                          reason="They sit next to each other in the syllabus.", ai_yes=True)
                     for i in range(len(clean) - 1)]
        self.course_title = analysis.course_title
        self.analysis_modules = clean
        self.candidates = cands[:MAX_QUESTIONS]
        self.tracer.note("Orchestrator", f"{len(clean)} modules drafted; asking the student "
                                         f"{len(self.candidates)} prerequisite questions")

    # ---- Step 2: the student's answers decide the prerequisites and personalise everything
    def set_profile(self, edge_answers, familiarity, emphasis, notes, profile):
        if len(edge_answers) != len(self.candidates):
            raise ValueError("Every prerequisite question needs an answer.")
        prereq = {m.module_id: [] for m in self.analysis_modules}
        yes, no, unsure = [], [], []
        for c, a in zip(self.candidates, edge_answers):
            a = (a or "").strip().lower()
            edge = f"{c['pre']}->{c['dep']}"
            if a == "yes":
                req = True
                yes.append(edge)
            elif a == "no":
                req = False
                no.append(edge)
            else:
                req = c["ai_yes"]
                unsure.append(f"{edge} ({'yes' if req else 'no'})")
            if req:
                prereq[c["dep"]].append(c["pre"])
        self.prereq, self.confirmed_edges = prereq, yes
        self.tracer.note("Student", f"confirmed prerequisites: {', '.join(yes) or 'none'}; "
                                    f"rejected: {', '.join(no) or 'none'}")
        if unsure:
            self.tracer.note("Orchestrator", f"student unsure about {', '.join(unsure)}; followed AI suggestion")
        self.familiarity = {m.module_id: familiarity.get(m.module_id, "Some background")
                            for m in self.analysis_modules}
        self.emphasis, self.notes = list(emphasis or []), (notes or "").strip()
        self.profile = dict(nickname=(profile.get("nickname") or "").strip()[:30],
                            style=profile.get("style") or STYLES[0], goal=profile.get("goal") or "Do well",
                            feeling=profile.get("feeling") or "Okay")
        self.pass_mark = GOALS.get(self.profile["goal"], PASS_MARK)
        self.tracer.note("Student", f"style={self.profile['style']}, goal={self.profile['goal']} "
                                    f"(pass mark {self.pass_mark}), feeling={self.profile['feeling']}, "
                                    f"comfort: " + ", ".join(f"{k}={v}" for k, v in self.familiarity.items()))
        # warm-up: a few easy questions spread across the course
        k = len(self.analysis_modules)
        idx = list(range(k)) if k <= WARMUP_COUNT else sorted({0, k // 2, k - 1})
        self.warm_ids = [self.analysis_modules[i].module_id for i in idx]
        self.warm_idx, self.warm_results = 0, []
        self._say("coach", f"Hi {self.name}! I'll ask {len(self.warm_ids)} quick, easy questions so I know where "
                           "to start. Answer in your own words. Short is fine, and \"I don't know\" is okay too.",
                  tag="intro")
        self.phase = "warmup"
        self._gen_question(self._analysis(self.warm_ids[0]), "warmup")

    def auto_answers(self):
        """Autopilot only: answer the questionnaire with the AI's own suggestions."""
        self.tracer.note("Orchestrator", "AUTOPILOT: questionnaire answered with AI suggestions")
        return (["Not sure"] * len(self.candidates),
                {m.module_id: "Some background" for m in self.analysis_modules}, [], "",
                dict(nickname="", style="Real-life examples", goal="Do well", feeling="Okay"))

    # ---- Agent 2a: simple, friendly questions
    def _gen_question(self, mod, kind="study"):
        attempts = getattr(mod, "attempts", 0)
        lv = getattr(mod, "level", "")
        if kind == "warmup":
            level = "an easy starter about one small idea"
        elif attempts > 0:
            level = "an extra gentle question, a smaller step than before"
        elif lv == "Advanced" or (self.last_score or 0) >= 90:
            level = "a little harder (ask them to explain why, or compare two things)"
        elif lv == "Beginner":
            level = "easy"
        else:
            level = "medium"
        asked = [h["question"] for h in self.history if h["module_id"] == mod.module_id]
        asked += [r["question"] for r in self.warm_results if r["module_id"] == mod.module_id]
        system = ("You are Agent 2, a friendly tutor. Write ONE short question in plain everyday words, as if "
                  "talking to a 12-year-old. At most 25 words, one idea only, no jargon (or explain it in "
                  f"brackets), not a definition and not multiple choice. Difficulty: {level}. "
                  f"{STYLE_HINT.get(self.profile['style'], '')} "
                  "Add a one-sentence hint and 2-3 ideas a good answer includes, in plain words. "
                  "Do not repeat earlier questions.")
        user = (f"Topic: {mod.title}\nIdeas: {', '.join(mod.key_concepts)}\n"
                f"How well the student says they know it: {self.familiarity.get(mod.module_id, 'Some background')}\n"
                f"Extra context from the student: {self.notes or 'none'}\n"
                f"Earlier questions to avoid: {json.dumps(asked)}")
        self.question = call_llm(Question, system, user, f"Agent 2 · Examiner [{kind}]", self.tracer,
                                 temperature=0.7)
        tag = "Warm-up" if kind == "warmup" else f"{mod.module_id} · {mod.title}"
        self._say("coach", self.question.question_text, tag=tag)

    # ---- Agent 2b: lenient grading (ideas, not vocabulary), one judge for the warm-up, two for the sprint
    def _grade(self, mod, q, answer, panel=True):
        system = ("You are a kind, fair teacher grading a short answer. The student may be a beginner or a child "
                  "and may use everyday words, comparisons, or very short sentences. Judge whether they understand "
                  "the IDEA, not whether they used technical words. For EACH expected idea give a verdict: "
                  "covered (the idea is there and correct, even in simple words), partial (partly right or vague), "
                  "missed (absent or wrong). Give evidence in plain words. Report a real factual mistake as "
                  "'misconception', else 'none'; informal wording is NOT a mistake. Write feedback in at most 2 short "
                  f"friendly sentences, starting with something they got right. The student feels "
                  f"{self.profile['feeling'].lower()} about this subject, so be encouraging. Do NOT output a number.")
        user = (f"Topic: {mod.title}\nQuestion: {q.question_text}\n"
                f"Expected ideas: {json.dumps(q.expected_key_points)}\n\nStudent answer:\n{answer}")
        with ThreadPoolExecutor(2) as ex:
            fa = ex.submit(call_llm, Grade, system, user, "Agent 2 · Judge A", self.tracer,
                           PRIMARY_MODEL, SECONDARY_MODEL, 0.0)
            fb = ex.submit(call_llm, Grade, system, user, "Agent 2 · Judge B", self.tracer,
                           SECONDARY_MODEL, PRIMARY_MODEL, 0.0) if panel else None
        grades = []
        for f in (fa, fb):
            if f is None:
                continue
            try:
                grades.append(f.result())
            except Exception as e:
                self.tracer.note("Orchestrator", f"judge unavailable, degrading gracefully: {str(e)[:60]}")
        if not grades:
            raise RuntimeError("Grading failed; please try again.")
        scores = [score_grade(g) for g in grades]
        final = round(sum(scores) / len(scores))
        agree = 100 - abs(scores[0] - scores[-1])
        if len(scores) == 2 and abs(scores[0] - scores[1]) > 25:
            self.tracer.note("Orchestrator", f"judges disagree ({scores[0]} vs {scores[1]}); using consensus mean")
        mis = [g.misconception for g in grades if g.misconception.strip().lower() not in ("none", "", "n/a")]
        return dict(score=final, passed=final >= self.pass_mark, pass_mark=self.pass_mark, agreement=agree,
                    judge_scores=scores, verdicts=[v.model_dump() for v in grades[0].verdicts],
                    misconceptions=mis[:1], feedback=grades[0].feedback)

    def _verdict(self, g):
        return "got_it" if g["passed"] else "almost" if g["score"] >= 40 else "not_yet"

    # ---- Warm-up chat -> placement
    def submit_warmup(self, answer):
        mod = self._analysis(self.warm_ids[self.warm_idx])
        g = self._grade(mod, self.question, answer, panel=False)
        self._say("student", answer, tag="Warm-up")
        self._say("coach", g["feedback"], tag="feedback", verdict=self._verdict(g))
        self.warm_results.append(dict(module_id=mod.module_id, question=self.question.question_text,
                                      answer=answer, score=g["score"], level=level_from_score(g["score"])))
        self.tracer.note("Orchestrator", f"warm-up {mod.module_id}: {g['score']}/100 -> "
                                         f"{level_from_score(g['score'])}")
        self.warm_idx += 1
        if self.warm_idx < len(self.warm_ids):
            self._gen_question(self._analysis(self.warm_ids[self.warm_idx]), "warmup")
        else:
            self._finish_warmup()
        return g

    def _finish_warmup(self):
        tested = {r["module_id"]: r for r in self.warm_results}
        fam_level = {"New to me": "Beginner", "Some background": "Intermediate", "Confident": "Advanced"}
        levels, last = {}, None
        for m in self.analysis_modules:
            if m.module_id in tested:
                lv = tested[m.module_id]["level"]
                last, basis = lv, "tested"
            else:
                lv = last or fam_level[self.familiarity[m.module_id]]
                if lv == "Advanced":                        # untested topics are never rated Advanced
                    lv = "Intermediate"
                if self.familiarity[m.module_id] == "New to me":
                    lv = "Beginner"
                basis = "estimated"
            levels[m.module_id] = dict(level=lv, basis=basis)
        drafts = [ModuleDraft(
            module_id=m.module_id, title=m.title, difficulty=m.difficulty,
            estimated_hours=m.estimated_hours * LEVEL_MULT[levels[m.module_id]["level"]],
            prerequisites=self.prereq[m.module_id], key_concepts=m.key_concepts,
            exam_weight=5 if m.module_id in self.emphasis else m.exam_weight) for m in self.analysis_modules]
        self.plan = build_plan(PlanDraft(course_title=self.course_title, modules=drafts), self.budget, self.tracer)
        skipped = []
        for m in self.plan.modules:
            m.level, m.level_basis = levels[m.module_id]["level"], levels[m.module_id]["basis"]
            r = tested.get(m.module_id)
            if r and r["level"] == "Advanced":              # shown real understanding: nothing to re-teach
                m.status, m.score, m.skipped, m.estimated_hours = "completed", r["score"], True, 0.0
                skipped.append(m.module_id)
        if skipped:
            self.tracer.note("Orchestrator", f"skipped {', '.join(skipped)}: mastery shown in the warm-up; "
                                             "hours released to the reserve")
        nxt = self.plan.next_module()
        self.placement = dict(levels=levels, skipped=skipped, start_with=nxt.module_id if nxt else None,
                              summary=self._placement_note(levels, nxt))
        self._say("coach", self.placement["summary"], tag="summary")
        self.phase = "summary"

    def _placement_note(self, levels, nxt):
        lines = [f"- {m.title}: {levels[m.module_id]['level']} ({levels[m.module_id]['basis']})"
                 for m in self.analysis_modules]
        qa = [f"Q: {r['question']}\nA: {r['answer']}\nScore: {r['score']}" for r in self.warm_results]
        system = ("You are Sage, a friendly coach. In 2-3 short sentences in plain words (for a student about "
                  "12-16 years old) say what the student seems to know well and what you will practise first. "
                  "Be warm and honest. No jargon, no lists, no emojis.")
        user = (f"Student name: {self.name}\nGoal: {self.profile['goal']}\nFeeling: {self.profile['feeling']}\n"
                f"Levels:\n" + "\n".join(lines) + "\n\nWarm-up:\n" + "\n\n".join(qa) +
                f"\n\nWe start with: {nxt.title if nxt else 'nothing, they already know it all'}")
        try:
            return call_llm(PlacementNote, system, user, "Agent 1 · Placement Coach", self.tracer,
                            temperature=0.5).summary
        except Exception:
            strong = [m.title for m in self.analysis_modules if levels[m.module_id]["level"] == "Advanced"]
            weak = [m.title for m in self.analysis_modules if levels[m.module_id]["level"] == "Beginner"]
            bits = []
            if strong:
                bits.append(f"You already know {', '.join(strong)} well.")
            if weak:
                bits.append(f"We'll spend extra time on {', '.join(weak)}.")
            bits.append(f"We'll start with {nxt.title}." if nxt else "You seem ready for the exam!")
            return f"{self.name}, thanks for answering! " + " ".join(bits)

    def start_sprint(self):
        self.phase = "study"
        self._advance()

    # ---- Study sprint
    def submit(self, answer):
        mod = self.plan.get(self.active_id)
        g = self._grade(mod, self.question, answer, panel=True)
        self._say("student", answer, tag=f"{mod.module_id} · {mod.title}")
        self._say("coach", g["feedback"], tag="feedback", verdict=self._verdict(g))
        mod.attempts += 1
        mod.score = g["score"]
        self.last_score = g["score"]
        self.history.append(dict(module_id=mod.module_id, question=self.question.question_text,
                                 answer=answer, score=g["score"], passed=g["passed"]))
        g["replan"] = None
        if g["passed"]:
            mod.status = "completed"
            self.tracer.note("Orchestrator", f"{mod.module_id} mastered ({g['score']}/100); unlocking dependents")
        else:
            self.misconceptions += g["misconceptions"]
            gaps = [v["key_point"] for v in g["verdicts"] if v["verdict"] != "covered"]
            if mod.is_remediation:
                if mod.attempts >= 2:
                    mod.status = "flagged"
                    self.tracer.note("Orchestrator", f"{mod.module_id} flagged: recommend human tutor")
            elif mod.attempts >= MAX_ATTEMPTS:
                mod.status = "flagged"
                self.tracer.note("Orchestrator", f"{mod.module_id} flagged after {mod.attempts} attempts")
            else:
                system = ("You are Agent 3 (Remediation Designer). Design a tiny 0.5-1.0h practice step that targets "
                          "ONLY the student's gaps: 2-3 key ideas and one simple 10-minute activity. Use plain, "
                          "friendly words a 12-year-old would understand.")
                user = (f"Failed topic: {mod.title}\nGaps: {json.dumps(gaps)}\n"
                        f"Misconception: {json.dumps(g['misconceptions'])}\nFeedback: {g['feedback']}")
                rem = call_llm(Remediation, system, user, "Agent 3 · Remediation Designer", self.tracer)
                g["replan"] = insert_remediation(self.plan, mod.module_id, rem)
                self.tracer.note("Agent 3 · Graph Surgery (deterministic)", g["replan"])
        self._advance()
        return g

    def _advance(self):
        nxt = self.plan.next_module()
        if nxt is None:
            self.active_id, self.question = None, None
            self.phase = "done"
            self._say("coach", f"That's everything, {self.name}! Your exam readiness is "
                               f"{self.plan.readiness()}/100.", tag="summary")
            self.tracer.note("Orchestrator", f"Sprint complete. Readiness {self.plan.readiness()}/100")
            return
        self.active_id = nxt.module_id
        self._gen_question(nxt, "study")

    # ---- Simulated student: used ONLY by autopilot, never by the manual flow
    def simulate(self, level, mod, question):
        persona = ("a 12-year-old who only half understands. Write one or two short sentences in simple everyday "
                   "words. Be a little vague and include one small mistake."
                   if level == "weak" else
                   "a 12-year-old who understands well. Write two short sentences in simple everyday words; you "
                   "may use a tiny real-life comparison.")
        out = call_llm(SimAnswer, f"You are {persona} No jargon, no lists, no formatting, no meta commentary.",
                       f"Topic: {mod.title}\nQuestion: {question.question_text}",
                       f"Simulated student [{level}]", self.tracer, temperature=0.8)
        return out.answer

    def autopilot(self, max_steps=20):
        """Generator of (event, answer, grade). A simulated student does the warm-up (strong, weak, strong),
        then the sprint, failing the first core module once to show live replanning."""
        pattern, i = ["strong", "weak", "strong"], 0
        while self.phase == "warmup":
            mod = self._analysis(self.warm_ids[self.warm_idx])
            ans = self.simulate(pattern[i % 3], mod, self.question)
            i += 1
            yield "warm_answer", ans, None
            yield "warm_graded", ans, self.submit_warmup(ans)
        yield "summary", None, None
        self.start_sprint()
        yield "plan", None, None
        failed_once = False
        for _ in range(max_steps):
            if self.active_id is None:
                return
            mod = self.plan.get(self.active_id)
            level = "weak" if (not failed_once and not mod.is_remediation) else "strong"
            failed_once = failed_once or level == "weak"
            ans = self.simulate(level, mod, self.question)
            yield "answer", ans, None
            yield "graded", ans, self.submit(ans)

    def export(self):
        return json.dumps(dict(plan=self.plan.model_dump() if self.plan else None, profile=self.profile,
                               placement=self.placement, conversation=self.transcript, history=self.history,
                               confirmed_prerequisites=self.confirmed_edges, familiarity=self.familiarity,
                               student_notes=self.notes, misconceptions=self.misconceptions,
                               readiness=self.plan.readiness() if self.plan else 0,
                               trace=self.tracer.events), indent=2)
