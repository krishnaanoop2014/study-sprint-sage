"""engine.py - Sage: conversational planner, guardrails, agents, test and revision loop."""
import json, os, re, time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from groq import Groq

PRIMARY_MODEL = "openai/gpt-oss-120b"
SECONDARY_MODEL = "openai/gpt-oss-20b"
PASS_MARK = 65
RESERVE_FRAC = 0.15      # share of the time budget held back for revision steps
MAX_MODULES = 7
MAX_ROWS = 14            # topics + revision steps shown in the plan table
WARMUP_COUNT = 3         # short placement questions before the plan is built
MAX_TEST_Q = 6
MATERIAL_CAP = 20000     # characters of uploaded material kept
LEVELS = ["Beginner", "Intermediate", "Advanced"]
LEVEL_MULT = {"Beginner": 1.25, "Intermediate": 1.0, "Advanced": 0.7}   # study-time multiplier

GREETING = ("Hi! I'm Sage 🦉, your study buddy. Tell me what you're studying, how many days are left before "
            "your exam, and how many hours a day you can study. Just write it like you'd tell a friend. "
            "If your school gave you a syllabus or notes, you can upload them too (optional).")
DEMO_OPENING = ("Hi! I'm studying maths, science and English. My exam is in 5 days and I can study 2 hours "
                "every day. Fractions and photosynthesis are hard for me.")

NO_RE = re.compile(r"^\s*(no\b|nope|nah|none\b|nothing|not really|any order|i (do not|don'?t) (think|know)|"
                   r"not sure|skip|n/?a\b)", re.I)
HINT_RE = re.compile(r"^\s*(hint\b|give me a hint|i need a hint|help\b)", re.I)
TEST_RE = re.compile(r"\b(test me|quiz me|take a test|start the test|give me a test)\b", re.I)


def mins(hours: float) -> int:
    return max(5, int(round(hours * 60 / 5)) * 5)


def join_and(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# ---------------------------------------------------------------- uploaded material
def extract_text(path: str) -> str:
    """Read a student's own syllabus or notes (txt, md, pdf, docx)."""
    p = path.lower()
    if p.endswith((".txt", ".md", ".csv")):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    if p.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError:
            raise RuntimeError("PDF support needs the 'pypdf' package.")
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(path).pages[:60])
    if p.endswith(".docx"):
        try:
            import docx
        except ImportError:
            raise RuntimeError("Word support needs the 'python-docx' package.")
        return "\n".join(par.text for par in docx.Document(path).paragraphs)
    raise ValueError("Please upload a PDF, Word (.docx) or text file.")


def relevant_excerpt(material: str, query: str, limit: int = 1500) -> str:
    """Tiny keyword retrieval: the paragraphs of the student's material that best match the query."""
    if not material.strip():
        return ""
    words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 3}
    paras = [x.strip() for x in re.split(r"\n\s*\n|\n", material) if len(x.strip()) > 25]
    if not paras:
        return material[:limit]
    scored = sorted(range(len(paras)), key=lambda i: -sum(w in paras[i].lower() for w in words))
    keep = sorted(i for i in scored[:4] if sum(w in paras[i].lower() for w in words) > 0) or [0]
    return "\n".join(paras[i] for i in keep)[:limit]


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
class Intake(BaseModel):
    topics: List[str] = Field(description="Subjects, chapters or topics the student wants to study, in their own "
                                          "words. Empty list if none were mentioned.")
    days: int = Field(description="Days left before the exam (a week = 7). 0 if not said.")
    hours_per_day: float = Field(description="Hours per day the student can study. 0 if not said.")
    name: str = Field(description="The student's first name, or an empty string.")
    hard_topics: List[str] = Field(description="Topics the student says are hard or scary. Empty list if none.")


class AnalysisModule(BaseModel):
    module_id: str = Field(description="M1, M2, ... in learning order")
    title: str = Field(description="Short plain-words title a student would recognise")
    difficulty: Literal["Beginner", "Intermediate", "Advanced"]
    estimated_hours: float
    key_concepts: List[str] = Field(description="3 to 4 core ideas, in plain words")
    exam_weight: int = Field(description="Likely exam importance, 1 (minor) to 5 (critical)")


class TopicAnalysis(BaseModel):
    course_title: str
    modules: List[AnalysisModule]


class PrereqPair(BaseModel):
    before_id: str = Field(description="Module that must be learned first")
    after_id: str = Field(description="Module that needs the first one")


class PrereqParse(BaseModel):
    pairs: List[PrereqPair]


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


class QuizQ(BaseModel):
    module_id: str = Field(description="The topic ID this question tests")
    question_text: str = Field(description="One short question in plain everyday words, max 30 words")
    expected_key_points: List[str] = Field(description="2 to 3 ideas a good answer includes, in plain words")


class QuizPaper(BaseModel):
    questions: List[QuizQ]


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


class Explain(BaseModel):
    answer: str = Field(description="A clear answer in plain words, at most 110 words")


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
    status: str = "pending"          # pending | completed
    is_remediation: bool = False
    micro_exercise: str = ""
    score: Optional[int] = None      # last test or placement score
    level: str = ""                  # Beginner | Intermediate | Advanced
    reason: str = ""                 # why this topic got this time, in plain words
    skipped: bool = False            # already known from the placement questions
    self_marked: bool = False        # the student ticked it
    needs_revision: bool = False     # missed in the test


class Plan(BaseModel):
    course_title: str
    total_hours: float
    modules: List[Module]

    def get(self, mid):
        return next(m for m in self.modules if m.module_id == mid)

    def allocated(self):
        return round(sum(m.estimated_hours for m in self.modules), 2)

    def order(self):
        return topo_order(self.modules)

    def pending(self):
        return [m for m in self.modules if m.status == "pending"]

    def next_module(self):
        done = {m.module_id for m in self.modules if m.status == "completed"}
        order, _ = self.order()
        for mid in order:
            m = self.get(mid)
            if m.status == "pending" and all(p in done for p in m.prerequisites):
                return m
        pend = self.pending()
        return pend[0] if pend else None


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


def insert_remediation(plan: Plan, failed_id: str, rem: Remediation, reason: str = "") -> str:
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
               level="Beginner", reason=reason)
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
    """phase: intake -> prereq -> check -> plan.  In 'plan' the student ticks topics, chats, and takes tests."""

    def __init__(self):
        self.tracer, self.plan, self.phase = Tracer(), None, "intake"
        self.transcript: List[dict] = []
        self.name, self.topics, self.hard = "", [], []
        self.days, self.hpd, self.budget, self.intake_turns = 0, 0.0, 0.0, 0
        self.material, self.material_files = "", []
        self.course_title, self.analysis_modules, self.prereq = "", [], {}
        self.warm_ids, self.warm_idx, self.warm_results, self.question = [], 0, [], None
        self.placement, self.notice, self.pass_mark = {}, "", PASS_MARK
        self.test: List[dict] = []
        self.test_done, self.last_test = False, None
        self.misconceptions: List[str] = []

    # ---- helpers
    def _say(self, role, text, verdict=""):
        self.transcript.append(dict(role=role, text=text, verdict=verdict))

    def begin(self):
        if not self.transcript:
            self._say("coach", GREETING)

    def _analysis(self, mid):
        return next(m for m in self.analysis_modules if m.module_id == mid)

    def _is_hard(self, title):
        t = title.lower()
        return any(h.lower() in t or t in h.lower() for h in self.hard if h.strip())

    def core(self):
        return [m for m in self.plan.modules if not m.is_remediation] if self.plan else []

    # ---- optional uploaded material (different schools, different syllabi)
    def add_material(self, name, text):
        text = (text or "").strip()
        if len(text) < 20:
            raise ValueError(f"I couldn't read any text in {name}. If it is a scanned image, please try a typed file.")
        room = MATERIAL_CAP - len(self.material)
        if room <= 0:
            raise ValueError("That's plenty of material already. Press Start over to begin with a new set.")
        self.material += f"\n\n=== {name} ===\n" + text[:room]
        self.material_files.append(dict(name=name, chars=min(len(text), room)))
        self.tracer.note("Student", f"uploaded {name} ({min(len(text), room)} characters)")
        self.begin()
        if self.plan:
            self._say("coach", f"Thanks! I read {name}. I'll use it when I explain things and write your tests.")
        else:
            self._say("coach", f"Thanks! I read {name}. I'll build your plan from it. Now tell me how many days "
                               "are left and how many hours a day you can study.")

    def clear_material(self):
        if self.material:
            self.tracer.note("Student", "removed uploaded material")
        self.material, self.material_files = "", []

    # ---- one entry point for everything typed in the chat
    def handle(self, text, echo=True):
        text = (text or "").strip()
        n = len(self.transcript)
        try:
            if echo:
                self._say("student", text)
            if self.phase == "intake":
                self._intake(text)
            elif self.phase == "prereq":
                self._prereq(text)
            elif self.phase == "check":
                self._check(text)
            else:
                self._qa(text)
        except Exception:
            del self.transcript[n:]
            raise

    # ---- Step 1: listen. Agent 1 extracts facts; code decides what is still missing.
    def _intake(self, text):
        system = ("You are Agent 1 (Listener) for a study planner. Read the student's message and extract: the "
                  "subjects/chapters/topics they study (their own words), days until the exam (a week = 7, two "
                  "weeks = 14, tomorrow = 1), hours they can study per day (an hour and a half = 1.5), their first "
                  "name, and any topics they say are hard. Use 0 or empty values for anything not said. Never guess.")
        known = (f"Already known: topics={self.topics}, days={self.days or 'unknown'}, "
                 f"hours per day={self.hpd or 'unknown'}.\nNew message:\n{text}")
        info = call_llm(Intake, system, known, "Agent 1 · Listener", self.tracer)
        self.intake_turns += 1
        for t in info.topics:
            if t.strip() and t.strip().lower() not in [x.lower() for x in self.topics] and len(self.topics) < 12:
                self.topics.append(t.strip())
        for t in info.hard_topics:
            if t.strip() and t.strip().lower() not in [x.lower() for x in self.hard]:
                self.hard.append(t.strip())
        if info.days > 0:
            self.days = min(60, max(1, int(info.days)))
        if info.hours_per_day > 0:
            self.hpd = min(12.0, max(0.5, round(info.hours_per_day * 2) / 2))
        if info.name.strip() and not self.name:
            self.name = info.name.strip()[:30]
        self.tracer.note("Student", f"told Sage: topics={self.topics}, days={self.days}, hours/day={self.hpd}, "
                                    f"hard={self.hard}")
        defaults = []
        if self.intake_turns >= 3:                       # never nag forever
            if not self.days:
                self.days, defaults = 5, defaults + ["5 days"]
            if not self.hpd:
                self.hpd, defaults = 2.0, defaults + ["2 hours a day"]
        asks = []
        if not self.topics and not self.material:
            asks.append("which subjects or chapters you're studying (or upload your syllabus)")
        if not self.days:
            asks.append("how many days are left before your exam")
        if not self.hpd:
            asks.append("how many hours a day you can study")
        if asks:
            got = bool(self.topics or self.days or self.hpd or self.material)
            lead = (f"Thanks{', ' + self.name if self.name else ''}! " if got else "Hmm, I didn't catch that. ")
            self._say("coach", f"{lead}Could you also tell me {join_and(asks)}?")
            return
        self._after_intake(defaults)

    def _after_intake(self, defaults):
        self.budget = round(self.days * self.hpd, 2)
        usable = round(self.budget * (1 - RESERVE_FRAC), 2)
        parts = []
        if self.topics:
            parts.append("The student says they are studying: " + "; ".join(self.topics))
        if self.hard:
            parts.append("They find these hard: " + "; ".join(self.hard))
        if self.material:
            parts.append("The student's OWN syllabus or notes (treat as the real syllabus):\n" + self.material[:8000])
        system = ("You are Agent 1 (Study Planner) helping a school or university student. Turn what the student "
                  "wrote into 3-7 study topics in a sensible learning order, IDs M1..Mn. If the student named only "
                  "subjects, split each subject into 1-2 main topics. If they named chapters or topics, or gave "
                  "their own syllabus, keep their words and structure. Use short plain-words titles and key ideas. "
                  f"Hours should total about {usable}h. exam_weight 1-5. course_title: a short name.")
        analysis = call_llm(TopicAnalysis, system, "\n\n".join(parts), "Agent 1 · Planner", self.tracer)
        self._clean_analysis(analysis)
        listing = "\n".join(f"• {m.title}" for m in self.analysis_modules)
        note = (f" (You didn't say, so I used {join_and(defaults)}.)" if defaults else "")
        self._say("coach", f"Great{', ' + self.name if self.name else ''}! I'll plan for {self.days} days at "
                           f"{self.hpd:g} hours a day.{note} Here are the topics:\n{listing}")
        self._say("coach", "One quick question: does any topic have to be learned before another one? For example: "
                           "\"learn Fractions before Decimals\". Write it, or just say no.")
        self.phase = "prereq"

    def _clean_analysis(self, analysis: TopicAnalysis):
        if not analysis.modules:
            raise RuntimeError("Agent 1 returned no topics.")
        if len(analysis.modules) > MAX_MODULES:
            self.tracer.note("Guardrail", f"{len(analysis.modules)} topics proposed; keeping first {MAX_MODULES}")
        self.analysis_modules = [
            m.model_copy(update=dict(module_id=f"M{i+1}", exam_weight=min(5, max(1, m.exam_weight)),
                                     estimated_hours=max(0.25, m.estimated_hours), key_concepts=m.key_concepts[:4]))
            for i, m in enumerate(analysis.modules[:MAX_MODULES])]
        self.course_title = analysis.course_title

    # ---- Step 2: ONE question about order. The student decides; the AI never assumes.
    def _prereq(self, text):
        self.prereq = {m.module_id: [] for m in self.analysis_modules}
        said = "any order"
        if not NO_RE.match(text):
            listing = "\n".join(f"{m.module_id}: {m.title}" for m in self.analysis_modules)
            system = ("Map the student's message to pairs of topics where before_id must be learned before "
                      "after_id. Use only the IDs given. If the message says there are no such rules, return an "
                      "empty list.")
            parsed = call_llm(PrereqParse, system, f"Topics:\n{listing}\n\nStudent said:\n{text}",
                              "Agent 1 · Order Parser", self.tracer, temperature=0.0)
            ids, pairs = {m.module_id for m in self.analysis_modules}, []
            for p in parsed.pairs:
                if p.before_id in ids and p.after_id in ids and p.before_id != p.after_id:
                    if p.before_id not in self.prereq[p.after_id]:
                        self.prereq[p.after_id].append(p.before_id)
                        pairs.append(f"{self._analysis(p.before_id).title} before {self._analysis(p.after_id).title}")
                else:
                    self.tracer.note("Guardrail", f"ignored invalid order rule {p.before_id}->{p.after_id}")
            if pairs:
                said = "; ".join(pairs)
        self.tracer.note("Student", f"order rules: {said}")
        self._say("coach", ("Got it: " + said + "." if said != "any order"
                            else "No problem, any order works."))
        self.warm_ids = ([m.module_id for m in self.analysis_modules] if len(self.analysis_modules) <= WARMUP_COUNT
                         else [self.analysis_modules[i].module_id
                               for i in sorted({0, len(self.analysis_modules) // 2, len(self.analysis_modules) - 1})])
        self.warm_idx, self.warm_results = 0, []
        self._say("coach", f"Now {len(self.warm_ids)} quick, easy questions so I can see what you already know. "
                           "Answer in your own words. Short is fine, and \"I don't know\" is okay too!")
        self.phase = "check"
        self._gen_check_question()

    # ---- Step 3: simple placement questions
    def _gen_check_question(self):
        mod = self._analysis(self.warm_ids[self.warm_idx])
        asked = [r["question"] for r in self.warm_results if r["module_id"] == mod.module_id]
        extra = relevant_excerpt(self.material, mod.title + " " + " ".join(mod.key_concepts), 800)
        system = ("You are Agent 2, a friendly tutor. Write ONE short question in plain everyday words, as if "
                  "talking to a 12-year-old. At most 25 words, one idea only, an easy starter, no jargon (or explain "
                  "it in brackets), not a definition and not multiple choice. Add a one-sentence hint and 2-3 ideas "
                  "a good answer includes, in plain words. Do not repeat earlier questions.")
        user = (f"Topic: {mod.title}\nIdeas: {', '.join(mod.key_concepts)}\n"
                f"The student finds these hard: {', '.join(self.hard) or 'nothing said'}\n"
                f"From the student's own material (optional): {extra or 'none'}\n"
                f"Earlier questions to avoid: {json.dumps(asked)}")
        self.question = call_llm(Question, system, user, "Agent 2 · Examiner [check]", self.tracer, temperature=0.7)
        self._say("coach", f"Question {self.warm_idx + 1} of {len(self.warm_ids)}: {self.question.question_text}")

    def _grade(self, mod, q, answer, panel=True):
        system = ("You are a kind, fair teacher grading a short answer. The student may be a beginner or a child "
                  "and may use everyday words, comparisons, or very short sentences. Judge whether they understand "
                  "the IDEA, not whether they used technical words. For EACH expected idea give a verdict: "
                  "covered (the idea is there and correct, even in simple words), partial (partly right or vague), "
                  "missed (absent or wrong). Give evidence in plain words. Report a real factual mistake as "
                  "'misconception', else 'none'; informal wording is NOT a mistake. Write feedback in at most 2 short "
                  "friendly sentences, starting with something they got right. Do NOT output a number.")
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
        if len(scores) == 2 and abs(scores[0] - scores[1]) > 25:
            self.tracer.note("Orchestrator", f"judges disagree ({scores[0]} vs {scores[1]}); using consensus mean")
        mis = [g.misconception for g in grades if g.misconception.strip().lower() not in ("none", "", "n/a")]
        return dict(score=final, passed=final >= self.pass_mark, pass_mark=self.pass_mark,
                    agreement=100 - abs(scores[0] - scores[-1]), judge_scores=scores,
                    verdicts=[v.model_dump() for v in grades[0].verdicts], misconceptions=mis[:1],
                    feedback=grades[0].feedback)

    @staticmethod
    def _verdict(g):
        return "got_it" if g["passed"] else "almost" if g["score"] >= 40 else "not_yet"

    def _check(self, text):
        mod = self._analysis(self.warm_ids[self.warm_idx])
        if HINT_RE.match(text):
            self._say("coach", f"Here's a hint: {self.question.hint}")
            return
        g = self._grade(mod, self.question, text, panel=False)
        self._say("coach", g["feedback"], verdict=self._verdict(g))
        self.warm_results.append(dict(module_id=mod.module_id, question=self.question.question_text, answer=text,
                                      score=g["score"], level=level_from_score(g["score"])))
        self.tracer.note("Orchestrator", f"check {mod.module_id}: {g['score']}/100 -> {level_from_score(g['score'])}")
        self.warm_idx += 1
        if self.warm_idx < len(self.warm_ids):
            self._gen_check_question()
        else:
            self._finish_check()

    # ---- Step 4: build the personal plan
    def _finish_check(self):
        tested = {r["module_id"]: r for r in self.warm_results}
        levels, last = {}, None
        for m in self.analysis_modules:
            if m.module_id in tested:
                lv, basis = tested[m.module_id]["level"], "tested"
                last = lv
            else:
                lv, basis = last or "Intermediate", "estimated"
                if lv == "Advanced":                       # untested topics are never rated Advanced
                    lv = "Intermediate"
                if self._is_hard(m.title):
                    lv, basis = "Beginner", "hard"
            levels[m.module_id] = dict(level=lv, basis=basis)
        drafts = [ModuleDraft(
            module_id=m.module_id, title=m.title, difficulty=m.difficulty,
            estimated_hours=m.estimated_hours * LEVEL_MULT[levels[m.module_id]["level"]],
            prerequisites=self.prereq.get(m.module_id, []), key_concepts=m.key_concepts,
            exam_weight=m.exam_weight) for m in self.analysis_modules]
        self.plan = build_plan(PlanDraft(course_title=self.course_title, modules=drafts), self.budget,
                               self.tracer)
        reasons = {"Beginner": "Your answer showed this is new, so it gets extra time.",
                   "Intermediate": "You know some of this, so it gets a normal amount of time.",
                   "Advanced": "You already know this, so I skipped it."}
        skipped = []
        for m in self.plan.modules:
            lv = levels[m.module_id]
            m.level = lv["level"]
            m.reason = ("You said this is hard, so it gets extra time." if lv["basis"] == "hard"
                        else "Planned from your other answers." if lv["basis"] == "estimated"
                        else reasons[lv["level"]])
            r = tested.get(m.module_id)
            if r and r["level"] == "Advanced":
                m.status, m.score, m.skipped, m.estimated_hours = "completed", r["score"], True, 0.0
                skipped.append(m.module_id)
        if skipped:
            self.tracer.note("Orchestrator", f"skipped {', '.join(skipped)}: mastery shown in the check; "
                                             "hours released to the reserve")
        nxt = self.plan.next_module()
        self.placement = dict(levels=levels, skipped=skipped, start_with=nxt.module_id if nxt else None)
        self._say("coach", self._placement_note(levels, nxt))
        self._say("coach", "Your plan is on the right. Tick each topic when you finish studying it, ask me anything "
                           "(like \"explain my next topic\"), and press Take a test when you're ready.")
        self.phase = "plan"

    def _placement_note(self, levels, nxt):
        lines = [f"- {m.title}: {levels[m.module_id]['level']} ({levels[m.module_id]['basis']})"
                 for m in self.analysis_modules]
        qa = [f"Q: {r['question']}\nA: {r['answer']}\nScore: {r['score']}" for r in self.warm_results]
        system = ("You are Sage, a friendly coach. In 2-3 short sentences in plain words (for a student about "
                  "12-16 years old) say what the student seems to know well and what you will practise first. "
                  "Be warm and honest. No jargon, no lists, no emojis.")
        user = (f"Student name: {self.name or 'unknown'}\nLevels:\n" + "\n".join(lines) + "\n\nCheck:\n" +
                "\n\n".join(qa) + f"\n\nWe start with: {nxt.title if nxt else 'nothing, they already know it all'}")
        try:
            return call_llm(PlacementNote, system, user, "Agent 1 · Placement Coach", self.tracer,
                            temperature=0.5).summary
        except Exception:
            strong = [m.title for m in self.analysis_modules if levels[m.module_id]["level"] == "Advanced"]
            weak = [m.title for m in self.analysis_modules if levels[m.module_id]["level"] == "Beginner"]
            bits = []
            if strong:
                bits.append(f"You already know {join_and(strong)} well.")
            if weak:
                bits.append(f"We'll spend extra time on {join_and(weak)}.")
            bits.append(f"We'll start with {nxt.title}." if nxt else "You seem ready for the exam!")
            return f"{self.name or 'Thanks'}, thanks for answering! " + " ".join(bits)

    # ---- Ask Sage anything (ChatGPT-style help, using the student's own material when available)
    def _qa(self, text):
        if not self.plan:
            self._say("coach", "Let's finish the setup first.")
            return
        if TEST_RE.search(text):
            self._say("coach", "Open the Test tab on the right and press Build my test. I'll ask one question per topic.")
            return
        nxt = self.plan.next_module()
        if re.search(r"\bnext topic\b|\bwhat (should|do) i (study|do) (first|next)\b", text, re.I):
            if not nxt:
                self._say("coach", "You've ticked everything! Open the Test tab to check what needs revision.")
                return
            text = f"Please explain {nxt.title} simply, and tell me what to focus on."
        topics = ", ".join(m.title for m in self.core())
        excerpt = relevant_excerpt(self.material, text, 1500)
        system = ("You are Sage, a friendly study buddy for a school student. Answer in plain words with short "
                  "sentences, at most 110 words, with one tiny everyday example when it helps. If the student's own "
                  "material is given, rely on it first. If you are not sure, say so honestly. Do not use headings.")
        user = (f"Student's topics: {topics}\nStudent's own material (optional): {excerpt or 'none'}\n\n"
                f"Student asks: {text}")
        out = call_llm(Explain, system, user, "Agent 2 · Tutor", self.tracer, temperature=0.4)
        self._say("coach", out.answer)

    # ---- Ticking topics (the student's own progress marks)
    def set_done(self, mid, done):
        if not self.plan:
            return
        m = self.plan.get(mid)
        if done and m.status != "completed":
            m.status, m.self_marked = "completed", True
            m.needs_revision = False
            self.notice = ""
            self.tracer.note("Student", f"ticked {mid} as finished")
            if all(x.status == "completed" for x in self.plan.modules):
                self._say("coach", "You've ticked everything! 🎉 Open the Test tab to see what still needs revision.")
        elif not done and m.status == "completed" and not m.skipped:
            m.status, m.self_marked = "pending", False
            self.tracer.note("Student", f"unticked {mid}")

    # ---- Test: one question per topic, graded fairly, wrong topics flagged for revision
    def build_test(self, scope="done"):
        if not self.plan:
            raise ValueError("Finish the chat first so I can build your plan.")
        core = self.core()
        if scope == "done":
            mods = [m for m in core if m.status == "completed" and not m.skipped]
        else:
            mods = list(core)
        if not mods:
            raise ValueError("Tick at least one topic you've studied first, or choose 'All topics'.")
        mods = sorted(mods, key=lambda m: (-m.exam_weight, m.module_id))[:MAX_TEST_Q]
        listing = "\n".join(f"{m.module_id}: {m.title} (ideas: {', '.join(m.key_concepts)})" for m in mods)
        extra = relevant_excerpt(self.material, " ".join(m.title for m in mods), 1500)
        system = ("You are Agent 2 (Test Writer) for a school student. Write exactly ONE short question per topic "
                  "listed, in plain everyday words, at most 30 words, asking them to explain or apply an idea "
                  "(not a definition, not multiple choice). Use each topic's module_id. Give 2-3 ideas a good answer "
                  "includes, in plain words. If the student's own material is given, base the questions on it.")
        paper = call_llm(QuizPaper, system, f"Topics:\n{listing}\n\nStudent's own material (optional): "
                                             f"{extra or 'none'}", "Agent 2 · Test Writer", self.tracer,
                         temperature=0.5)
        wanted, seen, self.test = {m.module_id for m in mods}, set(), []
        for q in paper.questions:
            if q.module_id in wanted and q.module_id not in seen and q.question_text.strip():
                seen.add(q.module_id)
                self.test.append(dict(module_id=q.module_id, title=self.plan.get(q.module_id).title,
                                      question=q.question_text.strip(), key_points=q.expected_key_points[:3]))
        dropped = wanted - seen
        if dropped:
            self.tracer.note("Guardrail", f"test writer skipped {sorted(dropped)}; testing the rest")
        if not self.test:
            raise RuntimeError("I couldn't write the test. Please try again.")
        self.test_done, self.last_test = False, self.last_test
        self.tracer.note("Orchestrator", f"test built: {len(self.test)} questions")
        return self.test

    def submit_test(self, answers):
        if not self.test:
            raise ValueError("Build a test first.")
        answers = (list(answers) + [""] * len(self.test))[:len(self.test)]
        if not any((a or "").strip() for a in answers):
            raise ValueError("Write at least one answer first.")

        panel = len(self.test) <= 4
        if not panel:
            self.tracer.note("Orchestrator", "large test: one judge per answer to stay within rate limits")

        def work(i):
            t, a = self.test[i], (answers[i] or "").strip()
            if not a:
                return dict(score=0, passed=False, verdicts=[dict(key_point=k, verdict="missed", evidence="absent")
                                                              for k in t["key_points"]],
                            misconceptions=[], feedback="You skipped this one, so let's revise it.")
            q = Question(question_text=t["question"], hint="", expected_key_points=t["key_points"])
            return self._grade(self.plan.get(t["module_id"]), q, a, panel=panel)

        with ThreadPoolExecutor(3) as ex:
            grades = list(ex.map(work, range(len(self.test))))
        rows, failed = [], []
        for t, g in zip(self.test, grades):
            m = self.plan.get(t["module_id"])
            m.score = g["score"]
            missed = [v["key_point"] for v in g["verdicts"] if v["verdict"] != "covered"][:2]
            rows.append(dict(module_id=m.module_id, title=m.title, score=g["score"], passed=g["passed"],
                             feedback=g["feedback"], missed=missed, misconception=(g["misconceptions"] or [""])[0]))
            if g["passed"]:
                m.needs_revision = False
                if m.status != "completed":
                    m.status = "completed"
                    m.reason = "You passed the test on this, so it's done."
            else:
                failed.append((m, g, missed))
                self.misconceptions += g["misconceptions"]
        # Agent 3 designs one revision step per missed topic (in parallel), code inserts them
        def design(item):
            m, g, missed = item
            system = ("You are Agent 3 (Revision Designer). Design a tiny 0.5-1.0h revision step that targets ONLY "
                      "what the student got wrong: 2-3 key ideas and one simple 10-minute activity. Use plain, "
                      "friendly words a 12-year-old would understand.")
            user = (f"Topic: {m.title}\nIdeas they missed: {json.dumps(missed)}\n"
                    f"Mistake: {json.dumps(g['misconceptions'])}\nFeedback: {g['feedback']}")
            return call_llm(Remediation, system, user, "Agent 3 · Revision Designer", self.tracer)

        added = []
        if failed:
            with ThreadPoolExecutor(3) as ex:
                designs = list(ex.map(design, failed))
            for (m, g, missed), rem in zip(failed, designs):
                m.status, m.self_marked, m.needs_revision = "pending", False, True
                m.reason = "You missed this in the test. Let's revise it."
                msg = insert_remediation(self.plan, m.module_id, rem, reason="Short revision of what you missed.")
                self.tracer.note("Agent 3 · Graph Surgery (deterministic)", msg)
                added.append(m.title)
            self.notice = (f"I added revision steps for: {join_and(added)}. "
                           "Check the Still to study tab for your new schedule.")
        else:
            self.notice = ""
        self.test_done = True
        passed = [r["title"] for r in rows if r["passed"]]
        self.last_test = dict(total=len(rows), passed=len(passed), rows=rows, revise=added, readiness=self.readiness())
        bits = [f"Test finished: you passed {len(passed)} of {len(rows)} topics."]
        if passed:
            bits.append(f"Well done on {join_and(passed)}! 🎉")
        if added:
            parts = [f"{r['title']}" + (f" (you missed: {join_and(r['missed'])})" if r["missed"] else "")
                     for r in rows if not r["passed"]]
            bits.append(f"Let's revise {join_and(parts)}. I added short revision steps to your plan.")
        else:
            bits.append("Nothing needs revising right now. Great job!")
        self._say("coach", " ".join(bits), verdict="got_it" if not added else "almost")
        self.tracer.note("Orchestrator", f"test result {len(passed)}/{len(rows)}; revise: {added or 'none'}")
        return self.last_test

    def readiness(self):
        scored = [m for m in self.core() if m.score is not None]
        tw = sum(m.exam_weight for m in scored)
        return round(sum(m.exam_weight * m.score for m in scored) / tw) if tw else None

    # ---- Simulated student: used ONLY by the hands-free demo, never by the real flow
    def simulate(self, level, title, question_text):
        persona = ("a 12-year-old who only half understands. Write one or two short sentences in simple everyday "
                   "words. Be a little vague and include one small mistake."
                   if level == "weak" else
                   "a 12-year-old who understands well. Write two short sentences in simple everyday words; you "
                   "may use a tiny real-life comparison.")
        out = call_llm(SimAnswer, f"You are {persona} No jargon, no lists, no formatting, no meta commentary.",
                       f"Topic: {title}\nQuestion: {question_text}", f"Simulated student [{level}]", self.tracer,
                       temperature=0.8)
        return out.answer

    def autopilot(self):
        """Generator for the hands-free demo. Yields after every visible step."""
        def say_then_handle(text):
            self._say("student", text)
            yield
            self.handle(text, echo=False)
            yield
        yield from say_then_handle(DEMO_OPENING)
        if self.phase == "intake":                       # the AI missed something: say it plainly
            yield from say_then_handle("I'm studying maths, science and English. 5 days, 2 hours a day.")
        if self.phase == "prereq":
            yield from say_then_handle("No, any order is fine.")
        pattern, i = ["strong", "weak", "strong"], 0
        while self.phase == "check":
            mod = self._analysis(self.warm_ids[self.warm_idx])
            ans = self.simulate(pattern[i % 3], mod.title, self.question.question_text)
            i += 1
            yield from say_then_handle(ans)
        yield from say_then_handle("Can you explain my next topic?")
        # the student "studies" two topics and ticks them
        for m in [x for x in self.core() if x.status == "pending"][:2]:
            self.set_done(m.module_id, True)
            yield
        self.build_test("done")
        yield "test_built"
        answers = [self.simulate("weak" if k == 0 else "strong", t["title"], t["question"])
                   for k, t in enumerate(self.test)]
        yield ("test_answers", answers)
        self.submit_test(answers)
        yield "test_graded"

    def export(self):
        return json.dumps(dict(plan=self.plan.model_dump() if self.plan else None, student=dict(
            name=self.name, topics=self.topics, hard_topics=self.hard, days=self.days, hours_per_day=self.hpd),
            placement=self.placement, conversation=self.transcript, material_files=self.material_files,
            last_test=self.last_test, misconceptions=self.misconceptions, readiness=self.readiness(),
            trace=self.tracer.events), indent=2)
