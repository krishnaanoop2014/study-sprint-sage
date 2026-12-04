"""Tests run with a fake LLM, so they need no API key and no network."""
import engine
from engine import *


def mk(i, prereq):
    return ModuleDraft(module_id=f"M{i}", title=f"T{i}", difficulty="Beginner", estimated_hours=2,
                       prerequisites=prereq, key_concepts=["a"], exam_weight=3)


def am(i):
    return AnalysisModule(module_id=f"M{i}", title=f"T{i}", difficulty="Beginner", estimated_hours=2,
                          key_concepts=["a"], exam_weight=3)


def dc(a, b, likely):
    return DependencyCandidate(prerequisite_id=a, dependent_id=b, reason="r", likely_required=likely)


SEEN, SYSTEMS = [], []
PROFILE = dict(nickname="Mia", style="Real-life examples", goal="Do well", feeling="Nervous")
FAM = {f"M{i}": "Some background" for i in range(1, 5)}


def fake_llm(schema, system, user, agent, tracer, *a, **k):
    SEEN.append(schema)
    SYSTEMS.append(system)
    tracer.log(agent, "fake", 0.01, 1, 10, "ok")
    if schema is SyllabusAnalysis:
        return SyllabusAnalysis(course_title="Fake", modules=[am(1), am(2), am(3), am(4)],
                                candidate_dependencies=[dc("M1", "M2", True), dc("M2", "M3", True),
                                                        dc("M3", "M4", False), dc("M1", "M3", True),
                                                        dc("M4", "M1", True)])   # last one is invalid (backwards)
    if schema is Question:
        return Question(question_text="Why?", hint="h", expected_key_points=["p1", "p2"])
    if schema is SimAnswer:
        return SimAnswer(answer="weak vague answer" if "half understands" in system else "strong precise answer")
    if schema is Grade:
        if "weak" in user or "dont know" in user:
            return Grade(verdicts=[PointVerdict(key_point="p1", verdict="missed", evidence="absent"),
                                   PointVerdict(key_point="p2", verdict="partial", evidence="vague")],
                         misconception="wrong claim", feedback="Review.")
        return Grade(verdicts=[PointVerdict(key_point="p1", verdict="covered", evidence="e"),
                               PointVerdict(key_point="p2", verdict="covered", evidence="e")],
                     misconception="none", feedback="Good.")
    if schema is Remediation:
        return Remediation(title="Drill", key_concepts=["a"], micro_exercise="do x", estimated_hours=0.75)
    if schema is PlacementNote:
        return PlacementNote(summary="You know some of this already.")
    raise AssertionError(schema)


def ready_orch(monkeypatch, edges=("Yes",) * 4, fam=None, emph=()):
    monkeypatch.setattr(engine, "call_llm", fake_llm)
    o = Orchestrator()
    o.analyze("syllabus", 5, 2.5)
    o.set_profile(list(edges), fam or FAM, list(emph), "", PROFILE)
    return o


def test_cycle_and_budget():
    p = build_plan(PlanDraft(course_title="x", modules=[mk(1, ["M2"]), mk(2, ["M1"]), mk(3, ["M9"])]), 10, Tracer())
    assert not p.order()[1] and p.allocated() <= 10


def test_remediation_keeps_budget():
    p = build_plan(PlanDraft(course_title="x", modules=[mk(1, []), mk(2, ["M1"]), mk(3, ["M2"])]), 10, Tracer())
    insert_remediation(p, "M2", Remediation(title="r", key_concepts=["a"], micro_exercise="e", estimated_hours=1.0))
    assert p.allocated() <= 10 + 1e-6 and "M2-R1" in p.get("M2").prerequisites
    assert not p.order()[1]


def test_invalid_candidates_are_dropped(monkeypatch):
    monkeypatch.setattr(engine, "call_llm", fake_llm)
    o = Orchestrator()
    o.analyze("syllabus", 5, 2.5)
    assert [(c["pre"], c["dep"]) for c in o.candidates] == [("M1", "M2"), ("M2", "M3"), ("M3", "M4"), ("M1", "M3")]
    assert o.phase == "profile"


def test_student_answers_drive_prerequisites_and_profile(monkeypatch):
    # M1->M2 No (AI said yes), M2->M3 Yes, M3->M4 Not sure (AI said no), M1->M3 Yes
    o = ready_orch(monkeypatch, edges=["No", "Yes", "Not sure", "Yes"], emph=["M4"])
    assert o.prereq["M2"] == [] and set(o.prereq["M3"]) == {"M1", "M2"} and o.prereq["M4"] == []
    assert o.pass_mark == 70 and o.profile["nickname"] == "Mia"
    assert o.phase == "warmup" and len(o.warm_ids) == 3          # warm-up begins, spread across the course
    assert o.transcript[0]["tag"] == "intro" and o.transcript[1]["role"] == "coach"


def test_goal_changes_pass_mark(monkeypatch):
    monkeypatch.setattr(engine, "call_llm", fake_llm)
    o = Orchestrator()
    o.analyze("s", 5, 2.5)
    o.set_profile(["Yes"] * 4, FAM, [], "", dict(PROFILE, goal="Top marks"))
    assert o.pass_mark == 80


def test_warmup_places_student_and_skips_known_topics(monkeypatch):
    o = ready_orch(monkeypatch)
    assert o.warm_ids == ["M1", "M3", "M4"]
    o.submit_warmup("a clear correct answer")                    # M1 -> Advanced, skipped
    o.submit_warmup("i dont know")                               # M3 -> Beginner
    o.submit_warmup("another clear correct answer")              # M4 -> Advanced, skipped
    assert o.phase == "summary" and o.plan is not None
    lv = o.placement["levels"]
    assert lv["M1"] == dict(level="Advanced", basis="tested") and lv["M3"]["level"] == "Beginner"
    assert lv["M2"]["basis"] == "estimated" and lv["M2"]["level"] != "Advanced"   # untested never Advanced
    assert o.plan.get("M1").skipped and o.plan.get("M1").status == "completed"
    assert o.plan.get("M1").estimated_hours == 0 and o.placement["start_with"] == "M2"
    assert o.plan.allocated() <= o.plan.total_hours + 1e-6
    roles = [t["role"] for t in o.transcript]
    assert roles.count("student") == 3 and o.transcript[-1]["tag"] == "summary"
    o.start_sprint()
    assert o.phase == "study" and o.active_id == "M2"


def test_manual_flow_never_uses_simulated_student(monkeypatch):
    SEEN.clear()
    o = ready_orch(monkeypatch)
    for _ in range(3):
        o.submit_warmup("my own typed answer")
    o.start_sprint()
    o.submit("another answer typed by the student")
    assert SimAnswer not in SEEN


def test_questions_and_grading_prompts_are_simple_and_lenient(monkeypatch):
    SYSTEMS.clear()
    o = ready_orch(monkeypatch)
    o.submit_warmup("short answer")
    q_prompt = next(s for s in SYSTEMS if "Agent 2" in s and "short question" in s)
    g_prompt = next(s for s in SYSTEMS if "kind, fair teacher" in s)
    assert "12-year-old" in q_prompt and "25 words" in q_prompt and "everyday example" in q_prompt
    assert "not whether they used technical words" in g_prompt and "nervous" in g_prompt


def test_autopilot_full_sprint(monkeypatch):
    monkeypatch.setattr(engine, "call_llm", fake_llm)
    o = Orchestrator()
    o.analyze("syllabus", 5, 2.5)
    o.set_profile(*o.auto_answers())
    events = [e for e, _, _ in o.autopilot()]
    assert events[0] == "warm_answer" and "summary" in events and "plan" in events
    assert o.phase == "done" and o.active_id is None             # sprint completed
    assert any(m.is_remediation for m in o.plan.modules)         # weak answer triggered a replan
    assert o.plan.allocated() <= o.plan.total_hours + 1e-6       # budget never exceeded
    assert not o.plan.order()[1]                                 # graph still acyclic
    assert all(m.status in ("completed", "flagged") for m in o.plan.modules)
    assert o.plan.readiness() > 0
