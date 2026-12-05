"""Tests run with a fake LLM, so they need no API key and no network."""
import pytest
import engine
from engine import *


def mk(i, prereq):
    return ModuleDraft(module_id=f"M{i}", title=f"T{i}", difficulty="Beginner", estimated_hours=2,
                       prerequisites=prereq, key_concepts=["a"], exam_weight=3)


def am(i, title=None):
    return AnalysisModule(module_id=f"M{i}", title=title or f"Topic {i}", difficulty="Beginner",
                          estimated_hours=2, key_concepts=["a"], exam_weight=3)


SEEN, SYSTEMS = [], []


def fake_llm(schema, system, user, agent, tracer, *a, **k):
    SEEN.append(schema)
    SYSTEMS.append(system)
    tracer.log(agent, "fake", 0.01, 1, 10, "ok")
    low = user.lower()
    if schema is Intake:
        msg = user.split("New message:\n")[-1].lower()
        return Intake(topics=["Fractions", "Photosynthesis", "Essay writing"] if "study" in msg else [],
                      days=5 if "5 days" in msg else 0, hours_per_day=2.0 if "2 hours" in msg else 0.0,
                      name="Mia" if "mia" in msg else "", hard_topics=[t for t in ("Fractions", "Photosynthesis") if t.lower() in msg])
    if schema is TopicAnalysis:
        return TopicAnalysis(course_title="Exam prep", modules=[am(1, "Fractions"), am(2, "Photosynthesis"),
                                                                am(3, "Essay writing"), am(4, "Decimals")])
    if schema is PrereqParse:
        return PrereqParse(pairs=[PrereqPair(before_id="M1", after_id="M4"),
                                  PrereqPair(before_id="M9", after_id="M1")])       # second one is invalid
    if schema is Question:
        return Question(question_text="Why?", hint="Think small.", expected_key_points=["p1", "p2"])
    if schema is SimAnswer:
        return SimAnswer(answer="weak vague answer" if "half understands" in system else "strong precise answer")
    if schema is Grade:
        if "weak" in low or "dont know" in low or "skipped" in low:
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
    if schema is Explain:
        return Explain(answer="Here is a simple explanation.")
    if schema is QuizPaper:
        ids = [l.split(":")[0] for l in user.split("Topics:\n")[1].split("\n") if l[:1] == "M" and ":" in l]
        return QuizPaper(questions=[QuizQ(module_id=i, question_text=f"Explain {i}", expected_key_points=["p1", "p2"])
                                    for i in ids] + [QuizQ(module_id="M99", question_text="bad", expected_key_points=["x"])])
    raise AssertionError(schema)


def chat_to_plan(monkeypatch, answers=("strong a", "strong b", "strong c")):
    monkeypatch.setattr(engine, "call_llm", fake_llm)
    o = Orchestrator()
    o.begin()
    o.handle("I study maths, science and English. 5 days, 2 hours a day. Fractions are hard. I'm Mia")
    o.handle("No, any order is fine.")
    for a in answers:
        o.handle(a)
    return o


# ---------------------------------------------------------------- guardrails
def test_cycle_and_budget():
    p = build_plan(PlanDraft(course_title="x", modules=[mk(1, ["M2"]), mk(2, ["M1"]), mk(3, ["M9"])]), 10, Tracer())
    assert not p.order()[1] and p.allocated() <= 10


def test_remediation_keeps_budget_and_sets_reason():
    p = build_plan(PlanDraft(course_title="x", modules=[mk(1, []), mk(2, ["M1"]), mk(3, ["M2"])]), 10, Tracer())
    insert_remediation(p, "M2", Remediation(title="r", key_concepts=["a"], micro_exercise="e", estimated_hours=1.0),
                       reason="because")
    assert p.allocated() <= 10 + 1e-6 and "M2-R1" in p.get("M2").prerequisites
    assert p.get("M2-R1").reason == "because" and not p.order()[1]


def test_material_excerpt_and_extraction(tmp_path):
    text = "Chapter 1 photosynthesis uses sunlight to make food in the leaf.\n\nChapter 2 fractions are parts of a whole number."
    assert "photosynthesis" in relevant_excerpt(text, "explain photosynthesis please")
    f = tmp_path / "notes.txt"
    f.write_text(text)
    assert "fractions" in extract_text(str(f))
    with pytest.raises(ValueError):
        extract_text(str(tmp_path / "x.exe"))


# ---------------------------------------------------------------- conversation
def test_intake_asks_only_for_what_is_missing(monkeypatch):
    monkeypatch.setattr(engine, "call_llm", fake_llm)
    o = Orchestrator()
    o.begin()
    o.handle("I study maths and science")
    last = o.transcript[-1]["text"]
    assert "days" in last and "hours" in last and "subjects" not in last and o.phase == "intake"
    o.handle("5 days")
    last = o.transcript[-1]["text"]
    assert "hours" in last and "days" not in last
    o.handle("2 hours")
    assert o.phase == "prereq" and o.days == 5 and o.hpd == 2.0


def test_intake_uses_defaults_instead_of_nagging(monkeypatch):
    monkeypatch.setattr(engine, "call_llm", fake_llm)
    o = Orchestrator()
    o.begin()
    for _ in range(3):
        o.handle("I study maths")
    assert o.phase == "prereq" and (o.days, o.hpd) == (5, 2.0)
    assert any("didn't say" in t["text"] for t in o.transcript)


def test_upload_replaces_the_topics_question(monkeypatch):
    monkeypatch.setattr(engine, "call_llm", fake_llm)
    o = Orchestrator()
    o.begin()
    o.add_material("syllabus.txt", "Unit 1 fractions and decimals. Unit 2 photosynthesis in plants.")
    o.handle("5 days and 2 hours")                      # no topics typed, material supplies them
    assert o.phase == "prereq" and o.material_files[0]["name"] == "syllabus.txt"


def test_prerequisites_come_from_the_student(monkeypatch):
    SEEN.clear()
    monkeypatch.setattr(engine, "call_llm", fake_llm)
    o = Orchestrator()
    o.begin()
    o.handle("I study maths. 5 days, 2 hours a day")
    o.handle("No, any order works")
    assert PrereqParse not in SEEN and all(v == [] for v in o.prereq.values())
    o2 = Orchestrator()
    o2.begin()
    o2.handle("I study maths. 5 days, 2 hours a day")
    o2.handle("learn Fractions before Decimals")
    assert o2.prereq["M4"] == ["M1"]                    # invalid pair M9->M1 was ignored


def test_check_places_student_and_builds_personal_plan(monkeypatch):
    o = chat_to_plan(monkeypatch, answers=("strong a", "i dont know", "strong c"))
    assert o.phase == "plan" and o.plan is not None and o.warm_ids == ["M1", "M3", "M4"]
    assert {m.module_id for m in o.plan.modules if m.skipped} == {"M1", "M4"}      # answered well -> skipped
    assert all(m.status == "completed" and m.estimated_hours == 0 for m in o.plan.modules if m.skipped)
    assert o.plan.get("M3").level == "Beginner" and "new" in o.plan.get("M3").reason
    assert o.plan.get("M2").level == "Intermediate"                                # untested: never Advanced
    assert all(m.reason for m in o.plan.modules)                                   # every row says why
    assert o.plan.allocated() <= o.plan.total_hours + 1e-6
    assert o.transcript[-1]["text"].startswith("Your plan is on the right")


def test_untested_hard_topic_gets_beginner_and_a_reason(monkeypatch):
    monkeypatch.setattr(engine, "call_llm", fake_llm)
    o = Orchestrator()
    o.begin()
    o.handle("I study maths. 5 days, 2 hours a day. Photosynthesis is hard")
    o.handle("no")
    for a in ("strong a", "strong b", "strong c"):
        o.handle(a)
    m2 = o.plan.get("M2")                                                           # not asked in the check
    assert m2.level == "Beginner" and m2.reason.startswith("You said this is hard")


def test_hint_does_not_grade(monkeypatch):
    monkeypatch.setattr(engine, "call_llm", fake_llm)
    o = Orchestrator()
    o.begin()
    o.handle("I study maths. 5 days, 2 hours a day")
    o.handle("no")
    SEEN.clear()
    o.handle("hint please")
    assert Grade not in SEEN and "hint" in o.transcript[-1]["text"].lower()


# ---------------------------------------------------------------- ticks
def test_ticking_updates_plan(monkeypatch):
    o = chat_to_plan(monkeypatch, answers=("weak a", "weak b", "weak c"))
    nxt = o.plan.next_module()
    before = len(build_schedule(o.plan, o.days, o.hpd))
    o.set_done(nxt.module_id, True)
    assert o.plan.get(nxt.module_id).status == "completed" and o.plan.get(nxt.module_id).self_marked
    assert all(mid != nxt.module_id for _, mid, _ in build_schedule(o.plan, o.days, o.hpd))
    assert len(build_schedule(o.plan, o.days, o.hpd)) <= before
    o.set_done(nxt.module_id, False)
    assert o.plan.get(nxt.module_id).status == "pending"


def test_skipped_topics_cannot_be_unticked(monkeypatch):
    o = chat_to_plan(monkeypatch)
    sk = next(m for m in o.plan.modules if m.skipped)
    o.set_done(sk.module_id, False)
    assert sk.status == "completed"


# ---------------------------------------------------------------- test + revision
def test_test_flags_wrong_topics_and_inserts_revision(monkeypatch):
    o = chat_to_plan(monkeypatch, answers=("weak a", "weak b", "weak c"))
    for m in [x for x in o.core() if x.status == "pending"]:
        o.set_done(m.module_id, True)
    test = o.build_test("done")
    assert test and all(t["module_id"] != "M99" for t in test)       # invalid question dropped
    answers = ["weak answer"] + ["strong answer"] * (len(test) - 1)
    res = o.submit_test(answers)
    assert res["passed"] == len(test) - 1 and len(res["revise"]) == 1
    wrong = test[0]["module_id"]
    m = o.plan.get(wrong)
    assert m.status == "pending" and m.needs_revision and m.reason.startswith("You missed")
    assert any(x.is_remediation and x.module_id.startswith(wrong + "-R") for x in o.plan.modules)
    assert any(mid.startswith(wrong) for _, mid, _ in build_schedule(o.plan, o.days, o.hpd))   # back in the schedule
    assert o.plan.allocated() <= o.plan.total_hours + 1e-6 and not o.plan.order()[1]
    assert "revise" in o.transcript[-1]["text"].lower() and o.readiness() is not None


def test_unanswered_test_question_counts_as_wrong(monkeypatch):
    o = chat_to_plan(monkeypatch, answers=("weak a", "weak b", "weak c"))
    o.build_test("all")
    res = o.submit_test(["strong answer"] + [""] * (len(o.test) - 1))
    assert res["passed"] == 1 and len(res["revise"]) == len(o.test) - 1


def test_test_needs_ticked_topics(monkeypatch):
    o = chat_to_plan(monkeypatch, answers=("weak a", "weak b", "weak c"))
    for m in o.core():
        o.set_done(m.module_id, False)
    with pytest.raises(ValueError):
        o.build_test("done")


def test_ask_sage_uses_tutor_and_knows_next_topic(monkeypatch):
    o = chat_to_plan(monkeypatch)
    SYSTEMS.clear()
    o.handle("explain my next topic")
    assert "Sage" in SYSTEMS[-1] and o.transcript[-1]["role"] == "coach"
    o.handle("test me please")
    assert "Test tab" in o.transcript[-1]["text"]


def test_prompts_are_simple_and_lenient(monkeypatch):
    SYSTEMS.clear()
    chat_to_plan(monkeypatch)
    q = next(s for s in SYSTEMS if "Agent 2, a friendly tutor" in s)
    g = next(s for s in SYSTEMS if "kind, fair teacher" in s)
    assert "12-year-old" in q and "25 words" in q
    assert "not whether they used technical words" in g


def test_never_uses_simulated_student_in_real_flow(monkeypatch):
    SEEN.clear()
    o = chat_to_plan(monkeypatch)
    o.build_test("all")
    o.submit_test(["my own words"] * len(o.test))
    assert SimAnswer not in SEEN


def test_failed_llm_call_leaves_chat_clean(monkeypatch):
    o = chat_to_plan(monkeypatch)
    n = len(o.transcript)

    def boom(*a, **k):
        raise RuntimeError("network down")
    monkeypatch.setattr(engine, "call_llm", boom)
    with pytest.raises(RuntimeError):
        o.handle("what is a fraction?")
    assert len(o.transcript) == n


def test_demo_autopilot_runs_everything(monkeypatch):
    monkeypatch.setattr(engine, "call_llm", fake_llm)
    o = Orchestrator()
    o.begin()
    events = list(o.autopilot())
    assert o.phase == "plan" and o.plan is not None
    assert "test_built" in events and "test_graded" in events
    assert o.last_test and o.last_test["revise"]                         # the demo shows a revision
    assert any(m.is_remediation for m in o.plan.modules)
    assert o.plan.allocated() <= o.plan.total_hours + 1e-6
