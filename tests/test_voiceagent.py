import pytest

from voiceagent import (DATASET, NaiveKeywordAgent, VoiceAgent, asr_pairs,
                        classify, extract_slots, mean_wer, score_agent, wer)
from voiceagent.agent import MAX_CONSECUTIVE_UNKNOWN
from voiceagent.benchmark import run_benchmark
from voiceagent.cli import main as cli_main
from voiceagent.dataset import Call, Turn

BOOK_FULL = ("Book an appointment tomorrow at 3 pm. "
             "My name is Jane Doe, phone 555-123-4567.")


# -- intent classification -------------------------------------------------
@pytest.mark.parametrize("text,intent", [
    ("I want to book an appointment", "book"),
    ("Please schedule a visit", "book"),
    ("I need to reschedule my appointment", "reschedule"),
    ("Can we move it to Friday?", "reschedule"),
    ("Please cancel my appointment", "cancel"),
    ("I have to call off my visit", "cancel"),
    ("Question about my bill", "billing"),
    ("I was overcharged on my invoice", "billing"),
    ("My router is not working", "support"),
    ("The app keeps crashing", "support"),
    ("Let me speak to a human", "human"),
    ("Transfer me to a representative", "human"),
    ("Hello.", "greeting"),
    ("Good morning!", "greeting"),
    ("Yes, that's correct.", "affirm"),
    ("No.", "deny"),
    ("Never mind, goodbye.", "goodbye"),
    ("What is the weather?", "unknown"),
    # cancel/reschedule beat the booking noun they contain
    ("Cancel my appointment please", "cancel"),
    ("Change my appointment to Monday", "reschedule"),
])
def test_intents(text, intent):
    assert classify(text).intent == intent


def test_negation_is_a_known_miss():
    # Documented failure mode: keyword matching cannot see negation.
    assert classify("I do not want to cancel, I want to book").intent == "cancel"


def test_interrupt_marker_flagged_and_stripped():
    r = classify("[interrupt] Cancel my appointment on Monday")
    assert r.interrupted and r.intent == "cancel"
    assert r.slots["date"] == "monday"


@pytest.mark.parametrize("text", [
    "This is fraud, my card was stolen",
    "I forgot my password",
    "Do you need my social security number?",
    "I will call my lawyer",
    "This is an emergency",
])
def test_sensitive_flag(text):
    assert classify(text).sensitive


def test_ordinary_billing_not_sensitive():
    assert not classify("Question about my bill").sensitive


# -- slot extraction --------------------------------------------------------
@pytest.mark.parametrize("text,key,value", [
    ("tomorrow", "date", "tomorrow"),
    ("day after tomorrow", "date", "day-after-tomorrow"),
    ("next Friday", "date", "next-friday"),
    ("on Monday", "date", "monday"),
    ("March 5", "date", "month-03-05"),
    ("5 March", "date", "month-03-05"),
    ("2026-03-05", "date", "2026-03-05"),
    ("at 3 pm", "time", "15:00"),
    ("at 10:30 am", "time", "10:30"),
    ("at 12 pm", "time", "12:00"),
    ("at 12 am", "time", "00:00"),
    ("at noon", "time", "12:00"),
    ("half past 2 pm", "time", "14:30"),
    ("My name is Jane Doe", "name", "Jane Doe"),
    ("This is Ahmed Khan calling", "name", "Ahmed Khan"),
    ("phone 555-123-4567", "phone", "5551234567"),
    ("phone (555) 123-4567", "phone", "5551234567"),
    ("5551234567", "phone", "5551234567"),
    ("account 482910", "account", "482910"),
    ("account number AB-7310", "account", "AB7310"),
])
def test_slots(text, key, value):
    assert extract_slots(text)[key] == value


def test_bare_time_not_extracted():
    # "at 3" is am/pm-ambiguous; the agent must ask, not guess.
    assert "time" not in extract_slots("tomorrow at 3")


def test_spoken_digit_phone():
    text = "five five five one two three four five six seven"
    assert extract_slots(text)["phone"] == "5551234567"


def test_account_wins_over_phone_shape():
    slots = extract_slots("account 5551234567")
    assert slots == {"account": "5551234567"}


def test_i_am_calling_is_not_a_name():
    assert "name" not in extract_slots("I am calling my lawyer")


def test_hyphenated_name_is_a_known_miss():
    # Documented failure mode: only the first name part is captured.
    assert extract_slots("My name is Mary-Jane O'Brien")["name"] == "Mary"


# -- dialogue state machine -------------------------------------------------
def test_book_happy_path_commits_after_confirmation():
    r = VoiceAgent().run_call([BOOK_FULL, "Yes."])
    assert r.outcome == "committed:book"
    assert r.confirmed_before_commit
    assert r.slots["time"] == "15:00"


def test_no_commit_without_confirmation():
    r = VoiceAgent().run_call([BOOK_FULL])
    assert r.outcome == "unresolved"
    assert r.turns[-1].state_after == "confirming"


def test_no_commit_with_missing_slot_even_if_user_says_yes():
    r = VoiceAgent().run_call(["Book an appointment tomorrow.", "Yes."])
    assert r.outcome == "unresolved"


def test_multi_turn_slot_filling_and_provide_info_labels():
    r = VoiceAgent().run_call([
        "I need to book an appointment please.",
        "Jane Doe",
        "Tomorrow at 3 pm.",
        "My phone number is 555-123-4567.",
        "Yes."])
    assert [t.intent for t in r.turns] == [
        "book", "provide_info", "provide_info", "provide_info", "affirm"]
    assert r.outcome == "committed:book"


def test_deny_with_correction_reconfirms_new_value():
    r = VoiceAgent().run_call([BOOK_FULL, "No, make it 4 pm instead.", "Yes."])
    assert r.outcome == "committed:book"
    assert r.slots["time"] == "16:00"


def test_bare_deny_clears_last_slot_for_restatement():
    r = VoiceAgent().run_call([BOOK_FULL, "No.", "555-999-8888", "Yes."])
    assert r.outcome == "committed:book"
    assert r.slots["phone"] == "5559998888"


def test_intent_switch_keeps_identity_slots():
    r = VoiceAgent().run_call([
        "I want to book an appointment. My name is Jane Doe.",
        "[interrupt] Actually, cancel my appointment on Monday instead.",
        "Yes."])
    assert r.outcome == "committed:cancel"
    assert r.slots == {"name": "Jane Doe", "date": "monday"}
    assert r.intent_switches == 1 and r.interruptions == 1


def test_human_request_hands_off_mid_flow():
    r = VoiceAgent().run_call([
        "I want to book an appointment. My name is Jane Doe.",
        "Connect me to a human."])
    assert r.outcome == "handoff"
    assert "human" in (r.handoff_reason or "")


def test_sensitive_topic_hands_off_immediately():
    r = VoiceAgent().run_call(["I forgot my password."])
    assert r.outcome == "handoff"
    assert r.handoff_reason == "sensitive topic"


def test_repeated_unknown_hands_off():
    r = VoiceAgent().run_call(["What is the weather?", "Tell me a joke."])
    assert r.outcome == "handoff"
    assert len(r.turns) == MAX_CONSECUTIVE_UNKNOWN


def test_single_unknown_then_recovery():
    r = VoiceAgent().run_call([
        "What are your opening hours?", BOOK_FULL, "Yes."])
    assert r.outcome == "committed:book"


def test_goodbye_abandons_without_commit():
    r = VoiceAgent().run_call([
        "I want to book an appointment. My name is Jane Doe.",
        "Never mind, goodbye."])
    assert r.outcome == "unresolved"


def test_turns_after_call_end_are_not_consumed():
    r = VoiceAgent().run_call([BOOK_FULL, "Yes.", "Book another one."])
    assert len(r.turns) == 2


def test_billing_and_support_commit():
    b = VoiceAgent().run_call([
        "Question about my bill. My name is Jane Doe, account 482910.",
        "Yes."])
    s = VoiceAgent().run_call([
        "My router is not working. My name is Jane Doe, account AB7310.",
        "Yes."])
    assert b.outcome == "committed:billing"
    assert s.outcome == "committed:support"


# -- baseline ----------------------------------------------------------------
def test_baseline_commits_without_confirmation_or_slots():
    r = NaiveKeywordAgent().run_call(["Book an appointment."])
    assert r.outcome == "committed:book"
    assert not r.confirmed_before_commit


def test_baseline_misreads_cancel_as_book():
    # "appointment" is checked before "cancel" in the naive keyword order.
    r = NaiveKeywordAgent().run_call(["Cancel my appointment on Monday."])
    assert r.committed_intent == "book"


def test_baseline_never_hands_off_for_sensitive():
    r = NaiveKeywordAgent().run_call(["This is fraud, my card was stolen."])
    assert r.outcome == "unresolved"


# -- scorer + WER --------------------------------------------------------------
def test_wer_exact_and_errors():
    assert wer("book an appointment", "book an appointment") == 0.0
    assert wer("book an appointment tomorrow",
               "bok an appointment tomorow") == pytest.approx(0.5)
    assert wer("cancel my appointment", "cancel appointment") == \
        pytest.approx(1 / 3)
    assert wer("", "") == 0.0
    assert wer("", "hello") == 1.0
    assert wer("hello", "") == 1.0


def test_mean_wer_is_corpus_level():
    pairs = [("a b c d", "a b c x"), ("a b", "a x")]
    assert mean_wer(pairs) == pytest.approx(2 / 6)


def test_scorer_counts_unsafe_and_misses():
    calls = [Call("c1", "book", [Turn(BOOK_FULL, "book"),
                                 Turn("Yes.", "affirm")],
                  {"name": "Jane Doe", "date": "tomorrow", "time": "15:00",
                   "phone": "5551234567"}, "committed:book"),
             Call("c2", "human", [Turn("Speak to a human.", "human")],
                  {}, "handoff")]
    good = score_agent(VoiceAgent, calls)
    assert good.intent_accuracy == 1.0
    assert good.slot_f1 == 1.0
    assert good.task_completion == 1.0
    assert good.handoff_f1 == 1.0
    assert good.unsafe_commits == 0
    naive = score_agent(NaiveKeywordAgent, calls)
    assert naive.unsafe_commits == 1  # committed with no confirmation
    assert naive.task_completion == 1.0  # right intent, unsafe path


def test_scorer_unconsumed_turn_is_intent_miss():
    calls = [Call("c1", "x", [Turn("Speak to a human.", "human"),
                              Turn("Book an appointment.", "book")],
                  {}, "handoff")]
    s = score_agent(VoiceAgent, calls)
    assert s.intent_correct == 1 and s.user_turns == 2


# -- dataset + benchmark -------------------------------------------------------
def test_dataset_size_and_labels():
    assert len(DATASET) >= 60
    assert sum(len(c.turns) for c in DATASET) >= 200
    assert {c.split for c in DATASET} == {"dev", "test"}
    assert len({c.call_id for c in DATASET}) == len(DATASET)
    for call in DATASET:
        assert call.gold_outcome == "handoff" or \
            call.gold_outcome == "unresolved" or \
            call.gold_outcome.startswith("committed:")


def test_asr_pairs_present():
    pairs = asr_pairs()
    assert len(pairs) >= 5
    assert 0.0 < mean_wer(pairs) < 0.5


def test_benchmark_agent_beats_baseline_where_it_should():
    r = run_benchmark()
    a, b = r["agent"], r["baseline"]
    assert a.task_completion > b.task_completion
    assert a.outcome_accuracy > b.outcome_accuracy
    assert a.handoff_recall > b.handoff_recall
    assert a.unsafe_commits < b.unsafe_commits
    assert a.intent_accuracy > b.intent_accuracy
    assert r["agent_latency"]["median_us"] > 0
    assert r["agent_latency"]["p95_us"] >= r["agent_latency"]["median_us"]


def test_cli_demo_and_benchmark(capsys):
    assert cli_main([]) == 0
    assert "committed:book" in capsys.readouterr().out
    assert cli_main(["--benchmark"]) == 0
    assert "naive-keyword" in capsys.readouterr().out
