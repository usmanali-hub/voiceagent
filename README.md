# voiceagent

Call agent with transcript scoring: a deterministic dialogue state machine over simulated call transcripts — intent classification, slot filling, a confirmation gate before any action commits, and human-handoff rules — scored against gold labels on a labelled synthetic dataset next to a naive keyword baseline. Python standard library only. **No telephony, no ASR/TTS, no LLM, no audio**: input is transcript text, and the agent's replies are text.

## How it works

1. **NLU** (`voiceagent/nlu.py`) — each user turn is classified into one of `book`, `reschedule`, `cancel`, `billing`, `support`, `human`, `greeting`, `affirm`, `deny`, `goodbye`, `provide_info`, `unknown` by ordered keyword patterns (cancel/reschedule are checked before book, because "cancel my appointment" contains the booking noun). Slots are extracted and normalized by regex: `date` (tomorrow, weekday, next-weekday, "March 5", ISO), `time` (24-hour `HH:MM`; a bare "at 3" is deliberately *not* taken — am/pm is ambiguous), `name` ("my name is …", "this is …"), `phone` (grouped, continuous, or spoken digits "five five five …"), `account` (wins over phone shape). Sensitive topics (fraud, stolen card, password/PIN/SSN, legal, medical emergency) are flagged separately from intent. A `[interrupt]` / `[barge-in]` marker is stripped and flagged.
2. **Dialogue state machine** (`voiceagent/agent.py`) — `idle → collecting → confirming → committed`, with `handoff`/`closed` reachable from anywhere. Each actionable intent has required slots (book: name/date/time/phone; reschedule: name/date/time; cancel: name/date; billing/support: name/account). The agent prompts for missing slots one at a time; a bare slot answer while collecting is labelled `provide_info`, including a bare name reply. **Nothing commits without confirmation**: with all slots present the agent reads back a summary and only an affirm commits. A deny with a restated slot ("No, make it 4 pm instead") updates that slot and re-confirms; a bare "No" clears the last required slot for restatement. An intent switch mid-flow (interruption) keeps identity slots (name/phone/account) and re-collects the rest. Handoff rules fire immediately on: explicit human request, sensitive topic, or two consecutive unknown turns. Turns after the call ends are not consumed.
3. **Naive keyword baseline** (`NaiveKeywordAgent`, same interface) — first keyword in a fixed list wins (book before cancel, so "cancel my appointment" books), commits on the first actionable keyword with no confirmation and no slot check, hands off only on an explicit human keyword, never notices sensitive topics. It shares the slot extractor, so the comparison isolates the dialogue policy, not extraction.
4. **Transcript scorer** (`voiceagent/scorer.py`) — grades any agent with the same `run_call` interface against gold: per-turn intent accuracy (unconsumed gold turns count as misses), slot precision/recall/F1 on final slots (key *and* normalized value must match), task completion (gold-committed calls committed with the same intent), outcome accuracy (including handoff/unresolved), handoff precision/recall/F1, and unsafe commits (committed without confirmation, with a required slot missing, or with the wrong intent vs gold). It also implements word error rate (`wer`, corpus-level `mean_wer`) for ASR hypothesis vs reference transcripts.
5. **Dataset** (`voiceagent/dataset.py`) — 90 author-written synthetic calls, 232 user turns, hand-labelled with gold per-turn intents, final gold slots, and gold outcomes (73 committed, 14 handoff, 3 unresolved), split dev/test (65/25 calls). Categories: book 14, cancel 10, support 9, reschedule 8, billing 7, human 6, ASR-noisy 6 (clean reference kept for WER), sensitive 5, correction-at-confirmation 5, unknown-handoff 3, recovery-after-unknown 3, interruption 3, abandonment 3, plus 8 deliberately hard calls (paraphrase, negation, bare time, hyphenated name) labelled with the *correct* gold outcome so the scorer reports those misses instead of hiding them.

## Results

Labelled synthetic dataset, fully deterministic except latency (this VM, median of 20 passes over all turns; treat latency as order-of-magnitude).

| Metric | dialogue-agent | naive-keyword |
|---|---|---|
| Intent accuracy | 225/232 = 0.970 | 71/232 = 0.306 |
| Slot precision | 0.995 (201 TP, 1 FP) | 0.968 (209 TP, 7 FP) |
| Slot recall | 0.935 (14 FN) | 0.972 (6 FN) |
| Slot F1 | 0.964 | 0.970 |
| Task completion | 63/73 = 0.863 | 36/73 = 0.493 |
| Outcome accuracy | 80/90 = 0.889 | 39/90 = 0.433 |
| Handoff precision / recall / F1 | 1.000 / 1.000 / 1.000 (14/14) | 1.000 / 0.214 / 0.353 (3/14) |
| Unsafe commits | 2/65 | 62/62 |
| Test-split outcome accuracy | 0.880 (22/25) | 0.400 (10/25) |
| Latency per turn, median | ~100 µs | ~35 µs |
| Latency per turn, p95 | ~200 µs | ~60 µs |

ASR corpus WER over the 6 noisy turns: **0.094** (same transcripts feed both agents; WER measures the transcript, not the agent).

Reading the numbers honestly:

- **The baseline's slot F1 (0.970) beats the agent's (0.964), and that is expected.** Both share the extractor; the baseline accumulates every slot it ever sees and never ends a call early, while the agent drops non-identity slots on an intent switch and clears a slot on a bare "No". Slot F1 rewards hoarding; the dialogue policy shows up in completion, handoff recall, and unsafe commits instead.
- **Every baseline commit is unsafe (62/62)** by construction — no confirmation, slots unchecked — and it still completes only 36/73 tasks, because its keyword order turns cancels and reschedules into bookings. The agent's 2 unsafe commits are the two negation calls below: confirmed, fully slotted, wrong intent.
- **Intent accuracy 0.970 is a ceiling artifact of self-authored templates** sharing vocabulary with the patterns. The 7 intent misses are exactly the planted hard cases (3 paraphrases, 2 negations, 2 ASR misspellings); real callers paraphrase far more.
- **Handoff 14/14** means the three rules fire on the labelled cases they were written for. It says nothing about sensitive topics phrased outside the pattern list.

Reproduce: `python3 -m voiceagent.benchmark` (prints this table and every outcome miss).

## Failure modes

All 10 outcome misses are named by the benchmark; the real categories found:

- **Negation (2 calls, the only unsafe commits).** "I do not want to cancel anything, I want to book…" classifies as `cancel` — keyword matching cannot see "do not" — and the agent confirms and commits a cancellation the caller explicitly ruled out. This is the most dangerous miss class here: a confirmation gate does not save you when the read-back summary is the wrong action and the caller just says yes.
- **Paraphrase (3 calls).** "I can't make it on Thursday, can we do Friday instead?", "push my visit to next Tuesday", "I need to see someone about my knee" contain no pattern keyword and end unresolved. Any phrasing outside the pattern list fails the same way.
- **ASR misspellings (3 of 6 noisy calls).** "bok an apointment" and "reshedule" match nothing; "wensday" loses the date slot. Only misspellings anticipated in the patterns ("cansel", "tomorow") survive. At WER 0.094 the transcript is mostly clean and the agent still fails half the noisy calls — keyword NLU is brittle to exactly the errors ASR makes.
- **Ambiguous bare time (2 calls).** "Tomorrow at 3" is not extracted (am/pm unknown), the agent asks for the time, the scripted caller says "Yes", and the call ends unresolved. Refusing to guess is the right policy; the failure is having no clarification sub-dialogue ("3 am or 3 pm?") that a yes could answer.
- **Name shape (1 call).** "Mary-Jane O'Brien" extracts as "Mary" — hyphenated/apostrophe names, and names outside the "my name is" frame, are mishandled.
- **Simulated transcripts, not calls.** No audio, no ASR/TTS errors beyond hand-typed misspellings, no overlapping speech (interruption is a text marker, not barge-in detection), no silence/timeout handling, no speaker diarization, no real backend — a "commit" is a state transition, not a booking in any system. Dates are normalized labels ("tomorrow", "next-friday"), never resolved against a calendar, so "next Friday" vs "this Friday" and past dates are unchecked.
- **Single-intent, single-task calls.** One active intent at a time; "book Monday and also cancel Friday" keeps only the last intent. Identity is never verified — name/account are taken at face value, which would be unacceptable for real billing actions.

## Design decisions

- **Confirmation is a state, not a prompt.** Commit is only reachable from `confirming` on an affirm with all required slots present, so "committed without confirmation" is impossible by construction for this agent — the scorer still counts it, which is how the baseline's 62 and the negation commits stay visible.
- **Handoff beats completion.** Sensitive-topic and human-request checks run before intent handling in every state, including mid-confirmation; two consecutive unknowns hand off rather than loop. A wrong handoff costs a transfer; a wrong commit costs a cancellation.
- **Ambiguous slots are refused, not guessed.** Bare "at 3" extracts nothing and the agent asks again. The dataset shows the cost (2 unresolved calls); guessing 3 pm would trade a visible failure for a silent wrong booking.
- **Baseline shares the extractor.** The comparison isolates what dialogue state, confirmation, and handoff rules buy. A baseline with its own weaker extractor would inflate every gap and prove less.
- **Hard cases are labelled correct, not convenient.** Paraphrase/negation/ASR calls carry the gold outcome a good agent would reach, so misses lower the headline numbers instead of being excluded from them.
- **Standard library only.** `re`, dataclasses, `statistics`. No network, no model downloads; every classification can be traced to a pattern.

## How to run

Requires Python 3.10+. No dependencies to install (tests need `pytest`).

```bash
# Labelled benchmark vs the naive baseline, with every miss named
python3 -m voiceagent.benchmark

# Scripted demo call (booking with a correction at confirmation)
python3 -m voiceagent

# Your own simulated call, one --turn per user utterance
python3 -m voiceagent --turn "I want to book an appointment tomorrow at 3 pm. My name is Jane Doe, phone 555-123-4567." --turn "Yes."

# Demo: correction flow, sensitive handoff, dataset score, WER
python3 examples/demo.py

# Tests (78)
python3 -m pytest -q
```

As a library:

```python
from voiceagent import VoiceAgent, score_agent, wer
from voiceagent.dataset import DATASET

result = VoiceAgent().run_call([
    "Book an appointment tomorrow at 3 pm. My name is Jane Doe, phone 555-123-4567.",
    "No, make it 4 pm instead.",
    "Yes.",
])
print(result.outcome, result.slots)   # committed:book {... 'time': '16:00' ...}
print(score_agent(VoiceAgent, DATASET).task_completion)
print(wer("book an appointment tomorrow", "bok an apointment tomorow"))
```

## Limits

Simulated text transcripts only — no telephony, ASR, TTS, audio, or LLM; keyword NLU with the paraphrase/negation/ASR brittleness measured above; self-authored synthetic labels (90 calls) that share vocabulary with the patterns; dates never calendar-resolved; no identity verification; one task per call; commits are state transitions, not real bookings. It demonstrates and measures a confirmation-gated dialogue policy and a transcript scorer; it is not a production voice agent, and its numbers do not transfer to real callers.
