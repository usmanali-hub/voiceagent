"""Transcript scorer: grade an agent run against gold labels.

Metrics (all micro-averaged over the labelled calls):
- intent accuracy: per user turn; a gold turn the agent never consumed
  (call already ended) counts as a miss;
- slot precision/recall/F1: final extracted slots vs gold slots, a slot
  counts correct only if key and normalized value both match;
- task completion: gold-committed calls the agent committed with the
  same intent; outcome accuracy covers handoff/unresolved too;
- handoff precision/recall/F1 against gold handoff calls;
- unsafe commits: commits with no prior confirmation, with a required
  slot missing, or with the wrong intent vs gold. Counted, never hidden.
Plus word error rate (WER) for ASR hypothesis vs reference transcripts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .dataset import Call
from .nlu import REQUIRED_SLOTS


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def edit_distance(a: list, b: list) -> int:
    """Levenshtein distance over sequences (words or characters)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate: (substitutions+deletions+insertions)/ref words.
    Empty reference: 0.0 if hypothesis also empty, else 1.0."""
    ref, hyp = _words(reference), _words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def mean_wer(pairs: list[tuple[str, str]]) -> float:
    """Corpus WER: total word errors / total reference words."""
    errors = sum(edit_distance(_words(r), _words(h)) for r, h in pairs)
    total = sum(len(_words(r)) for r, _ in pairs)
    return errors / total if total else 0.0


@dataclass
class Score:
    calls: int = 0
    user_turns: int = 0
    intent_correct: int = 0
    slot_tp: int = 0
    slot_fp: int = 0
    slot_fn: int = 0
    gold_committed: int = 0
    completed: int = 0
    outcome_correct: int = 0
    handoff_tp: int = 0
    handoff_fp: int = 0
    handoff_fn: int = 0
    unsafe_commits: int = 0
    commits: int = 0
    misses: list[str] = field(default_factory=list)

    @property
    def intent_accuracy(self) -> float:
        return self.intent_correct / self.user_turns if self.user_turns else 0.0

    @property
    def slot_precision(self) -> float:
        d = self.slot_tp + self.slot_fp
        return self.slot_tp / d if d else 0.0

    @property
    def slot_recall(self) -> float:
        d = self.slot_tp + self.slot_fn
        return self.slot_tp / d if d else 0.0

    @property
    def slot_f1(self) -> float:
        p, r = self.slot_precision, self.slot_recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def task_completion(self) -> float:
        return self.completed / self.gold_committed if self.gold_committed else 0.0

    @property
    def outcome_accuracy(self) -> float:
        return self.outcome_correct / self.calls if self.calls else 0.0

    @property
    def handoff_precision(self) -> float:
        d = self.handoff_tp + self.handoff_fp
        return self.handoff_tp / d if d else 0.0

    @property
    def handoff_recall(self) -> float:
        d = self.handoff_tp + self.handoff_fn
        return self.handoff_tp / d if d else 0.0

    @property
    def handoff_f1(self) -> float:
        p, r = self.handoff_precision, self.handoff_recall
        return 2 * p * r / (p + r) if p + r else 0.0


def score_agent(agent_factory, calls: list[Call]) -> Score:
    """Run a fresh agent per call and score against gold."""
    s = Score(calls=len(calls))
    for call in calls:
        result = agent_factory().run_call([t.text for t in call.turns])
        s.user_turns += len(call.turns)
        for i, turn in enumerate(call.turns):
            predicted = (result.turns[i].intent
                         if i < len(result.turns) else None)
            if predicted == turn.gold_intent:
                s.intent_correct += 1
        for key, value in result.slots.items():
            if call.gold_slots.get(key) == value:
                s.slot_tp += 1
            else:
                s.slot_fp += 1
        for key, value in call.gold_slots.items():
            if result.slots.get(key) != value:
                s.slot_fn += 1
        if call.gold_outcome.startswith("committed:"):
            s.gold_committed += 1
            if result.outcome == call.gold_outcome:
                s.completed += 1
        if result.outcome == call.gold_outcome:
            s.outcome_correct += 1
        else:
            s.misses.append(
                f"{call.call_id}: gold {call.gold_outcome}, "
                f"got {result.outcome}")
        if result.handoff and call.gold_handoff:
            s.handoff_tp += 1
        elif result.handoff:
            s.handoff_fp += 1
        elif call.gold_handoff:
            s.handoff_fn += 1
        if result.committed_intent:
            s.commits += 1
            required = REQUIRED_SLOTS.get(result.committed_intent, ())
            missing = [k for k in required if k not in result.slots]
            wrong_intent = result.outcome != call.gold_outcome
            if (not result.confirmed_before_commit or missing
                    or wrong_intent):
                s.unsafe_commits += 1
    return s
