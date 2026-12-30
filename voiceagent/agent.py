"""Dialogue state machine for the simulated call agent, plus a naive
keyword baseline with the same interface for scoring.

States: idle -> collecting -> confirming -> committed
                         \\-> handoff / closed (from anywhere)

Safety rules, enforced by construction:
- an action is committed only from the confirming state, after the user
  affirms a read-back summary, and only with every required slot present;
- human request, sensitive topic, or two consecutive unknown turns hand
  off to a human immediately;
- an intent switch mid-flow (interruption) keeps identity slots
  (name/phone/account) and re-collects the rest for the new intent.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .nlu import ACTIONABLE, REQUIRED_SLOTS, classify, extract_slots

MAX_CONSECUTIVE_UNKNOWN = 2
_IDENTITY_SLOTS = ("name", "phone", "account")


@dataclass
class TurnRecord:
    user_text: str
    intent: str                 # contextual intent the agent acted on
    slots_seen: dict[str, str]  # slots extracted from this turn
    agent_reply: str
    state_after: str
    interrupted: bool = False


@dataclass
class CallResult:
    outcome: str                # "committed:book" | "handoff" | "unresolved"
    committed_intent: str | None = None
    slots: dict[str, str] = field(default_factory=dict)
    handoff_reason: str | None = None
    confirmed_before_commit: bool = False
    turns: list[TurnRecord] = field(default_factory=list)
    interruptions: int = 0
    intent_switches: int = 0

    @property
    def handoff(self) -> bool:
        return self.outcome == "handoff"


class VoiceAgent:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.state = "idle"
        self.intent: str | None = None
        self.slots: dict[str, str] = {}
        self.unknown_streak = 0
        self.result = CallResult(outcome="unresolved")

    # -- helpers ---------------------------------------------------------
    def _missing(self) -> list[str]:
        if not self.intent:
            return []
        return [s for s in REQUIRED_SLOTS[self.intent] if s not in self.slots]

    def _summary(self) -> str:
        parts = [f"{k}={self.slots[k]}" for k in
                 REQUIRED_SLOTS.get(self.intent or "", ()) if k in self.slots]
        return f"{self.intent} ({', '.join(parts)})"

    def _handoff(self, reason: str) -> str:
        self.state = "handoff"
        self.result.outcome = "handoff"
        self.result.handoff_reason = reason
        return f"Transferring you to a human agent ({reason})."

    def _next_prompt(self) -> str:
        missing = self._missing()
        if missing:
            self.state = "collecting"
            return f"To {self.intent}, I still need your {missing[0]}."
        self.state = "confirming"
        return (f"Please confirm: {self._summary()}. "
                "Say yes to proceed or no to change something.")

    # -- main entry ------------------------------------------------------
    def handle_turn(self, text: str) -> str:
        if self.state in ("committed", "handoff", "closed"):
            reply = "This call is already finished."
            self.result.turns.append(TurnRecord(
                text, "unknown", {}, reply, self.state))
            return reply

        nlu = classify(text)
        intent = nlu.intent
        if nlu.interrupted:
            self.result.interruptions += 1

        # Contextual relabel: a bare slot answer while collecting is
        # provide_info, not unknown.
        if intent == "unknown" and nlu.slots and self.state in (
                "collecting", "confirming"):
            intent = "provide_info"
        # A bare name answer to "your name?" has no "my name is" marker.
        if (intent == "unknown" and self.state == "collecting"
                and self._missing()[:1] == ["name"]
                and re.fullmatch(r"[A-Za-z][a-z]+(?: [A-Za-z][a-z]+){1,2}",
                                 text.strip())):
            nlu.slots["name"] = text.strip().title()
            intent = "provide_info"

        reply: str
        if nlu.sensitive:
            reply = self._handoff("sensitive topic")
        elif intent == "human":
            reply = self._handoff("caller requested a human")
        elif intent == "goodbye" and self.state != "confirming":
            self.state = "closed"
            self.result.outcome = "unresolved"
            reply = "Goodbye."
        elif self.state == "confirming":
            reply = self._handle_confirming(text, intent, nlu)
        elif intent in ACTIONABLE:
            reply = self._start_intent(intent, nlu)
        elif intent == "provide_info" and self.intent:
            self.slots.update(nlu.slots)
            self.unknown_streak = 0
            reply = self._next_prompt()
        elif intent in ("greeting", "affirm", "deny"):
            self.unknown_streak = 0
            reply = ("Hello, how can I help?" if intent == "greeting"
                     else "What would you like to do?")
            if self.intent:
                reply = self._next_prompt()
        else:  # unknown
            self.unknown_streak += 1
            if self.unknown_streak >= MAX_CONSECUTIVE_UNKNOWN:
                reply = self._handoff("repeated unknown turns")
            else:
                reply = ("Sorry, I did not understand. I can book, "
                         "reschedule or cancel an appointment, or help "
                         "with billing and support.")

        if intent not in ("unknown",):
            self.unknown_streak = 0 if intent != "provide_info" \
                else self.unknown_streak
        self.result.turns.append(TurnRecord(
            text, intent, dict(nlu.slots), reply, self.state,
            interrupted=nlu.interrupted))
        self.result.slots = dict(self.slots)
        return reply

    def _start_intent(self, intent: str, nlu) -> str:
        if self.intent and self.intent != intent:
            # Interruption / mind-change: keep identity, drop the rest
            # unless the new turn restates it.
            self.result.intent_switches += 1
            self.slots = {k: v for k, v in self.slots.items()
                          if k in _IDENTITY_SLOTS}
        self.intent = intent
        self.slots.update(nlu.slots)
        self.state = "collecting"
        return self._next_prompt()

    def _handle_confirming(self, text: str, intent: str, nlu) -> str:
        if intent in ACTIONABLE and intent != self.intent:
            # Barged in with a different request instead of confirming.
            return self._start_intent(intent, nlu)
        if intent == "affirm" and not nlu.starts_with_deny:
            missing = self._missing()
            if missing:  # cannot happen via _next_prompt; guard anyway
                self.state = "collecting"
                return self._next_prompt()
            self.state = "committed"
            self.result.outcome = f"committed:{self.intent}"
            self.result.committed_intent = self.intent
            self.result.confirmed_before_commit = True
            return f"Done: {self._summary()}."
        if intent == "deny" or nlu.starts_with_deny or nlu.slots:
            # Correction: apply any restated slots, then re-confirm.
            # A bare "no" with nothing restated returns to collecting
            # and clears the most recently required slot so the caller
            # can restate it.
            if nlu.slots:
                self.slots.update(nlu.slots)
                return self._next_prompt()
            required = REQUIRED_SLOTS[self.intent or ""]
            for slot in reversed(required):
                if slot in self.slots:
                    del self.slots[slot]
                    break
            self.state = "collecting"
            return self._next_prompt()
        self.unknown_streak += 1
        if self.unknown_streak >= MAX_CONSECUTIVE_UNKNOWN:
            return self._handoff("repeated unknown turns")
        return ("Please say yes to confirm or no to change something: "
                + self._summary())

    def run_call(self, user_turns: list[str]) -> CallResult:
        self.reset()
        for text in user_turns:
            self.handle_turn(text)
            if self.state in ("committed", "handoff", "closed"):
                # Still record remaining turns? No: a real call ends.
                # Remaining scripted turns are not consumed; the scorer
                # only compares intents for consumed turns and counts
                # unconsumed gold turns as misses.
                break
        self.result.slots = dict(self.slots)
        return self.result


class NaiveKeywordAgent:
    """Baseline: first keyword wins, no dialogue state, no confirmation.

    Commits on the first actionable keyword even with slots missing,
    hands off only on an explicit human keyword, never notices sensitive
    topics or repeated unknowns. Same run_call interface as VoiceAgent.
    """

    _KEYWORDS = (
        ("book", ("book", "appointment", "schedule")),
        ("cancel", ("cancel",)),
        ("reschedule", ("reschedule", "move", "change")),
        ("billing", ("bill", "charge", "invoice", "refund")),
        ("support", ("broken", "error", "problem", "help")),
        ("human", ("human", "representative", "person")),
    )

    def run_call(self, user_turns: list[str]) -> CallResult:
        result = CallResult(outcome="unresolved")
        slots: dict[str, str] = {}
        for text in user_turns:
            t = text.lower()
            intent = "unknown"
            for label, words in self._KEYWORDS:
                if any(w in t for w in words):
                    intent = label
                    break
            seen = extract_slots(text)
            slots.update(seen)
            state = "idle"
            if intent == "human" and result.outcome == "unresolved":
                result.outcome = "handoff"
                result.handoff_reason = "caller requested a human"
                state = "handoff"
            elif intent in ACTIONABLE and result.outcome == "unresolved":
                # Commits immediately, confirmed or not, slots or not.
                result.outcome = f"committed:{intent}"
                result.committed_intent = intent
                result.confirmed_before_commit = False
                state = "committed"
            result.turns.append(TurnRecord(text, intent, seen, "", state))
        result.slots = slots
        return result
