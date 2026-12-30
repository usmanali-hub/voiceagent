"""Rule-based NLU over simulated call transcripts.

No telephony, no ASR/TTS, no LLM: input is plain text (a transcript turn),
output is an intent label plus extracted slots. Everything is deterministic
keyword/regex matching so every decision can be inspected and tested.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

INTENTS = (
    "book", "reschedule", "cancel", "billing", "support", "human",
    "greeting", "affirm", "deny", "goodbye", "provide_info", "unknown",
)

ACTIONABLE = ("book", "reschedule", "cancel", "billing", "support")

# Slots each actionable intent needs before the agent may ask to confirm.
REQUIRED_SLOTS: dict[str, tuple[str, ...]] = {
    "book": ("name", "date", "time", "phone"),
    "reschedule": ("name", "date", "time"),
    "cancel": ("name", "date"),
    "billing": ("name", "account"),
    "support": ("name", "account"),
}

# Topics the agent must never handle itself: straight to a human.
SENSITIVE_PATTERNS = (
    r"\bfraud\b", r"\bstolen\b", r"\bidentity theft\b",
    r"\bpassword\b", r"\bpin\b", r"\bsocial security\b", r"\bssn\b",
    r"\bcredit card number\b", r"\bcard number\b",
    r"\blawyer\b", r"\blegal action\b", r"\bsue\b", r"\bcourt\b",
    r"\bemergency\b", r"\bchest pain\b", r"\bbleeding\b",
    r"\bsuicid", r"\bself[- ]harm\b",
)

_HUMAN = (
    r"\bhuman\b", r"\breal person\b", r"\brepresentative\b",
    r"\boperator\b", r"\bspeak to (?:a |someone|somebody)",
    r"\btalk to (?:a |someone|somebody)", r"\bmanager\b",
    r"\btransfer me\b", r"\bconnect me\b",
)

# Order matters: cancel/reschedule are checked before book because
# "cancel my appointment" and "move my appointment" both contain the
# booking noun. Affirm/deny are checked late so "no, cancel it" is a
# cancellation, not a bare denial; the dialogue manager still sees the
# leading "no" via `starts_with_deny`.
_INTENT_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("human", _HUMAN),
    ("cancel", (
        r"\bcancel\b", r"\bcall off\b", r"\bdrop my\b",
        r"\bremove my appointment\b", r"\bdelete my appointment\b",
        r"\bcancell?ation\b", r"\bcansel\b",  # common ASR misspelling
    )),
    ("reschedule", (
        r"\breschedule\b", r"\bmove my\b", r"\bchange my appointment\b",
        r"\bpush (?:it |my appointment )?back\b", r"\bshift my\b",
        r"\bchange the (?:date|time)\b", r"\brebook\b",
        r"\bmove it to\b", r"\bchange it to\b",
    )),
    ("book", (
        r"\bbook\b", r"\bschedule\b", r"\bmake an appointment\b",
        r"\bset up an appointment\b", r"\breserve\b",
        r"\bneed an appointment\b", r"\bwant an appointment\b",
        r"\bappointment please\b", r"\bsee (?:a|the) doctor\b",
        r"\bbooking\b",
    )),
    ("billing", (
        r"\bbill\b", r"\bbilling\b", r"\bcharged\b", r"\bcharge\b",
        r"\binvoice\b", r"\brefund\b", r"\bbalance\b", r"\bpayment\b",
        r"\bovercharged\b", r"\bstatement\b",
    )),
    ("support", (
        r"\bnot working\b", r"\bbroken\b", r"\berror\b", r"\bissue\b",
        r"\bproblem\b", r"\bhelp with\b", r"\btrouble\b",
        r"\bwon'?t (?:start|turn on|load|connect)\b", r"\bcrash",
        r"\bkeeps (?:freezing|failing|dropping)\b", r"\bfix\b",
    )),
    ("goodbye", (
        r"\bgoodbye\b", r"\bbye\b", r"\bnever ?mind\b",
        r"\bthat'?s all\b", r"\bhang up\b",
    )),
    ("greeting", (
        r"^\s*(?:hi|hello|hey|good (?:morning|afternoon|evening))\b[!. ]*$",
    )),
    ("affirm", (
        r"^\s*(?:yes|yeah|yep|sure|okay|ok|correct|right|confirm|confirmed|"
        r"that'?s (?:right|correct)|sounds good|please do|go ahead)\b",
    )),
    ("deny", (
        r"^\s*(?:no|nope|wrong|not correct|that'?s wrong|incorrect)\b",
    )),
)

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday",
             "saturday", "sunday")
_MONTHS = {m: i + 1 for i, m in enumerate(
    ("january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"))}
_MONTHS.update({m[:3]: n for m, n in list(_MONTHS.items())})

_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3",
                "four": "4", "five": "5", "six": "6", "seven": "7",
                "eight": "8", "nine": "9"}


@dataclass
class NLUResult:
    intent: str
    slots: dict[str, str] = field(default_factory=dict)
    sensitive: bool = False
    starts_with_deny: bool = False
    interrupted: bool = False


def _extract_date(text: str) -> str | None:
    t = text.lower()
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", t)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.search(r"\b(" + "|".join(_MONTHS) + r")\.? (\d{1,2})(?:st|nd|rd|th)?\b", t)
    if m:
        return f"month-{_MONTHS[m.group(1)]:02d}-{int(m.group(2)):02d}"
    m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)? (?:of )?(" + "|".join(_MONTHS) + r")\b", t)
    if m:
        return f"month-{_MONTHS[m.group(2)]:02d}-{int(m.group(1)):02d}"
    if re.search(r"\bday after tomorrow\b", t):
        return "day-after-tomorrow"
    if re.search(r"\btomorrow\b|\btomorow\b", t):
        return "tomorrow"
    if re.search(r"\btoday\b", t):
        return "today"
    m = re.search(r"\b(?:next |this )?(" + "|".join(_WEEKDAYS) + r")\b", t)
    if m:
        prefix = "next-" if "next " + m.group(1) in t else ""
        return prefix + m.group(1)
    return None


def _extract_time(text: str) -> str | None:
    t = text.lower()
    if re.search(r"\bnoon\b", t):
        return "12:00"
    if re.search(r"\bmidnight\b", t):
        return "00:00"
    m = re.search(r"\bhalf past (\d{1,2})(?:\s*(am|pm))?\b", t)
    if m:
        hour = int(m.group(1)) % 12
        if m.group(2) == "pm":
            hour += 12
        return f"{hour:02d}:30"
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)\b", t)
    if m:
        hour = int(m.group(1)) % 12
        if m.group(3).startswith("p"):
            hour += 12
        return f"{hour:02d}:{int(m.group(2) or 0):02d}"
    m = re.search(r"\bat (\d{1,2}):(\d{2})\b", t)
    if m and int(m.group(1)) <= 23:
        return f"{int(m.group(1)):02d}:{m.group(2)}"
    # Bare "at 3" is ambiguous (am/pm unknown) and deliberately not taken.
    return None


_NAME_STOP = {"calling", "here", "and", "i", "my", "the", "a", "an", "to",
              "for", "about", "on", "at", "from"}


def _extract_name(text: str) -> str | None:
    m = re.search(
        r"\b(?:my name is|name is|this is|i am|i'm|it'?s)\s+"
        r"([A-Za-z][a-z]+(?:\s+[A-Za-z][a-z]+){0,2})", text, re.IGNORECASE)
    if not m:
        return None
    raw = m.group(1).split()
    if raw and raw[0].lower() in _NAME_STOP | {
            "calling", "looking", "trying", "hoping", "not", "sorry"}:
        return None
    words = [w for w in raw if w.lower() not in _NAME_STOP]
    # Trim trailing non-name words the regex may have swallowed.
    while words and words[-1].lower() in {
            "calling", "and", "about", "for", "to", "on", "at"}:
        words.pop()
    if not words:
        return None
    # "I am calling about..." -> 'calling' filtered -> empty above.
    if words[0].lower() in {"calling", "looking", "trying", "hoping"}:
        return None
    return " ".join(w.capitalize() for w in words[:2])


def _spoken_digits(text: str) -> str:
    words = re.findall(r"[a-z]+", text.lower())
    run: list[str] = []
    best: list[str] = []
    for w in words:
        if w in _DIGIT_WORDS:
            run.append(_DIGIT_WORDS[w])
            if len(run) > len(best):
                best = list(run)
        else:
            run = []
    return "".join(best)


def _extract_phone(text: str) -> str | None:
    # Account numbers are extracted first by caller; a phone is a 10-digit
    # (or 11 with leading 1) run, grouped or continuous.
    m = re.search(r"(?:\+?1[\s.-]?)?\(?(\d{3})\)?[\s.-](\d{3})[\s.-](\d{4})\b", text)
    if m:
        return m.group(1) + m.group(2) + m.group(3)
    m = re.search(r"\b(\d{10})\b", text)
    if m:
        return m.group(1)
    digits = _spoken_digits(text)
    if len(digits) == 10:
        return digits
    return None


def _extract_account(text: str) -> str | None:
    m = re.search(
        r"\baccount(?:\s+number|\s+no\.?|\s+#)?\s*(?:is\s*)?"
        r"([A-Za-z]{0,3}-?\d{4,10})\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper().replace("-", "")
    m = re.search(r"\bacct\.?\s*(?:is\s*)?([A-Za-z]{0,3}-?\d{4,10})\b",
                  text, re.IGNORECASE)
    if m:
        return m.group(1).upper().replace("-", "")
    return None


def extract_slots(text: str) -> dict[str, str]:
    slots: dict[str, str] = {}
    account = _extract_account(text)
    if account:
        slots["account"] = account
    phone = _extract_phone(text)
    # A 10-digit account number would also look like a phone; account wins.
    if phone and phone != account:
        slots["phone"] = phone
    for key, fn in (("date", _extract_date), ("time", _extract_time),
                    ("name", _extract_name)):
        value = fn(text)
        if value:
            slots[key] = value
    return slots


def is_sensitive(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in SENSITIVE_PATTERNS)


def classify(text: str) -> NLUResult:
    """Classify one transcript turn. A leading barge-in marker
    (``[interrupt]`` / ``[barge-in]``) is stripped and flagged."""
    interrupted = False
    stripped = text.strip()
    m = re.match(r"\[(?:interrupt|barge-in)\]\s*", stripped, re.IGNORECASE)
    if m:
        interrupted = True
        stripped = stripped[m.end():]
    t = stripped.lower()
    intent = "unknown"
    for label, patterns in _INTENT_PATTERNS:
        if any(re.search(p, t) for p in patterns):
            intent = label
            break
    return NLUResult(
        intent=intent,
        slots=extract_slots(stripped),
        sensitive=is_sensitive(stripped),
        starts_with_deny=bool(re.match(r"\s*(?:no|nope)\b", t)),
        interrupted=interrupted,
    )
