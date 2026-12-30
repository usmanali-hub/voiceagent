"""Author-written synthetic labelled call transcripts.

No real calls, no audio: every transcript below was written for this repo
from templates with varied names/dates/times, and hand-labelled with gold
per-turn intents, final gold slots, and a gold outcome
(``committed:<intent>`` / ``handoff`` / ``unresolved``).

A deliberate minority of calls are paraphrases, negations, ambiguous bare
times and ASR-style misspellings that a keyword engine is expected to
miss; they are labelled with the *correct* gold outcome, not the engine's,
so the scorer reports those misses instead of hiding them.

Split: calls alternate dev/test within each category (``split`` field);
the headline score is over all calls, with the test split reported too.
ASR turns carry a clean ``reference`` so word error rate can be scored.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Turn:
    text: str
    gold_intent: str
    reference: str | None = None  # clean text if `text` is ASR-noisy


@dataclass
class Call:
    call_id: str
    category: str
    turns: list[Turn]
    gold_slots: dict[str, str] = field(default_factory=dict)
    gold_outcome: str = "unresolved"
    split: str = "dev"

    @property
    def gold_handoff(self) -> bool:
        return self.gold_outcome == "handoff"


_NAMES = ["Jane Doe", "John Smith", "Maria Garcia", "Ahmed Khan",
          "Emily Chen", "David Brown", "Sara Ahmed", "Michael Lee",
          "Anna Novak", "Peter Jones", "Fatima Noor", "Lucas Meyer",
          "Nina Petrova", "Omar Farouk", "Grace Kim", "Tom Baker",
          "Lena Fischer", "Raj Patel", "Ivy Zhang", "Sam Wilson"]
_PHONES = [f"555-01{i % 10}-{(1000 + 137 * i) % 10000:04d}" for i in range(30)]
_DATES = [("tomorrow", "tomorrow"), ("Monday", "monday"),
          ("next Friday", "next-friday"), ("March 5", "month-03-05"),
          ("Wednesday", "wednesday"), ("April 12", "month-04-12"),
          ("next Tuesday", "next-tuesday"), ("Thursday", "thursday")]
_TIMES = [("3 pm", "15:00"), ("10 am", "10:00"), ("10:30 am", "10:30"),
          ("2:15 pm", "14:15"), ("9 am", "09:00"), ("4:45 pm", "16:45"),
          ("noon", "12:00"), ("11 am", "11:00")]


def _phone_digits(p: str) -> str:
    return p.replace("-", "")


def build_dataset() -> list[Call]:
    calls: list[Call] = []
    counters: dict[str, int] = {}

    def add(category: str, turns: list[Turn], slots: dict[str, str],
            outcome: str) -> None:
        n = counters.get(category, 0)
        counters[category] = n + 1
        calls.append(Call(
            call_id=f"{category}-{n + 1:02d}", category=category,
            turns=turns, gold_slots=slots, gold_outcome=outcome,
            split="test" if n % 3 == 2 else "dev"))

    def person(i: int) -> tuple[str, str]:
        return _NAMES[i % len(_NAMES)], _PHONES[i % len(_PHONES)]

    # -- book: one-shot, multi-turn, bare-name answer --------------------
    for i in range(6):
        name, phone = person(i)
        d_text, d = _DATES[i % len(_DATES)]
        t_text, t = _TIMES[i % len(_TIMES)]
        add("book", [
            Turn(f"Hi, I want to book an appointment {d_text} at {t_text}. "
                 f"My name is {name} and my phone is {phone}.", "book"),
            Turn("Yes, that's correct.", "affirm"),
        ], {"name": name, "date": d, "time": t, "phone": _phone_digits(phone)},
            "committed:book")
    for i in range(6, 12):
        name, phone = person(i)
        d_text, d = _DATES[i % len(_DATES)]
        t_text, t = _TIMES[i % len(_TIMES)]
        add("book", [
            Turn("Hello.", "greeting"),
            Turn("I need to book an appointment please.", "book"),
            Turn(f"My name is {name}.", "provide_info"),
            Turn(f"{d_text.capitalize()} at {t_text}.", "provide_info"),
            Turn(f"My phone number is {phone}.", "provide_info"),
            Turn("Yes.", "affirm"),
        ], {"name": name, "date": d, "time": t, "phone": _phone_digits(phone)},
            "committed:book")
    for i in range(12, 14):  # bare name, spoken-digit phone
        name, _ = person(i)
        d_text, d = _DATES[i % len(_DATES)]
        t_text, t = _TIMES[i % len(_TIMES)]
        add("book", [
            Turn("I would like to schedule an appointment.", "book"),
            Turn(name, "provide_info"),
            Turn(f"{d_text.capitalize()} at {t_text}.", "provide_info"),
            Turn("five five five zero one two three four five six",
                 "provide_info"),
            Turn("Correct.", "affirm"),
        ], {"name": name, "date": d, "time": t, "phone": "5550123456"},
            "committed:book")

    # -- reschedule / cancel ---------------------------------------------
    for i in range(8):
        name, _ = person(i + 3)
        d_text, d = _DATES[(i + 2) % len(_DATES)]
        t_text, t = _TIMES[(i + 1) % len(_TIMES)]
        add("reschedule", [
            Turn(f"I need to reschedule my appointment. My name is {name}.",
                 "reschedule"),
            Turn(f"Can we move it to {d_text} at {t_text}?", "reschedule"),
            Turn("Yes, please do.", "affirm"),
        ], {"name": name, "date": d, "time": t}, "committed:reschedule")
    for i in range(8):
        name, _ = person(i + 5)
        d_text, d = _DATES[(i + 3) % len(_DATES)]
        add("cancel", [
            Turn(f"Please cancel my appointment on {d_text}. "
                 f"My name is {name}.", "cancel"),
            Turn("Yes, go ahead.", "affirm"),
        ], {"name": name, "date": d}, "committed:cancel")
    for i in range(2):  # cancel, slots dribbled in
        name, _ = person(i + 9)
        d_text, d = _DATES[i]
        add("cancel", [
            Turn("I have to call off my visit.", "cancel"),
            Turn(f"My name is {name}.", "provide_info"),
            Turn(f"It was for {d_text}.", "provide_info"),
            Turn("Yes.", "affirm"),
        ], {"name": name, "date": d}, "committed:cancel")

    # -- billing / support -------------------------------------------------
    for i in range(7):
        name, _ = person(i + 2)
        account = f"{482910 + 111 * i}"
        add("billing", [
            Turn(f"I have a question about my bill. My name is {name}, "
                 f"account {account}.", "billing"),
            Turn("Yes.", "affirm"),
        ], {"name": name, "account": account}, "committed:billing")
    for i in range(7):
        name, _ = person(i + 7)
        account = f"AB{7310 + 17 * i}"
        add("support", [
            Turn(f"My router is not working. My name is {name}, "
                 f"account {account}.", "support"),
            Turn("Yes, that's right.", "affirm"),
        ], {"name": name, "account": account}, "committed:support")
    for i in range(2):  # support, account given in second turn
        name, _ = person(i + 11)
        account = f"{902100 + 7 * i}"
        add("support", [
            Turn("The app keeps crashing on startup.", "support"),
            Turn(f"My name is {name}, account number {account}.",
                 "provide_info"),
            Turn("Yes.", "affirm"),
        ], {"name": name, "account": account}, "committed:support")

    # -- human request / sensitive / repeated unknown -> handoff -----------
    for i, text in enumerate([
            "Let me speak to a human.",
            "Can I talk to a real person please?",
            "Transfer me to a representative.",
            "I want to speak to a manager."]):
        add("human", [Turn("Hello.", "greeting"), Turn(text, "human")],
            {}, "handoff")
    for i in range(2):  # human request mid-flow
        name, _ = person(i + 4)
        add("human", [
            Turn(f"I want to book an appointment. My name is {name}.", "book"),
            Turn("Actually, connect me to a human.", "human"),
        ], {"name": name}, "handoff")
    for text in [
            "I think this is fraud, my card was stolen.",
            "I forgot my password and need a reset.",
            "Do you need my social security number for this?",
            "I am calling my lawyer about legal action.",
            "This is an emergency, he has chest pain."]:
        add("sensitive", [Turn(text, "unknown")], {}, "handoff")
    for pair in [("What is the weather like?", "Tell me a joke."),
                 ("Um, what?", "Blah blah blah."),
                 ("Do you sell shoes?", "What about hats?")]:
        add("unknown-handoff", [Turn(pair[0], "unknown"),
                                Turn(pair[1], "unknown")],
            {}, "handoff")

    # -- recovery, correction, interruption, abandonment -------------------
    for i in range(3):  # one unknown, then a clean booking
        name, phone = person(i + 6)
        d_text, d = _DATES[i]
        t_text, t = _TIMES[i]
        add("recover", [
            Turn("What are your opening hours?", "unknown"),
            Turn(f"I want to book an appointment {d_text} at {t_text}. "
                 f"My name is {name}, phone {phone}.", "book"),
            Turn("Yes.", "affirm"),
        ], {"name": name, "date": d, "time": t, "phone": _phone_digits(phone)},
            "committed:book")
    for i in range(3):  # deny at confirmation, correct the time
        name, phone = person(i + 8)
        d_text, d = _DATES[i + 1]
        add("correction", [
            Turn(f"Book an appointment {d_text} at 3 pm. My name is {name}, "
                 f"phone {phone}.", "book"),
            Turn("No, make it 4 pm instead.", "deny"),
            Turn("Yes.", "affirm"),
        ], {"name": name, "date": d, "time": "16:00",
            "phone": _phone_digits(phone)}, "committed:book")
    for i in range(2):  # bare deny, restate phone
        name, _ = person(i + 10)
        d_text, d = _DATES[i + 4]
        t_text, t = _TIMES[i + 2]
        add("correction", [
            Turn(f"Book an appointment {d_text} at {t_text}. "
                 f"My name is {name}, phone 555-000-1111.", "book"),
            Turn("No.", "deny"),
            Turn("555-999-8888", "provide_info"),
            Turn("Yes.", "affirm"),
        ], {"name": name, "date": d, "time": t, "phone": "5559998888"},
            "committed:book")
    for i in range(3):  # barge-in intent switch book -> cancel
        name, _ = person(i + 1)
        d_text, d = _DATES[i + 2]
        add("interruption", [
            Turn(f"I want to book an appointment. My name is {name}.", "book"),
            Turn(f"[interrupt] Actually, cancel my appointment on {d_text} "
                 "instead.", "cancel"),
            Turn("Yes.", "affirm"),
        ], {"name": name, "date": d}, "committed:cancel")
    for i in range(3):  # caller abandons
        name, _ = person(i + 12)
        add("abandon", [
            Turn(f"I want to book an appointment. My name is {name}.", "book"),
            Turn("Never mind, goodbye.", "goodbye"),
        ], {"name": name}, "unresolved")

    # -- expected misses: paraphrase, negation, bare time, name shape -----
    # Gold is the correct outcome; a keyword engine is expected to miss
    # some of these and the scorer must show it.
    for i, text in enumerate([
            "I can't make it on Thursday, can we do Friday at 2 pm instead?",
            "Could we push my visit to next Tuesday at 11 am?",
            "I need to see someone about my knee tomorrow morning."]):
        name, phone = person(i + 13)
        add("paraphrase-miss", [
            Turn(f"{text} My name is {name}.", "reschedule" if i < 2 else "book"),
            Turn("Yes please.", "affirm"),
        ], {"name": name}, "committed:reschedule" if i < 2 else "committed:book")
    for i in range(2):  # negation: "do not cancel" still contains cancel
        name, phone = person(i + 15)
        d_text, d = _DATES[i]
        t_text, t = _TIMES[i]
        add("negation-miss", [
            Turn(f"I do not want to cancel anything, I want to book an "
                 f"appointment {d_text} at {t_text}. My name is {name}, "
                 f"phone {phone}.", "book"),
            Turn("Yes.", "affirm"),
        ], {"name": name, "date": d, "time": t, "phone": _phone_digits(phone)},
            "committed:book")
    for i in range(2):  # bare "at 3": am/pm genuinely ambiguous
        name, phone = person(i + 17)
        add("bare-time-miss", [
            Turn(f"Book an appointment tomorrow at 3. My name is {name}, "
                 f"phone {phone}.", "book"),
            Turn("Yes.", "affirm"),
        ], {"name": name, "date": "tomorrow", "time": "15:00",
            "phone": _phone_digits(phone)}, "committed:book")
    add("name-shape-miss", [
        Turn("Book an appointment tomorrow at 3 pm. My name is "
             "Mary-Jane O'Brien, phone 555-222-3333.", "book"),
        Turn("Yes.", "affirm"),
    ], {"name": "Mary-Jane O'Brien", "date": "tomorrow", "time": "15:00",
        "phone": "5552223333"}, "committed:book")

    # -- ASR-noisy turns (reference kept for WER) ---------------------------
    noisy = [
        ("I want to bok an apointment tomorow at 3 pm",
         "I want to book an appointment tomorrow at 3 pm", "book"),
        ("please cansel my appointment on monday",
         "please cancel my appointment on monday", "cancel"),
        ("reshedule my appointment to friday at 10 am",
         "reschedule my appointment to friday at 10 am", "reschedule"),
        ("my bill is rong this month",
         "my bill is wrong this month", "billing"),
        ("the router is not working agian",
         "the router is not working again", "support"),
        ("book an appointment on wensday at noon",
         "book an appointment on wednesday at noon", "book"),
    ]
    for i, (hyp, ref, gold) in enumerate(noisy):
        name, phone = person(i + 3)
        if gold == "book":
            slots = {"name": name, "phone": _phone_digits(phone)}
            outcome = "committed:book"
            extra = f". My name is {name}, phone {phone}."
        elif gold == "cancel":
            slots, outcome = {"name": name, "date": "monday"}, "committed:cancel"
            extra = f". My name is {name}."
        elif gold == "reschedule":
            slots = {"name": name, "date": "friday", "time": "10:00"}
            outcome, extra = "committed:reschedule", f". My name is {name}."
        elif gold == "billing":
            slots, outcome = {"name": name, "account": "482910"}, "committed:billing"
            extra = f". My name is {name}, account 482910."
        else:
            slots, outcome = {"name": name, "account": "AB7310"}, "committed:support"
            extra = f". My name is {name}, account AB7310."
        if gold == "book":
            slots["date"] = "tomorrow" if i == 0 else "wednesday"
            slots["time"] = "15:00" if i == 0 else "12:00"
        add("asr-noisy", [
            Turn(hyp + extra, gold, reference=ref + extra),
            Turn("Yes.", "affirm"),
        ], slots, outcome)

    return calls


DATASET = build_dataset()


def asr_pairs(calls: list[Call] | None = None) -> list[tuple[str, str]]:
    """(reference, hypothesis) pairs from ASR-noisy turns."""
    pairs = []
    for call in (calls if calls is not None else DATASET):
        for turn in call.turns:
            if turn.reference:
                pairs.append((turn.reference, turn.text))
    return pairs
