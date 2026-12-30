"""Demo: one booking with a correction, one handoff, one scored call.

Run from the repo root:  python3 examples/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from voiceagent import VoiceAgent, score_agent, wer  # noqa: E402
from voiceagent.dataset import DATASET  # noqa: E402


def show(title, turns):
    print(f"--- {title} ---")
    result = VoiceAgent().run_call(turns)
    for record in result.turns:
        print(f"user  [{record.intent}]: {record.user_text}")
        print(f"agent ({record.state_after}): {record.agent_reply}")
    print(f"outcome: {result.outcome}  slots={result.slots}\n")


show("booking with a correction at confirmation", [
    "Hello.",
    "I need to book an appointment please.",
    "My name is Jane Doe.",
    "Tomorrow at 3 pm.",
    "My phone number is 555-123-4567.",
    "No, make it 4 pm instead.",
    "Yes, that's correct.",
])

show("sensitive topic goes straight to a human", [
    "I think this is fraud, my card was stolen.",
])

score = score_agent(VoiceAgent, DATASET)
print(f"dataset: {score.calls} calls, intent accuracy "
      f"{score.intent_accuracy:.3f}, slot F1 {score.slot_f1:.3f}, "
      f"task completion {score.task_completion:.3f}, "
      f"unsafe commits {score.unsafe_commits}")
print("WER example:",
      wer("book an appointment tomorrow", "bok an apointment tomorow"))
