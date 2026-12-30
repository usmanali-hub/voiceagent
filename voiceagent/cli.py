"""Command line: run one simulated call, or the labelled benchmark."""
from __future__ import annotations

import argparse

from .agent import VoiceAgent
from .benchmark import format_report, run_benchmark

DEMO_TURNS = [
    "Hello.",
    "I need to book an appointment please.",
    "My name is Jane Doe.",
    "Tomorrow at 3 pm.",
    "My phone number is 555-123-4567.",
    "No, make it 4 pm instead.",
    "Yes, that's correct.",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="voiceagent",
        description="Call agent over simulated transcripts (no telephony, "
                    "no ASR/TTS, no LLM), with transcript scoring.")
    parser.add_argument("--benchmark", action="store_true",
                        help="run the labelled dataset vs the naive baseline")
    parser.add_argument("--turn", action="append", default=[],
                        help="user turn text (repeatable); default is a "
                             "scripted demo call")
    args = parser.parse_args(argv)

    if args.benchmark:
        print(format_report(run_benchmark()))
        return 0

    agent = VoiceAgent()
    result = agent.run_call(args.turn or DEMO_TURNS)
    for record in result.turns:
        print(f"user [{record.intent}]: {record.user_text}")
        print(f"agent ({record.state_after}): {record.agent_reply}")
    print(f"Outcome: {result.outcome}  slots={result.slots}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
