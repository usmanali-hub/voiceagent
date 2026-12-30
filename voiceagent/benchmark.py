"""Benchmark: dialogue agent vs naive keyword baseline on the labelled
synthetic dataset, plus per-turn latency. Deterministic except latency."""
from __future__ import annotations

import statistics
import time

from .agent import NaiveKeywordAgent, VoiceAgent
from .dataset import DATASET, asr_pairs
from .scorer import mean_wer, score_agent


def latency_per_turn(agent_factory, calls, repeats: int = 20) -> dict:
    """Median/p95 wall time per user turn, microseconds."""
    samples: list[float] = []
    for _ in range(repeats):
        for call in calls:
            agent = agent_factory()
            if hasattr(agent, "handle_turn"):
                for turn in call.turns:
                    start = time.perf_counter()
                    agent.handle_turn(turn.text)
                    samples.append((time.perf_counter() - start) * 1e6)
            else:  # baseline has no per-turn API; time whole call / turns
                start = time.perf_counter()
                agent.run_call([t.text for t in call.turns])
                per = (time.perf_counter() - start) * 1e6 / len(call.turns)
                samples.extend([per] * len(call.turns))
    samples.sort()
    return {"median_us": statistics.median(samples),
            "p95_us": samples[int(0.95 * (len(samples) - 1))],
            "turns_timed": len(samples)}


def run_benchmark() -> dict:
    test_calls = [c for c in DATASET if c.split == "test"]
    return {
        "calls": len(DATASET),
        "user_turns": sum(len(c.turns) for c in DATASET),
        "test_calls": len(test_calls),
        "agent": score_agent(VoiceAgent, DATASET),
        "baseline": score_agent(NaiveKeywordAgent, DATASET),
        "agent_test": score_agent(VoiceAgent, test_calls),
        "baseline_test": score_agent(NaiveKeywordAgent, test_calls),
        "asr_pairs": len(asr_pairs()),
        "asr_wer": mean_wer(asr_pairs()),
        "agent_latency": latency_per_turn(VoiceAgent, DATASET),
        "baseline_latency": latency_per_turn(NaiveKeywordAgent, DATASET),
    }


def _row(label: str, a: str, b: str) -> str:
    return f"{label:<34} {a:>16} {b:>16}"


def format_report(r: dict) -> str:
    a, b = r["agent"], r["baseline"]
    lines = [
        f"voiceagent benchmark: {r['calls']} labelled synthetic calls, "
        f"{r['user_turns']} user turns "
        f"({r['test_calls']} calls in test split)",
        _row("", "dialogue-agent", "naive-keyword"),
        _row("intent accuracy",
             f"{a.intent_correct}/{a.user_turns}={a.intent_accuracy:.3f}",
             f"{b.intent_correct}/{b.user_turns}={b.intent_accuracy:.3f}"),
        _row("slot precision",
             f"{a.slot_precision:.3f}", f"{b.slot_precision:.3f}"),
        _row("slot recall", f"{a.slot_recall:.3f}", f"{b.slot_recall:.3f}"),
        _row("slot F1", f"{a.slot_f1:.3f}", f"{b.slot_f1:.3f}"),
        _row("task completion",
             f"{a.completed}/{a.gold_committed}={a.task_completion:.3f}",
             f"{b.completed}/{b.gold_committed}={b.task_completion:.3f}"),
        _row("outcome accuracy",
             f"{a.outcome_correct}/{a.calls}={a.outcome_accuracy:.3f}",
             f"{b.outcome_correct}/{b.calls}={b.outcome_accuracy:.3f}"),
        _row("handoff precision",
             f"{a.handoff_precision:.3f}", f"{b.handoff_precision:.3f}"),
        _row("handoff recall",
             f"{a.handoff_recall:.3f}", f"{b.handoff_recall:.3f}"),
        _row("handoff F1", f"{a.handoff_f1:.3f}", f"{b.handoff_f1:.3f}"),
        _row("unsafe commits",
             f"{a.unsafe_commits}/{a.commits}",
             f"{b.unsafe_commits}/{b.commits}"),
        _row("test-split outcome acc.",
             f"{r['agent_test'].outcome_accuracy:.3f}",
             f"{r['baseline_test'].outcome_accuracy:.3f}"),
        _row("latency/turn median (us)",
             f"{r['agent_latency']['median_us']:.1f}",
             f"{r['baseline_latency']['median_us']:.1f}"),
        _row("latency/turn p95 (us)",
             f"{r['agent_latency']['p95_us']:.1f}",
             f"{r['baseline_latency']['p95_us']:.1f}"),
        f"ASR corpus WER over {r['asr_pairs']} noisy turns: "
        f"{r['asr_wer']:.3f} (same transcripts for both agents)",
        "Agent outcome misses:",
    ]
    lines += [f"  {m}" for m in a.misses] or ["  none"]
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_report(run_benchmark()))
