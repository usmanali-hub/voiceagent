"""voiceagent: call agent with transcript scoring (simulated transcripts,
no telephony, no ASR/TTS, no LLM)."""
from .agent import CallResult, NaiveKeywordAgent, TurnRecord, VoiceAgent
from .dataset import DATASET, Call, Turn, asr_pairs, build_dataset
from .nlu import INTENTS, REQUIRED_SLOTS, NLUResult, classify, extract_slots
from .scorer import Score, mean_wer, score_agent, wer

__all__ = ["Call", "CallResult", "DATASET", "INTENTS", "NLUResult",
           "NaiveKeywordAgent", "REQUIRED_SLOTS", "Score", "Turn",
           "TurnRecord", "VoiceAgent", "asr_pairs", "build_dataset",
           "classify", "extract_slots", "mean_wer", "score_agent", "wer"]
__version__ = "0.1.0"
