# src/llm_manager.py
# ============================================
# MULTI-LLM ROUTER
# Routes each task to the best model for the job
# ============================================

import os
import time
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


class LLMManager:
    """
    Routes tasks to the best LLM for the job.

    WHY different models for different tasks?
    - GPT-4o       → Best at complex reasoning + multimodal (images)
    - GPT-4o-mini  → Fast + cheap for simple routing decisions
    - Claude Sonnet→ Best at long context, structured output, following instructions
    - Gemini Pro   → Best at video/image analysis, Google ecosystem
    """

    def __init__(self):
        self._init_models()
        self.usage_stats = {
            "gpt4o":       {"calls": 0, "total_time": 0.0, "model": "gpt-4o"},
            "gpt4o_mini":  {"calls": 0, "total_time": 0.0, "model": "gpt-4o-mini"},
            "claude":      {"calls": 0, "total_time": 0.0, "model": "claude-sonnet-4-20250514"},
            "gemini":      {"calls": 0, "total_time": 0.0, "model": "gemini-1.5-pro"},
        }

    def _init_models(self):
        self.models = {
            "gpt4o":      ChatOpenAI(model="gpt-4o", temperature=0),
            "gpt4o_mini": ChatOpenAI(model="gpt-4o-mini", temperature=0),
            "claude":     ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0),
            "gemini":     ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0),
        }

    # ------------------------------------------------------------------
    # ROUTING TABLE
    # Loaded from dynamic_router (benchmark-driven) if available,
    # otherwise falls back to these hardcoded defaults.
    # ------------------------------------------------------------------
    STATIC_ROUTING_TABLE = {
        "triage":       "gpt4o_mini",
        "vision":       "gpt4o",
        "long_context": "claude",
        "reasoning":    "gpt4o",
        "summarization":"claude",
        "evaluation":   "gpt4o_mini",
    }

    # Map dynamic router model names → internal model keys
    DYNAMIC_NAME_MAP = {
        "gpt-4o":         "gpt4o",
        "gpt-4o-mini":    "gpt4o_mini",
        "claude-sonnet":  "claude",
        "gemini-1.5-pro": "gemini",
    }

    def get_model(self, task_type: str):
        """
        Return the best model for a given task type.
        Tries dynamic (benchmark-driven) routing first,
        falls back to static routing table.
        """
        try:
            from src.dynamic_router import get_router
            router        = get_router()
            dynamic_key   = router.get_model_key(task_type)
            model_key     = self.DYNAMIC_NAME_MAP.get(dynamic_key, "gpt4o_mini")
            routing_source = "benchmark"
        except Exception:
            model_key      = self.STATIC_ROUTING_TABLE.get(task_type, "gpt4o_mini")
            routing_source = "static"

        return self.models[model_key], model_key

    def invoke(self, task_type: str, messages: list) -> tuple[str, dict]:
        """
        Invoke the best model for task_type.
        Returns (response_text, metadata).
        """
        model, model_key = self.get_model(task_type)
        start = time.time()

        response = model.invoke(messages)

        elapsed = round(time.time() - start, 2)
        self.usage_stats[model_key]["calls"] += 1
        self.usage_stats[model_key]["total_time"] += elapsed

        metadata = {
            "model_used": self.usage_stats[model_key]["model"],
            "model_key": model_key,
            "latency_seconds": elapsed,
        }
        return response.content, metadata

    def get_report(self) -> dict:
        """Return usage stats for evaluation / demo display."""
        return {
            key: {
                **stats,
                "avg_latency": round(
                    stats["total_time"] / stats["calls"], 2
                ) if stats["calls"] > 0 else 0,
            }
            for key, stats in self.usage_stats.items()
        }
