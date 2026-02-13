# src/state.py
# ============================================
# SHARED STATE — passed between every agent
# This is the "memory" of the pipeline
# ============================================

from typing import TypedDict, List, Optional


class PipelineState(TypedDict):
    # ---- INPUT ----
    complaint: str              # Raw customer complaint text
    image_path: Optional[str]  # Optional path to damage image
    sensor_log: Optional[str]  # Optional raw sensor/log data

    # ---- AGENT OUTPUTS ----
    triage_result: dict         # Triage agent decision
    vision_analysis: str        # What the vision agent saw
    log_analysis: str           # What the log agent found
    root_cause: str             # Reasoning agent conclusion
    final_report: str           # Synthesizer final output

    # ---- ROUTING ----
    agents_needed: List[str]    # Agents selected by triage
    current_agent: str          # Currently running agent

    # ---- EVALUATION (for Krishna's metrics requirement) ----
    evaluation: dict            # Scores from evaluator agent
    llm_usage: dict             # Which LLMs were used + latency
    trajectory: List[str]       # Path taken through agents