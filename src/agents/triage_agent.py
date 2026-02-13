# src/agents/triage_agent.py
# ============================================
# TRIAGE AGENT  →  Model: GPT-4o-mini (fast + cheap)
# Decides which agents are needed for this complaint
# ============================================

import json
from langchain_core.messages import HumanMessage, SystemMessage
from src.state import PipelineState


def triage_agent(state: PipelineState, llm_manager) -> PipelineState:
    """
    First agent in the pipeline.
    Quickly classifies the complaint and decides which agents to call.
    Uses GPT-4o-mini because it's a simple routing task — no need for expensive models.
    """
    print("\n🔍 [TRIAGE AGENT] Classifying complaint...")

    has_image = bool(state.get("image_path"))
    has_log   = bool(state.get("sensor_log"))

    messages = [
        SystemMessage(content="""You are a triage agent for an automotive defect analysis system.
Your job is to quickly classify a complaint and decide which specialist agents are needed.
Always respond with valid JSON only — no extra text."""),

        HumanMessage(content=f"""
Complaint: "{state['complaint']}"
Has Image Attached: {has_image}
Has Sensor Log Attached: {has_log}

Based on this, return a JSON object:
{{
  "priority": "high | medium | low",
  "complaint_type": "mechanical | electrical | software | cosmetic | unknown",
  "agents_needed": ["vision_agent", "log_agent", "reasoning_agent"],
  "reason": "one sentence explaining your decision"
}}

Rules:
- Include "vision_agent" only if has_image is True OR complaint mentions visible damage
- Include "log_agent" only if has_log is True OR complaint mentions error codes/sensors
- Always include "reasoning_agent" for root cause analysis
- Set priority=high if safety is mentioned
""")
    ]

    response_text, metadata = llm_manager.invoke("triage", messages)

    # Parse JSON safely
    try:
        # Strip markdown code fences if present
        clean = response_text.strip().replace("```json", "").replace("```", "").strip()
        triage_result = json.loads(clean)
    except json.JSONDecodeError:
        triage_result = {
            "priority": "medium",
            "complaint_type": "unknown",
            "agents_needed": ["reasoning_agent"],
            "reason": "Could not parse complaint — defaulting to reasoning agent only."
        }

    agents_needed = triage_result.get("agents_needed", ["reasoning_agent"])

    print(f"   ✅ Priority: {triage_result['priority'].upper()}")
    print(f"   ✅ Type: {triage_result['complaint_type']}")
    print(f"   ✅ Agents needed: {agents_needed}")
    print(f"   🤖 Model used: {metadata['model_used']} ({metadata['latency_seconds']}s)")

    state["triage_result"]  = triage_result
    state["agents_needed"]  = agents_needed
    state["current_agent"]  = "triage_agent"
    state["trajectory"]     = state.get("trajectory", []) + [
        f"triage_agent → {metadata['model_used']} ({metadata['latency_seconds']}s)"
    ]
    state["llm_usage"] = state.get("llm_usage", {})
    state["llm_usage"]["triage"] = metadata

    return state
