# src/agents/log_agent.py
# ============================================
# LOG ANALYZER AGENT  →  Model: Claude Sonnet
# Reads long sensor logs / error codes / CAN bus data
# Claude chosen for: 200k context + best at structured extraction
# ============================================

from langchain_core.messages import HumanMessage, SystemMessage
from src.state import PipelineState


def log_agent(state: PipelineState, llm_manager) -> PipelineState:
    """
    Analyzes sensor logs, error codes, or CAN bus data.
    Uses Claude because it handles very long context better than GPT-4o.
    """
    print("\n📊 [LOG AGENT] Analyzing sensor/log data...")

    sensor_log = state.get("sensor_log", "")

    if not sensor_log:
        # Simulate log based on complaint
        sensor_log = f"[SIMULATED LOG for: {state['complaint']}]"

    messages = [
        SystemMessage(content="""You are an automotive diagnostic specialist.
You analyze vehicle sensor logs, error codes, and CAN bus data.
Extract key findings in a structured format.
Be precise — technicians rely on your analysis."""),

        HumanMessage(content=f"""
Vehicle Complaint: "{state['complaint']}"

Sensor Log / Error Data:
{sensor_log}

Please analyze and provide:
1. ERROR CODES DETECTED: List any fault codes found
2. ANOMALOUS READINGS: Sensor values outside normal range
3. TIMELINE: When did anomalies start?
4. CORRELATION: How does the data relate to the customer complaint?
5. RECOMMENDED DIAGNOSTIC STEPS: What should a technician check first?

Format your response clearly with these 5 sections.
""")
    ]

    response_text, metadata = llm_manager.invoke("long_context", messages)

    print(f"   ✅ Log analysis complete")
    print(f"   🤖 Model used: {metadata['model_used']} ({metadata['latency_seconds']}s)")

    state["log_analysis"]  = response_text
    state["current_agent"] = "log_agent"
    state["trajectory"]    = state.get("trajectory", []) + [
        f"log_agent → {metadata['model_used']} ({metadata['latency_seconds']}s)"
    ]
    state["llm_usage"]["log"] = metadata

    return state
