# src/agents/reasoning_agent.py
# ============================================
# REASONING AGENT  →  Model: GPT-4o
# Synthesizes ALL findings → Root cause + action plan
# GPT-4o chosen for: best multi-step reasoning
# ============================================

from langchain_core.messages import HumanMessage, SystemMessage
from src.state import PipelineState


def reasoning_agent(state: PipelineState, llm_manager) -> PipelineState:
    """
    The "brain" of the pipeline.
    Receives all previous agent findings and determines root cause + action plan.
    Uses GPT-4o for its superior multi-step reasoning ability.
    """
    print("\n🧠 [REASONING AGENT] Determining root cause...")

    # Gather all available evidence
    evidence_sections = []

    if state.get("triage_result"):
        t = state["triage_result"]
        evidence_sections.append(
            f"TRIAGE:\n- Priority: {t.get('priority')}\n"
            f"- Type: {t.get('complaint_type')}\n- Reason: {t.get('reason')}"
        )

    if state.get("vision_analysis"):
        evidence_sections.append(f"VISUAL INSPECTION:\n{state['vision_analysis']}")

    if state.get("log_analysis"):
        evidence_sections.append(f"SENSOR/LOG DATA:\n{state['log_analysis']}")

    evidence = "\n\n".join(evidence_sections) if evidence_sections else "No supporting data."

    messages = [
        SystemMessage(content="""You are a senior automotive systems engineer.
You receive findings from multiple specialized agents and determine the root cause of defects.
Your analysis drives warranty decisions and repair orders — be precise and structured."""),

        HumanMessage(content=f"""
ORIGINAL COMPLAINT:
"{state['complaint']}"

EVIDENCE FROM SPECIALIST AGENTS:
{evidence}

Based on ALL evidence above, provide:

## ROOT CAUSE ANALYSIS
Identify the most likely root cause with confidence level (High/Medium/Low).

## SUPPORTING EVIDENCE
What specific findings support this conclusion?

## CONTRADICTING SIGNALS
Are there any findings that don't fit the root cause? Explain.

## RECOMMENDED ACTION
- Immediate fix
- Parts to inspect/replace
- Estimated repair complexity (Simple/Moderate/Complex)

## CONFIDENCE SCORE
Rate your confidence: X/10 and explain why.
""")
    ]

    response_text, metadata = llm_manager.invoke("reasoning", messages)

    print(f"   ✅ Root cause analysis complete")
    print(f"   🤖 Model used: {metadata['model_used']} ({metadata['latency_seconds']}s)")

    state["root_cause"]    = response_text
    state["current_agent"] = "reasoning_agent"
    state["trajectory"]    = state.get("trajectory", []) + [
        f"reasoning_agent → {metadata['model_used']} ({metadata['latency_seconds']}s)"
    ]
    state["llm_usage"]["reasoning"] = metadata

    return state
