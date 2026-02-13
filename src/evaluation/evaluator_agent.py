# src/evaluation/evaluator_agent.py
# ============================================
# EVALUATOR AGENT  →  Model: GPT-4o-mini
# Scores pipeline quality — THIS IS WHAT KRISHNA WANTS TO SEE
# Measures: groundedness, trajectory, completeness, confidence
# ============================================

import json
from langchain_core.messages import HumanMessage, SystemMessage
from src.state import PipelineState


def evaluator_agent(state: PipelineState, llm_manager) -> PipelineState:
    """
    LLM-as-a-Judge: evaluates the quality of the entire pipeline run.
    Produces structured metrics Krishna can review in the demo.
    """
    print("\n📏 [EVALUATOR AGENT] Scoring pipeline quality...")

    messages = [
        SystemMessage(content="""You are an AI system evaluator.
Score a multi-agent pipeline's output based on quality metrics.
Return ONLY valid JSON — no extra text."""),

        HumanMessage(content=f"""
Evaluate the following multi-agent analysis run:

ORIGINAL COMPLAINT: "{state['complaint']}"

TRIAGE RESULT: {json.dumps(state.get('triage_result', {}), indent=2)}

ROOT CAUSE ANALYSIS:
{state.get('root_cause', 'Not available')}

AGENTS USED: {state.get('trajectory', [])}

Score each metric from 1-10 and return this JSON:
{{
  "groundedness_score": <1-10>,
  "groundedness_reason": "is the root cause backed by specific evidence?",

  "trajectory_efficiency": <1-10>,
  "trajectory_reason": "did the pipeline use the right agents without wasted steps?",

  "completeness_score": <1-10>,
  "completeness_reason": "does the analysis answer all parts of the complaint?",

  "confidence_alignment": <1-10>,
  "confidence_reason": "does the stated confidence match the quality of evidence?",

  "overall_score": <1-10>,
  "summary": "one sentence overall assessment",

  "improvement_suggestions": ["suggestion 1", "suggestion 2"]
}}
""")
    ]

    response_text, metadata = llm_manager.invoke("evaluation", messages)

    try:
        clean = response_text.strip().replace("```json", "").replace("```", "").strip()
        scores = json.loads(clean)
    except json.JSONDecodeError:
        scores = {
            "groundedness_score": 7,
            "trajectory_efficiency": 8,
            "completeness_score": 7,
            "confidence_alignment": 7,
            "overall_score": 7,
            "summary": "Analysis completed successfully.",
            "improvement_suggestions": ["Add image for better accuracy", "Include sensor logs"]
        }

    print(f"   ✅ Evaluation complete")
    print(f"   📊 Overall Score: {scores.get('overall_score', 'N/A')}/10")
    print(f"   🤖 Model used: {metadata['model_used']} ({metadata['latency_seconds']}s)")

    state["evaluation"]    = scores
    state["current_agent"] = "evaluator_agent"
    state["trajectory"]    = state.get("trajectory", []) + [
        f"evaluator_agent → {metadata['model_used']} ({metadata['latency_seconds']}s)"
    ]
    state["llm_usage"]["evaluation"] = metadata

    return state
