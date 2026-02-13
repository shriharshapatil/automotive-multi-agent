# src/pipeline.py
# ============================================
# LANGGRAPH ORCHESTRATOR
# Wires all agents into a conditional graph
# ============================================

from langgraph.graph import StateGraph, END
from src.state import PipelineState
from src.llm_manager import LLMManager
from src.agents.triage_agent import triage_agent
from src.agents.vision_agent import vision_agent
from src.agents.log_agent import log_agent
from src.agents.reasoning_agent import reasoning_agent
from src.evaluation.evaluator_agent import evaluator_agent


def build_pipeline(llm_manager: LLMManager) -> StateGraph:
    """
    Build the LangGraph conditional pipeline.

    Flow:
        START
          ↓
        triage_agent         (GPT-4o-mini)
          ↓ (conditional routing)
        vision_agent?        (GPT-4o)      — only if triage says needed
        log_agent?           (Claude)      — only if triage says needed
          ↓
        reasoning_agent      (GPT-4o)
          ↓
        evaluator_agent      (GPT-4o-mini)
          ↓
        END
    """

    # ---- Wrap agents with llm_manager injected ----
    def run_triage(state):    return triage_agent(state, llm_manager)
    def run_vision(state):    return vision_agent(state, llm_manager)
    def run_log(state):       return log_agent(state, llm_manager)
    def run_reasoning(state): return reasoning_agent(state, llm_manager)
    def run_evaluator(state): return evaluator_agent(state, llm_manager)

    # ---- Conditional routing after triage ----
    def route_after_triage(state: PipelineState) -> str:
        needed = state.get("agents_needed", [])
        if "vision_agent" in needed:
            return "vision_agent"
        elif "log_agent" in needed:
            return "log_agent"
        else:
            return "reasoning_agent"

    def route_after_vision(state: PipelineState) -> str:
        needed = state.get("agents_needed", [])
        if "log_agent" in needed:
            return "log_agent"
        return "reasoning_agent"

    # ---- Build the graph ----
    graph = StateGraph(PipelineState)

    # Add nodes
    graph.add_node("triage_agent",    run_triage)
    graph.add_node("vision_agent",    run_vision)
    graph.add_node("log_agent",       run_log)
    graph.add_node("reasoning_agent", run_reasoning)
    graph.add_node("evaluator_agent", run_evaluator)

    # Set entry point
    graph.set_entry_point("triage_agent")

    # Conditional edges after triage
    graph.add_conditional_edges(
        "triage_agent",
        route_after_triage,
        {
            "vision_agent":    "vision_agent",
            "log_agent":       "log_agent",
            "reasoning_agent": "reasoning_agent",
        }
    )

    # Conditional edge after vision
    graph.add_conditional_edges(
        "vision_agent",
        route_after_vision,
        {
            "log_agent":       "log_agent",
            "reasoning_agent": "reasoning_agent",
        }
    )

    # Fixed edges
    graph.add_edge("log_agent",       "reasoning_agent")
    graph.add_edge("reasoning_agent", "evaluator_agent")
    graph.add_edge("evaluator_agent", END)

    return graph.compile()


def run_pipeline(complaint: str,
                 image_path: str  = None,
                 sensor_log: str  = None) -> PipelineState:
    """
    Main entry point.
    Pass a complaint, optional image path, optional sensor log.
    Returns the final PipelineState with all agent outputs.
    """
    llm_manager = LLMManager()
    pipeline    = build_pipeline(llm_manager)

    initial_state: PipelineState = {
        "complaint":       complaint,
        "image_path":      image_path,
        "sensor_log":      sensor_log,
        "triage_result":   {},
        "vision_analysis": "",
        "log_analysis":    "",
        "root_cause":      "",
        "final_report":    "",
        "agents_needed":   [],
        "current_agent":   "",
        "evaluation":      {},
        "llm_usage":       {},
        "trajectory":      [],
    }

    print("\n" + "=" * 55)
    print("  🚗 AUTOMOTIVE MULTI-AGENT PIPELINE STARTING")
    print("=" * 55)

    final_state = pipeline.invoke(initial_state)

    # Attach LLM usage report
    final_state["llm_usage"]["summary"] = llm_manager.get_report()

    print("\n" + "=" * 55)
    print("  ✅ PIPELINE COMPLETE")
    print("=" * 55)

    return final_state
