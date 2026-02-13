# src/agents/vision_agent.py
# ============================================
# VISION AGENT  →  Model: GPT-4o (multimodal)
# Analyzes images — damage photos, diagrams, charts
# ============================================

import base64
from pathlib import Path
from langchain_core.messages import HumanMessage, SystemMessage
from src.state import PipelineState


def _encode_image(image_path: str) -> str:
    """Convert image file to base64 string for GPT-4o vision."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _get_image_mime(image_path: str) -> str:
    ext = Path(image_path).suffix.lower()
    return {"jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".webp": "image/webp"}.get(ext, "image/jpeg")


def vision_agent(state: PipelineState, llm_manager) -> PipelineState:
    """
    Analyzes images using GPT-4o's native multimodal capability.
    If no image is present, simulates analysis from the complaint text.
    """
    print("\n👁️  [VISION AGENT] Analyzing visual data...")

    image_path = state.get("image_path")

    if image_path:
        # --- REAL IMAGE PATH ---
        image_b64  = _encode_image(image_path)
        mime_type  = _get_image_mime(image_path)

        messages = [
            SystemMessage(content="""You are an automotive damage inspection expert.
Analyze the provided image and identify: visible defects, damage location,
severity (minor/moderate/severe), and potential root causes."""),

            HumanMessage(content=[
                {
                    "type": "text",
                    "text": f"Customer complaint: '{state['complaint']}'\n\nAnalyze this image in detail:"
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{image_b64}",
                        "detail": "high"
                    }
                }
            ])
        ]
    else:
        # --- NO IMAGE: infer from complaint text ---
        messages = [
            SystemMessage(content="""You are an automotive damage inspection expert.
Based on the complaint description, infer likely visual symptoms and damage patterns."""),

            HumanMessage(content=f"""
No image was provided.
Customer complaint: "{state['complaint']}"

Based on this complaint, describe:
1. Likely visual symptoms a technician would observe
2. Common damage patterns for this type of complaint
3. What an inspection would likely reveal
4. Severity estimate (minor/moderate/severe)
""")
        ]

    response_text, metadata = llm_manager.invoke("vision", messages)

    print(f"   ✅ Vision analysis complete")
    print(f"   🤖 Model used: {metadata['model_used']} ({metadata['latency_seconds']}s)")

    state["vision_analysis"] = response_text
    state["current_agent"]   = "vision_agent"
    state["trajectory"]      = state.get("trajectory", []) + [
        f"vision_agent → {metadata['model_used']} ({metadata['latency_seconds']}s)"
    ]
    state["llm_usage"]["vision"] = metadata

    return state
