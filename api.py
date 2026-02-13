# api.py
# ============================================
# FASTAPI BACKEND — Demo Interface for Krishna
# ============================================

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn

from src.pipeline import run_pipeline

app = FastAPI(
    title="Automotive Multi-Agent Pipeline",
    description="Multi-LLM agentic system for automotive defect analysis",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Request / Response Models ----

class AnalysisRequest(BaseModel):
    complaint: str
    sensor_log: Optional[str] = None

class AgentStep(BaseModel):
    agent: str
    model_used: str
    latency: float

class EvaluationResult(BaseModel):
    groundedness_score: int
    trajectory_efficiency: int
    completeness_score: int
    overall_score: int
    summary: str

class AnalysisResponse(BaseModel):
    complaint: str
    triage: dict
    vision_analysis: str
    log_analysis: str
    root_cause: str
    evaluation: dict
    trajectory: list
    llm_usage: dict


# ---- Endpoints ----

@app.get("/")
def root():
    return {
        "message": "Automotive Multi-Agent Pipeline API",
        "status": "running",
        "endpoints": {
            "POST /analyze": "Submit a complaint for analysis",
            "GET /health":   "Check API health",
            "GET /models":   "View LLM routing table"
        }
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/models")
def get_models():
    """Show which LLM handles which task — data-driven or static fallback."""
    try:
        from src.dynamic_router import get_router
        router = get_router()
        report = router.get_routing_report()
        return {
            **report,
            "explanation": "Routing is benchmark-driven — each model was tested and scored before being assigned."
            if report["data_driven"]
            else "Routing is using static defaults. Run benchmark.py to generate data-driven routing."
        }
    except Exception:
        return {
            "routing_table": {
                "triage":       "gpt-4o-mini",
                "vision":       "gpt-4o",
                "long_context": "claude-sonnet",
                "reasoning":    "gpt-4o",
                "evaluation":   "gpt-4o-mini",
            },
            "data_driven": False,
            "explanation": "Static routing fallback."
        }

@app.get("/benchmark")
def get_benchmark_results():
    """Return raw benchmark results for the frontend dashboard."""
    import os, json
    path = "benchmark_results.json"
    if not os.path.exists(path):
        return {"error": "No benchmark data yet. Run: python benchmark.py", "results": []}
    with open(path) as f:
        data = json.load(f)
    return {"results": data, "total": len(data)}

@app.get("/benchmark/compare/{task_type}")
def compare_models_for_task(task_type: str):
    """Return ranked model comparison for a specific task type."""
    try:
        from src.dynamic_router import get_router
        router = get_router()
        ranked = router.compare_models(task_type)
        return {"task_type": task_type, "models": ranked}
    except Exception as e:
        return {"error": str(e)}

@app.post("/analyze", response_model=AnalysisResponse)
def analyze_complaint(request: AnalysisRequest):
    """
    Main endpoint — runs the full multi-agent pipeline.
    Submit a vehicle complaint and get a complete analysis.
    """
    if not request.complaint.strip():
        raise HTTPException(status_code=400, detail="Complaint cannot be empty.")

    try:
        result = run_pipeline(
            complaint=request.complaint,
            sensor_log=request.sensor_log
        )
        return AnalysisResponse(
            complaint=result["complaint"],
            triage=result["triage_result"],
            vision_analysis=result.get("vision_analysis", ""),
            log_analysis=result.get("log_analysis", ""),
            root_cause=result.get("root_cause", ""),
            evaluation=result.get("evaluation", {}),
            trajectory=result.get("trajectory", []),
            llm_usage=result.get("llm_usage", {})
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
