# demo.py
# ============================================
# TERMINAL DEMO — Run this to test your pipeline
# Shows the full agent flow with colored output
# ============================================

import json
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from src.pipeline import run_pipeline

console = Console()


def print_section(title: str, content: str, color: str = "cyan"):
    console.print(Panel(content, title=f"[bold {color}]{title}[/bold {color}]",
                        border_style=color))


def print_evaluation(evaluation: dict):
    table = Table(title="📊 Evaluation Metrics", show_header=True,
                  header_style="bold magenta")
    table.add_column("Metric",  style="cyan",  width=30)
    table.add_column("Score",   style="green", width=10)
    table.add_column("Reason",  style="white", width=50)

    metrics = [
        ("Groundedness",         "groundedness_score",    "groundedness_reason"),
        ("Trajectory Efficiency","trajectory_efficiency",  "trajectory_reason"),
        ("Completeness",         "completeness_score",     "completeness_reason"),
        ("Confidence Alignment", "confidence_alignment",   "confidence_reason"),
        ("Overall Score",        "overall_score",          "summary"),
    ]

    for label, score_key, reason_key in metrics:
        score  = evaluation.get(score_key, "N/A")
        reason = evaluation.get(reason_key, "")[:80]
        color  = "green" if isinstance(score, int) and score >= 7 else "yellow"
        table.add_row(label, f"[{color}]{score}/10[/{color}]", reason)

    console.print(table)


def print_llm_usage(llm_usage: dict):
    table = Table(title="🤖 LLM Usage Summary", show_header=True,
                  header_style="bold blue")
    table.add_column("Agent",     style="cyan",   width=20)
    table.add_column("Model",     style="yellow", width=25)
    table.add_column("Latency",   style="green",  width=15)

    for agent_key, meta in llm_usage.items():
        if agent_key == "summary":
            continue
        model   = meta.get("model_used", "N/A")
        latency = f"{meta.get('latency_seconds', 0)}s"
        table.add_row(agent_key.title(), model, latency)

    console.print(table)


def run_demo(complaint: str, sensor_log: str = None):
    console.rule("[bold red]🚗 AUTOMOTIVE MULTI-AGENT PIPELINE DEMO[/bold red]")
    console.print(f"\n[bold]Complaint:[/bold] {complaint}\n")

    # Run the pipeline
    result = run_pipeline(complaint=complaint, sensor_log=sensor_log)

    # Print results
    triage = result.get("triage_result", {})
    print_section(
        "🔍 TRIAGE RESULT",
        f"Priority: {triage.get('priority', 'N/A').upper()}\n"
        f"Type: {triage.get('complaint_type', 'N/A')}\n"
        f"Agents Used: {', '.join(result.get('agents_needed', []))}\n"
        f"Reason: {triage.get('reason', 'N/A')}",
        "yellow"
    )

    if result.get("vision_analysis"):
        print_section("👁️  VISION ANALYSIS", result["vision_analysis"], "blue")

    if result.get("log_analysis"):
        print_section("📊 LOG ANALYSIS", result["log_analysis"], "magenta")

    if result.get("root_cause"):
        print_section("🧠 ROOT CAUSE ANALYSIS", result["root_cause"], "green")

    print_evaluation(result.get("evaluation", {}))
    print_llm_usage(result.get("llm_usage", {}))

    console.print("\n[bold]Agent Trajectory:[/bold]")
    for step in result.get("trajectory", []):
        console.print(f"  → {step}")

    console.rule("[bold green]✅ DEMO COMPLETE[/bold green]")
    return result


# ============================================
# SAMPLE COMPLAINTS TO DEMO
# ============================================
if __name__ == "__main__":

    # --- DEMO 1: Simple complaint (no image, no log) ---
    run_demo(
        complaint="My car ac fan sound coming when i turn on heat"
    )

    # --- DEMO 2: Complaint with sensor log ---
    # run_demo(
    #     complaint="Check engine light came on and car stalls at idle.",
    #     sensor_log="ERROR: P0300 Random/Multiple Cylinder Misfire Detected\n"
    #                "RPM: 650 (below normal idle 750-850)\n"
    #                "O2 Sensor Bank 1: 0.1V (normal: 0.1-0.9V cycling)\n"
    #                "Coolant Temp: 195°F (normal)\n"
    #                "Fuel Trim Short: +22% (should be <10%)"
    # )
