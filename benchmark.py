# benchmark.py
# ============================================
# MULTI-LLM BENCHMARK RUNNER
# Tests all models on the same complaints
# Produces data-driven proof of routing decisions
# ============================================

import os
import time
import json
import statistics
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

load_dotenv()
console = Console()

# ============================================
# MODELS TO BENCHMARK
# ============================================
MODELS = {
    "gpt-4o":            ChatOpenAI(model="gpt-4o",            temperature=0),
    "gpt-4o-mini":       ChatOpenAI(model="gpt-4o-mini",       temperature=0),
    "claude-sonnet":     ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0),
    "gemini-1.5-pro":    ChatGoogleGenerativeAI(model="gemini-1.5-pro",  temperature=0),
}

# Cost per 1k tokens (input + output estimate) in USD
MODEL_COSTS = {
    "gpt-4o":         0.005,
    "gpt-4o-mini":    0.0003,
    "claude-sonnet":  0.003,
    "gemini-1.5-pro": 0.00125,
}

# ============================================
# TEST CASES — same complaints run on all models
# ============================================
TEST_CASES = [
    {
        "id":        "TC001",
        "task_type": "triage",
        "complaint": "My car makes a grinding noise when braking at high speeds and the steering wheel vibrates above 60mph.",
        "expected_keywords": ["brake", "rotor", "caliper", "wheel", "mechanical"],
        "expected_priority": "high",
    },
    {
        "id":        "TC002",
        "task_type": "reasoning",
        "complaint": "Check engine light came on. Car stalls at idle. Error codes: P0300 random misfire, fuel trim +22%.",
        "expected_keywords": ["misfire", "fuel", "ignition", "spark", "injector"],
        "expected_priority": "high",
    },
    {
        "id":        "TC003",
        "task_type": "triage",
        "complaint": "Slight rattling noise from dashboard at certain speeds, only noticeable on rough roads.",
        "expected_keywords": ["rattle", "dashboard", "panel", "vibration", "loose"],
        "expected_priority": "low",
    },
    {
        "id":        "TC004",
        "task_type": "reasoning",
        "complaint": "Temperature gauge climbs to red after 20 minutes driving. Smell of burning. Coolant temp sensor reads 230F.",
        "expected_keywords": ["coolant", "overheat", "thermostat", "radiator", "fan"],
        "expected_priority": "high",
    },
    {
        "id":        "TC005",
        "task_type": "long_context",
        "complaint": "Vehicle shows intermittent electrical faults. Multiple systems affected: ABS, traction control, and infotainment randomly reboot. Started after heavy rain.",
        "expected_keywords": ["electrical", "ground", "water", "short", "module"],
        "expected_priority": "medium",
    },
]

# ============================================
# PROMPTS PER TASK TYPE
# ============================================
PROMPTS = {
    "triage": {
        "system": "You are an automotive triage agent. Classify the complaint quickly and accurately. Return JSON only.",
        "user":   lambda c: f"""
Complaint: "{c}"
Return JSON:
{{
  "priority": "high|medium|low",
  "complaint_type": "mechanical|electrical|software|cosmetic|unknown",
  "agents_needed": ["vision_agent", "log_agent", "reasoning_agent"],
  "reason": "one sentence explanation",
  "confidence": 0.0-1.0
}}"""
    },
    "reasoning": {
        "system": "You are a senior automotive diagnostic engineer. Analyze the complaint and determine root cause.",
        "user":   lambda c: f"""
Complaint: "{c}"
Provide:
1. Most likely root cause
2. Supporting evidence
3. Recommended action
4. Confidence level (High/Medium/Low)
Be specific and technical."""
    },
    "long_context": {
        "system": "You are an automotive systems specialist. Analyze complex multi-system failures thoroughly.",
        "user":   lambda c: f"""
Complaint: "{c}"
Provide a thorough analysis covering:
1. Primary fault identification
2. System interaction analysis (how systems affect each other)
3. Environmental factors
4. Diagnostic sequence (step by step)
5. Root cause with confidence score"""
    },
}

# ============================================
# SCORING FUNCTIONS
# ============================================

def score_keyword_coverage(response: str, expected_keywords: list) -> float:
    """What % of expected keywords appear in the response?"""
    response_lower = response.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in response_lower)
    return round(hits / len(expected_keywords), 2) if expected_keywords else 0.0


def score_response_length(response: str, task_type: str) -> float:
    """
    Score based on appropriate response length for task type.
    Triage should be concise, reasoning should be detailed.
    """
    word_count = len(response.split())
    if task_type == "triage":
        # Ideal: 30-100 words (JSON response)
        if 20 <= word_count <= 120:   return 1.0
        if word_count < 20:           return 0.4
        return max(0.4, 1.0 - (word_count - 120) / 200)
    else:
        # Ideal: 100-400 words
        if 80 <= word_count <= 450:   return 1.0
        if word_count < 80:           return word_count / 80
        return max(0.5, 1.0 - (word_count - 450) / 500)


def score_json_validity(response: str, task_type: str) -> float:
    """For triage tasks, check if response is valid JSON."""
    if task_type != "triage":
        return 1.0  # Not applicable
    try:
        clean = response.strip().replace("```json", "").replace("```", "").strip()
        parsed = json.loads(clean)
        # Check required fields
        required = ["priority", "complaint_type", "agents_needed", "reason"]
        has_all = all(k in parsed for k in required)
        return 1.0 if has_all else 0.6
    except json.JSONDecodeError:
        return 0.0


def score_consistency(responses: list) -> float:
    """
    Run same input 3x — how consistent are the outputs?
    Measures variance in response length as a proxy.
    """
    if len(responses) < 2:
        return 1.0
    lengths = [len(r.split()) for r in responses]
    mean = statistics.mean(lengths)
    if mean == 0:
        return 0.0
    stdev = statistics.stdev(lengths) if len(lengths) > 1 else 0
    cv = stdev / mean  # Coefficient of variation
    return round(max(0.0, 1.0 - cv), 2)


def compute_cost(response: str, prompt: str, model_key: str) -> float:
    """Estimate cost in USD based on token count approximation."""
    total_words  = len(response.split()) + len(prompt.split())
    approx_tokens = total_words * 1.3
    cost_per_1k   = MODEL_COSTS.get(model_key, 0.005)
    return round((approx_tokens / 1000) * cost_per_1k, 6)


# ============================================
# BENCHMARK RUNNER
# ============================================

def run_single_benchmark(model_key: str, model, test_case: dict, runs: int = 3) -> dict:
    """Run a test case N times on a model and collect metrics."""
    task_type = test_case["task_type"]
    prompt    = PROMPTS[task_type]

    messages = [
        SystemMessage(content=prompt["system"]),
        HumanMessage(content=prompt["user"](test_case["complaint"])),
    ]

    latencies  = []
    responses  = []
    costs      = []

    for _ in range(runs):
        try:
            start    = time.time()
            response = model.invoke(messages)
            elapsed  = round(time.time() - start, 2)

            latencies.append(elapsed)
            responses.append(response.content)
            costs.append(compute_cost(
                response.content,
                prompt["user"](test_case["complaint"]),
                model_key
            ))
        except Exception as e:
            latencies.append(99.0)
            responses.append(f"ERROR: {str(e)}")
            costs.append(0.0)

    # Pick best response (longest valid one)
    best_response = max(responses, key=lambda r: len(r) if "ERROR" not in r else 0)

    # Scores
    keyword_score  = score_keyword_coverage(best_response, test_case["expected_keywords"])
    length_score   = score_response_length(best_response, task_type)
    json_score     = score_json_validity(best_response, task_type)
    consistency    = score_consistency(responses)

    # Weighted overall quality score (0-10)
    quality = round((
        keyword_score  * 0.40 +
        length_score   * 0.20 +
        json_score     * 0.20 +
        consistency    * 0.20
    ) * 10, 1)

    return {
        "model":            model_key,
        "test_id":          test_case["id"],
        "task_type":        task_type,
        "avg_latency":      round(statistics.mean(latencies), 2),
        "min_latency":      round(min(latencies), 2),
        "avg_cost_usd":     round(statistics.mean(costs), 6),
        "keyword_score":    keyword_score,
        "length_score":     length_score,
        "json_score":       json_score,
        "consistency":      consistency,
        "quality_score":    quality,
        "best_response":    best_response[:300] + "..." if len(best_response) > 300 else best_response,
        "error":            any("ERROR" in r for r in responses),
    }


def run_full_benchmark(runs_per_test: int = 2) -> list:
    """Run all test cases across all models."""
    all_results = []
    total = len(MODELS) * len(TEST_CASES)

    console.print(Panel(
        f"[bold yellow]Running {total} benchmark combinations[/bold yellow]\n"
        f"{len(MODELS)} models × {len(TEST_CASES)} test cases × {runs_per_test} runs each\n"
        f"[dim]This proves WHY each agent uses a specific model[/dim]",
        title="🧪 LLM Benchmark Suite",
        border_style="yellow"
    ))

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task("Benchmarking...", total=total)

        for model_key, model in MODELS.items():
            for tc in TEST_CASES:
                progress.update(task, description=f"Testing [cyan]{model_key}[/cyan] on {tc['id']}...")
                result = run_single_benchmark(model_key, model, tc, runs=runs_per_test)
                all_results.append(result)
                progress.advance(task)

    return all_results


# ============================================
# RESULTS DISPLAY
# ============================================

def display_results(results: list):
    """Print benchmark results as rich tables."""

    # ── Per task type summary ──
    task_types = list(set(r["task_type"] for r in results))

    for task in task_types:
        task_results = [r for r in results if r["task_type"] == task]

        table = Table(
            title=f"📊 Task: {task.upper().replace('_',' ')}",
            show_header=True,
            header_style="bold cyan",
            border_style="dim"
        )
        table.add_column("Model",        style="white",  width=20)
        table.add_column("Quality",      style="green",  width=10)
        table.add_column("Latency (avg)",style="yellow", width=14)
        table.add_column("Cost/run",     style="magenta",width=12)
        table.add_column("Keywords",     style="cyan",   width=10)
        table.add_column("Consistency",  style="blue",   width=12)
        table.add_column("Verdict",      style="bold",   width=14)

        # Average across test cases for this task type
        model_summaries = {}
        for r in task_results:
            m = r["model"]
            if m not in model_summaries:
                model_summaries[m] = []
            model_summaries[m].append(r)

        ranked = []
        for model_key, runs in model_summaries.items():
            avg_quality  = round(statistics.mean(r["quality_score"] for r in runs), 1)
            avg_latency  = round(statistics.mean(r["avg_latency"]    for r in runs), 2)
            avg_cost     = round(statistics.mean(r["avg_cost_usd"]   for r in runs), 6)
            avg_keywords = round(statistics.mean(r["keyword_score"]  for r in runs), 2)
            avg_consist  = round(statistics.mean(r["consistency"]    for r in runs), 2)
            ranked.append((model_key, avg_quality, avg_latency, avg_cost, avg_keywords, avg_consist))

        ranked.sort(key=lambda x: x[1], reverse=True)

        for i, (model, quality, latency, cost, keywords, consist) in enumerate(ranked):
            verdict = "✅ BEST" if i == 0 else ("⚠️  OK" if i == 1 else "❌ SKIP")
            q_color = "green" if quality >= 7 else ("yellow" if quality >= 5 else "red")
            table.add_row(
                model,
                f"[{q_color}]{quality}/10[/{q_color}]",
                f"{latency}s",
                f"${cost:.5f}",
                f"{int(keywords*100)}%",
                f"{int(consist*100)}%",
                verdict
            )

        console.print(table)
        console.print()

    # ── Overall winner per task ──
    console.print(Panel(
        _build_routing_recommendation(results),
        title="[bold green]🏆 Recommended LLM Routing Table[/bold green]",
        border_style="green"
    ))


def _build_routing_recommendation(results: list) -> str:
    """Generate the optimal routing table based on benchmark data."""
    task_winners = {}
    task_types = list(set(r["task_type"] for r in results))

    for task in task_types:
        task_results = [r for r in results if r["task_type"] == task]
        model_scores = {}

        for r in task_results:
            m = r["model"]
            if m not in model_scores:
                model_scores[m] = []
            # Score formula: quality matters most, penalize high cost and latency
            normalized_cost    = min(r["avg_cost_usd"] * 1000, 1.0)
            normalized_latency = min(r["avg_latency"] / 10.0, 1.0)
            composite = (r["quality_score"] / 10) - (normalized_cost * 0.2) - (normalized_latency * 0.1)
            model_scores[m].append(composite)

        winner = max(model_scores, key=lambda m: statistics.mean(model_scores[m]))
        task_winners[task] = winner

    lines = ["Based on benchmark data:\n"]
    for task, winner in task_winners.items():
        lines.append(f"  {task:<20} → [bold cyan]{winner}[/bold cyan]")

    lines.append("\n[dim]Update src/llm_manager.py ROUTING_TABLE with these results.[/dim]")
    return "\n".join(lines)


def save_results(results: list, path: str = "benchmark_results.json"):
    """Save full results to JSON for the frontend dashboard."""
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"\n[dim]Full results saved to {path}[/dim]")


# ============================================
# MAIN
# ============================================
if __name__ == "__main__":
    console.print("\n[bold]Starting benchmark...[/bold]")
    console.print("[dim]Tip: Set runs_per_test=1 for a quick run, 3 for accurate results[/dim]\n")

    results = run_full_benchmark(runs_per_test=1)  # Set to 2-3 for more accuracy
    display_results(results)
    save_results(results)

    console.print("\n[bold green]✅ Benchmark complete![/bold green]")
    console.print("Next step: Update [cyan]src/llm_manager.py[/cyan] ROUTING_TABLE with the winners above.")