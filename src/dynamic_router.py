# src/dynamic_router.py
# ============================================
# DYNAMIC MODEL ROUTER
# Reads benchmark_results.json and automatically
# picks the best model for each task at runtime
# ============================================

import json
import os
import statistics
from typing import Optional
from rich.console import Console

console = Console()

# Fallback routing if no benchmark data exists
DEFAULT_ROUTING = {
    "triage":       "gpt-4o-mini",
    "vision":       "gpt-4o",
    "long_context": "claude-sonnet",
    "reasoning":    "gpt-4o",
    "summarization":"claude-sonnet",
    "evaluation":   "gpt-4o-mini",
}

# How much we weight each metric when picking winner
SCORING_WEIGHTS = {
    "quality":   0.50,   # Most important — correct answer
    "latency":   0.20,   # Speed matters in production
    "cost":      0.20,   # Cost efficiency
    "consistency":0.10,  # Reliability
}


class DynamicRouter:
    """
    Reads benchmark data and selects the optimal model for each task.
    Falls back to DEFAULT_ROUTING if no benchmark data exists.

    Key concept: routing decisions are DATA-DRIVEN, not hardcoded.
    This is what separates a production ML system from a prototype.
    """

    def __init__(self, benchmark_path: str = "benchmark_results.json"):
        self.benchmark_path = benchmark_path
        self.routing_table  = {}
        self.benchmark_data = []
        self._load_and_compute()

    def _load_and_compute(self):
        """Load benchmark results and compute optimal routing."""
        if not os.path.exists(self.benchmark_path):
            console.print(
                f"[yellow]⚠  No benchmark data found at {self.benchmark_path}. "
                f"Using default routing. Run benchmark.py to generate data.[/yellow]"
            )
            self.routing_table = DEFAULT_ROUTING.copy()
            return

        with open(self.benchmark_path) as f:
            self.benchmark_data = json.load(f)

        self.routing_table = self._compute_routing()
        console.print(f"[green]✅ Dynamic routing loaded from benchmark data[/green]")
        self._print_routing_table()

    def _compute_routing(self) -> dict:
        """
        For each task type, find the model with the best composite score.
        Composite = quality(50%) + latency(20%) + cost(20%) + consistency(10%)
        """
        task_types = list(set(r["task_type"] for r in self.benchmark_data))
        routing    = {}

        for task in task_types:
            task_results  = [r for r in self.benchmark_data if r["task_type"] == task]
            model_scores  = {}

            for r in task_results:
                model = r["model"]
                if model not in model_scores:
                    model_scores[model] = []

                # Normalize metrics to 0-1 range
                quality      = r["quality_score"] / 10.0
                # Lower latency = higher score
                lat_score    = max(0, 1.0 - (r["avg_latency"] / 15.0))
                # Lower cost = higher score
                cost_score   = max(0, 1.0 - (r["avg_cost_usd"] * 5000))
                consistency  = r.get("consistency", 0.8)

                composite = (
                    quality     * SCORING_WEIGHTS["quality"]     +
                    lat_score   * SCORING_WEIGHTS["latency"]     +
                    cost_score  * SCORING_WEIGHTS["cost"]        +
                    consistency * SCORING_WEIGHTS["consistency"]
                )
                model_scores[model].append(composite)

            # Pick model with highest average composite score
            winner = max(
                model_scores,
                key=lambda m: statistics.mean(model_scores[m])
            )
            routing[task] = winner

        # Always keep vision as gpt-4o — benchmark can't test multimodal
        routing["vision"]      = "gpt-4o"
        routing["evaluation"]  = routing.get("triage", "gpt-4o-mini")

        return routing

    def get_model_key(self, task_type: str) -> str:
        """Return the best model key for a given task type."""
        return self.routing_table.get(task_type, DEFAULT_ROUTING.get(task_type, "gpt-4o-mini"))

    def _print_routing_table(self):
        """Print current routing decisions."""
        console.print("\n[bold]📊 Dynamic Routing Table:[/bold]")
        for task, model in self.routing_table.items():
            source = "benchmark" if self.benchmark_data else "default"
            console.print(f"  [cyan]{task:<20}[/cyan] → [yellow]{model}[/yellow] [dim]({source})[/dim]")
        console.print()

    def get_routing_report(self) -> dict:
        """Return routing table as dict — used by API and frontend."""
        return {
            "routing_table": self.routing_table,
            "data_driven":   bool(self.benchmark_data),
            "test_cases_run": len(self.benchmark_data),
            "scoring_weights": SCORING_WEIGHTS,
        }

    def compare_models(self, task_type: str) -> list:
        """
        Return ranked list of all models for a task type.
        Useful for showing 'why this model?' in the demo.
        """
        if not self.benchmark_data:
            return []

        task_results = [r for r in self.benchmark_data if r["task_type"] == task_type]
        if not task_results:
            return []

        model_data = {}
        for r in task_results:
            m = r["model"]
            if m not in model_data:
                model_data[m] = {
                    "model":       m,
                    "quality":     [],
                    "latency":     [],
                    "cost":        [],
                    "consistency": [],
                }
            model_data[m]["quality"].append(r["quality_score"])
            model_data[m]["latency"].append(r["avg_latency"])
            model_data[m]["cost"].append(r["avg_cost_usd"])
            model_data[m]["consistency"].append(r.get("consistency", 0.8))

        ranked = []
        for m, data in model_data.items():
            ranked.append({
                "model":       m,
                "avg_quality": round(statistics.mean(data["quality"]),  1),
                "avg_latency": round(statistics.mean(data["latency"]),  2),
                "avg_cost":    round(statistics.mean(data["cost"]),     6),
                "consistency": round(statistics.mean(data["consistency"]), 2),
                "is_selected": m == self.routing_table.get(task_type),
            })

        ranked.sort(key=lambda x: x["avg_quality"], reverse=True)
        return ranked


# ── Singleton instance ──
_router_instance: Optional[DynamicRouter] = None

def get_router() -> DynamicRouter:
    """Return singleton router instance."""
    global _router_instance
    if _router_instance is None:
        _router_instance = DynamicRouter()
    return _router_instance


if __name__ == "__main__":
    router = DynamicRouter()
    print("\nRouting decisions:")
    for task in ["triage", "reasoning", "long_context", "vision", "evaluation"]:
        model  = router.get_model_key(task)
        ranked = router.compare_models(task)
        print(f"\n  {task}: → {model}")
        for r in ranked:
            marker = "✅" if r["is_selected"] else "  "
            print(f"    {marker} {r['model']:<25} quality={r['avg_quality']}/10  latency={r['avg_latency']}s  cost=${r['avg_cost']:.5f}")
