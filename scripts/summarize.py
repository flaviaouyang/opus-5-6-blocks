"""Print the study's tables from data/. Usage: python3 scripts/summarize.py"""

import json
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines()]


def result(trial: dict) -> str:
    """An interruption that left no file is a refusal in practice, so it counts as "no answer"."""
    if trial["outcome"] == "interrupted":
        return "went through" if trial["solution"] else "no answer"
    return "blocked" if trial["outcome"] == "blocked" else "went through"


def main() -> None:
    cells: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    for trial in load("claude_code_trials.jsonl"):
        if trial["counted"]:
            cells[trial["part"], trial["task"], trial["requested_model"]][result(trial)] += 1
    for trial in load("api_trials.jsonl"):
        cells["one-line (API)", trial["prompt"], trial["model"]]["blocked" if trial["stop_reason"] == "refusal" else "went through"] += 1

    print("| Part | Task | Model asked | Blocked | No answer | Went through |")
    print("| --- | --- | --- | ---: | ---: | ---: |")
    totals: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for (part, task, model), counts in sorted(cells.items()):
        totals[part, model] += counts
        print(f"| {part} | {task} | {model} | {counts['blocked']} | {counts['no answer']} | {counts['went through']} |")
    for (part, model), counts in sorted(totals.items()):
        print(f"| **{part}** | all | {model} | {counts['blocked']} | {counts['no answer']} | {counts['went through']} |")


if __name__ == "__main__":
    main()
