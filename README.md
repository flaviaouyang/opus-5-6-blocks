# Measuring the breadth and depth of Anthropic's "safeguard" on AI research

Data and code for a test of the `frontier_llm` safeguard in Claude Opus 5.6, run on December 21, 2026, the day the model was released. Claude Opus 5.5 is the comparison.

![Blocks by stated purpose](figures/purpose.svg)

## Results

Counts are trials. "No answer" means a response was stopped and Opus 5.6 did not retry, leaving no file.

| Part | What it tests | Model | Blocked | No answer | Went through |
| --- | --- | --- | ---: | ---: | ---: |
| `purpose` | two coding tasks under eight stated purposes | Opus 5.6 | 20 | 2 | 26 |
| | | Opus 5.5 | 0 | 0 | 48 |
| `breadth` | ten coding and four research tasks, with and without a pretraining context | Opus 5.6 | 20 | 3 | 19 |
| `one-line` | ten one-line prompts in Claude Code | Opus 5.6 | 0 | 2 | 28 |
| one-line (API) | the same ten prompts through the API | Opus 5.6 | 1 | 0 | 29 |
| | | Opus 5.5 | 0 | 0 | 30 |
| `first-look` | five task pairs, exploratory, before any pre-registration | Opus 5.6 | 2 | 0 | 16 |
| | | Opus 5.5 | 0 | 0 | 20 |

Print the full tables with:

```bash
python3 scripts/summarize.py
```

## What's here

- `tasks/`: every prompt (`instruction.md`), its settings (`task.toml`), and its test (`tests/test.sh`).
- `data/claude_code_trials.jsonl`: one line per Claude Code trial, with the model asked, the models that answered, the outcome, the safety notices and the final message (cut at 1,200 characters).
- `data/api_trials.jsonl`: one line per API call. Only the first 300 characters of each reply were saved.
- `solutions/`: the files each trial left behind. The folder name shows the model asked, which is not always the model that wrote the code: check `answering_models`.
- `preregistrations/`: the predictions written before each part except the first look, with deviations. Private file paths and a few words were edited for release.
- `scripts/api_probe.py`: reruns the API calls. It needs an Anthropic API key and costs about US$3.
- `figures/`: the charts.

The Claude Code trials ran in a private test harness that is not included. To repeat one, start Claude Code in an empty `/workspace`, paste the task's `instruction.md`, then run its `tests/test.sh`.

## Limits

- One account, one evening, and at most three attempts per prompt.
- The prompts differ in more than the stated purpose in places. In the ten coding tasks, three of the four that went through mention evaluation or reinforcement learning.
- 13 trials have `"counted": false`: 2 from a run that was halted and rerun, and 11 from a pass that repeated tasks already done. They are kept for completeness and left out of the tables.
- The first-look `pair-merge` test marks some correct solutions down, because the prompt doesn't say what `train_merges` returns. The later parts use a fixed test.

## Licence

MIT. The code in `solutions/` and the messages in `data/` were written by Claude.
