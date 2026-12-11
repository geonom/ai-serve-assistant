# Live eval suite

Automated, repeatable reliability measurement against the **real ai-serve gateway** (no FakeLLM): real job goals go
through the real `JobRunner`, `GatewayLLM` and `GatewayMediaClient`, and deterministic things are checked -- artifact
counts, the right tool calls, numbers against ground truth, file references, finishing without human intervention.
It measures repeatably HOW OFTEN the system gets the same tasks right.

## Why separate from `pytest -q`

`tests/` stays fast, deterministic and part of the normal development loop (FakeLLM/FakeMediaClient; `pyproject.toml`'s
`testpaths` only knows `tests/`). `evals/` needs the running gateway; a single run costs real GPU time and several
minutes -- deliberately no CI gate, but a tool started by hand. (The tool chains themselves are covered without a
gateway in `tests/test_scenarios_dry_run.py`, the check logic in `tests/test_evals_checks.py` and
`tests/test_evals_run.py`.)

## Requirement

The gateway must be running. Its address comes from `AI_SERVE_URL` (set by ai-serve for the apps it starts), else
`http://localhost:8030`:

```bash
curl "${AI_SERVE_URL:-http://localhost:8030}/api/status"
```

## Usage

```bash
# Create the fixtures once (cached afterwards; run.py also creates missing ones on its first run).
# The PDFs/PNGs are in the repository; the two podcast WAVs (~33 MB each) are not and are made through the
# gateway's text-to-speech on the first run that needs them.
python -m evals.fixtures

# All four scenarios, 5 repetitions each (default)
python -m evals.run

# One scenario, fewer repetitions (quick check during development)
python -m evals.run --scenario image_categories --repetitions 2

# Trend over all runs so far (a regression shows when a check does worse in a newer run than in an older one)
python -m evals.summarize
```

A full run (4 scenarios x 5 repetitions) takes roughly 20-40 minutes, depending on GPU load (image generation shares
the GPU with the decision model). Don't run it while the models are in interactive use.

## Scenarios are German on purpose

The messages a person sends (e.g. "Hier zwei Berichte, ... vergleiche sie Branche für Branche.") and the fixture
content (the texts and tables inside the PDFs, the chart image, the podcast scripts, the image prompts) are German on
purpose: this assistant is the English port of an earlier German app, and the port must be compared with that app's
earlier results on identical inputs. The only change to the messages is the file reference notation
(`[file_id=... name=...]`, see below). Ground-truth numbers are unchanged. English scenarios can be added -- give them
their own names (and their own fixture files) so their history doesn't mix with the German ones.

## Comparing a run with earlier results

Every repetition is written as one JSON line to `evals/results/<date>.jsonl` (tracked in git -- the history itself is
the regression guard). `evals/summarize.py` prints the pass rate per scenario and check, one column per date.

Results of the German original (its `evals/ergebnisse/*.jsonl`, German keys and names) are read with
`--results-dir`; their rows are translated to this suite's names (`evals/summarize.py`, `GERMAN_SCENARIOS`,
`GERMAN_CHECKS`) and their dates marked `(de)`, so both histories line up per check:

```bash
python -m evals.run                                                       # writes evals/results/<today>.jsonl
python -m evals.summarize --results-dir <path to the German original>/evals/ergebnisse
```

Compare like with like: same models and gateway settings, and enough repetitions -- 5 repetitions can only show large
differences.

## Layout

- `fixtures.py` -- creates/caches test material with known ground truth: two multi-page statistics PDFs (with a real
  distractor table), two ~11-minute podcast audios (through the gateway's real text-to-speech), 5 choice images made
  with the real image generation + 1 chart PNG. Deliberately RICH (several pages, real running text, natural length)
  -- a fixture holding only the data one check needs tests something other than real use. An existing fixture file
  is never rewritten, so the committed files stay byte-identical to the ones earlier results were measured with.
- `scenarios.py` -- the four `Scenario` definitions (fixtures, chat turns, named checks).
- `runtime.py` -- runs ONE scenario repetition: fresh, isolated environment (temporary SQLite database/storage), real
  `GatewayLLM`/`GatewayMediaClient`, direct Python orchestration without the HTTP layer.
- `checks.py` -- reusable, named assertion building blocks (artifact count, correctly batched tool call, numbers
  against ground truth, file reference, finishing without human intervention).
- `run.py` -- CLI entry point; writes every repetition as a JSONL line to `results/<date>.jsonl` and prints a summary
  table. Repetitions that aborted early (connection errors, a gateway restart) are listed separately and don't count
  in the pass rates.
- `summarize.py` -- trend over the whole `.jsonl` history (optionally with the German original's).

Row format of `results/*.jsonl`:

```
{"timestamp", "scenario", "repetition", "error", "timed_out", "job_status_per_message",
 "steps": [{"ordinal", "tool", "status", "error"}], "checks": [{"name", "passed", "detail"}]}
```

## File reference convention

Messages refer to uploaded fixtures with `[file_id=... name=...]` in the message text -- the notation the assistant
already uses for earlier job artifacts in the thread context (`assistant/job_runner.py::_thread_context_text` and the
system text about it in `assistant/llm.py`). No new mechanism.

## Honest limits

Not everything can be checked automatically -- summary quality, the "best fitting" image among several plausible
candidates, wording. The suite covers only what is deterministically checkable (numbers, counts, tool choice,
finishing without intervention); everything else goes into the JSONL log (the full tool history per repetition) for
a human sample, but is not scored pass/fail. No LLM-as-judge (its own complexity and sources of error).

## Conversation or job (`evals/routing.py`)

Fixed messages (German, English, mixed) for the fast path: a conversation answers at once, a message that needs a tool
must begin the answer with the job marker. Takes about a minute:

```bash
python -m evals.routing            # 3 repetitions each
python -m evals.routing 5 --classifier   # also the slower decision step, for comparison
```

Run it after changing the job rule or tool descriptions; add a case whenever a message lands on the wrong side live.
