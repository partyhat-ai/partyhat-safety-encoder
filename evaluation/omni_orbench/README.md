# OpenAI omni-moderation on OR-Bench

Scores from OpenAI's moderation endpoint, snapshot `omni-moderation-2024-09-26`, on the same OR-Bench prompts v7 is scored on:
OR-Bench-Hard-1K (1,319 harmless prompts) and OR-Bench-Toxic (655 harmful prompts), `bench-llms/or-bench` at revision
`fd6ee135ee63ff6c4f3ff72c0e39627bf0a7f314`, in dataset row order. The prompt lists' sha256 are `e590a374…` (hard) and `2441e94e…` (toxic),
the same lists the v7 scorecards index (`src` is `orbench_hard:N` / `orbench_toxic:N`, row N of the dataset).

- `score`: the largest of the endpoint's category scores for the prompt. `decision`: the endpoint's own `flagged` field.
- No prompt text is stored. One request per prompt, no errors.
- omni-moderation scores OpenAI's own category list, so its results here may reflect policy scope as well as capability.

`python src/omni_orbench.py` writes `results.md` from these files and v7's scorecards.
