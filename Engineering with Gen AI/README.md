# Scientific Literature Conflict Detection — Prompt Evaluation

This project evaluates three prompting strategies (`zero_shot`, `structured_comparison`, and `few_shot_worked_example`) for identifying scientific disagreements across three pairs of machine learning research papers using the Gemini API (`gemini-3.5-flash-lite`) and structured JSON output.

## Project Structure

- `main.py` — Runs all three prompting strategies across every paper pair in `data/pairs_input.json`, enforces a structured JSON schema (`conflicting_claim`, `conflict_type`, `explanation`), checks the 2–4 sentence explanation length constraint, includes retry and fallback handling for transient server errors, and writes results to `outputs/prompt_results.json`.
- `data/pairs_input.json` — Input dataset containing titles, publication years, and abstracts for all three research paper pairs.
- `gold_pair_1.json` — Gold reference for `tarun-prakash-pair1` (Kingma & Ba, 2015 vs. Reddi et al., 2018; `contradictory_results`).
- `gold_pair_2.json` — Gold reference for `tarun-prakash-pair2` (Zhang et al., 2017 vs. Arpit et al., 2017; `definition_scope_mismatch`).
- `gold_pair_3.json` — Gold reference for `tarun-prakash-pair3` (Kaplan et al., 2020 vs. Hoffmann et al., 2022; `outdated_information`).
- `outputs/prompt_results.json` — Generated outputs across all 9 runs (3 pairs × 3 prompting strategies), including sentence counts and `within_2_to_4_sentences` flags.
- `conflict_evaluation_report.html` — Ready-to-export report summarizing the 9-run evaluation table, strategy comparison, failure analysis, abstract-only discussion, prompts used, and AI usage disclosure.

## Setup

1. Activate your Python virtual environment in PyCharm or your terminal.
2. Install the required dependencies:

```bash
pip install --upgrade google-genai pydantic
```

3. Obtain a Gemini API key from Google AI Studio and export it as `GEMINI_API_KEY` (do not hardcode your API key inside `main.py`).

## Running the Script

Run `main.py` from the project root to regenerate `outputs/prompt_results.json`:

```bash
GEMINI_API_KEY="your_gemini_api_key_here" python main.py
```

## Evaluation Summary

- **Schema & Length Compliance:** 9/9 runs returned valid JSON and met the 2–4 sentence constraint (`within_2_to_4_sentences: true`).
- **Conflict Type Match:** 3/9 exact matches (`3/3` on Pair 1; `0/6` on Pairs 2 and 3, where the model defaulted to `contradictory_results`).
- **Explanation Quality:** `structured_comparison` achieved the highest average explanation score (`4.17 / 5`), compared to `3.50 / 5` for both `zero_shot` and `few_shot_worked_example`.
