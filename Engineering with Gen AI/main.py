import json
import os
import re
import time
from pathlib import Path
from typing import Literal
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

ConflictType = Literal[
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]


class ConflictAnalysis(BaseModel):
    conflicting_claim: str = Field(
        description="The main claim on which Paper A and Paper B disagree."
    )
    conflict_type: ConflictType = Field(
        description=(
            "One of: contradictory_results, methodological_disagreement, "
            "replication_failure, definition_scope_mismatch, "
            "effect_size_disagreement, outdated_information."
        )
    )
    explanation: str = Field(
        description="Two to four sentences explaining the disagreement."
    )


def count_sentences(text: str) -> int:
    """Approximate sentence count for checking the 2-to-4-sentence constraint."""
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return len(parts)


ZERO_SHOT_SYSTEM = (
    "You are a scientific conflict analysis assistant. Given text from Paper A and "
    "Paper B addressing the same research question, identify their core disagreement. "
    "Respond strictly in valid JSON with keys: conflicting_claim, conflict_type, "
    "and explanation (2 to 4 sentences). Choose conflict_type only from: "
    "contradictory_results, methodological_disagreement, replication_failure, "
    "definition_scope_mismatch, effect_size_disagreement, outdated_information."
)

STRUCTURED_COMPARISON_SYSTEM = (
    "You are a careful scientific conflict evaluator. Compare Paper A and Paper B "
    "by examining: (1) the shared research question, (2) Paper A's central claim "
    "and conditions, (3) Paper B's central claim and conditions, and (4) why "
    "the two positions clash or diverge. Select the single most accurate "
    "conflict_type from the allowed categories and write an explanation of "
    "strictly 2 to 4 sentences. Return valid JSON matching the schema."
)

FEW_SHOT_WORKED_EXAMPLE_SYSTEM = (
    "You are an expert scientific conflict evaluator. Follow the worked example below "
    "to see how to identify the conflicting claim, pick the exact conflict_type, "
    "and write a 2-to-4-sentence explanation.\n\n"
    "--- WORKED EXAMPLE ---\n"
    "Paper A (2018): Study on Method X on Benchmark Y\n"
    "Text A: Method X achieves 92.4% accuracy on Benchmark Y, outperforming existing "
    "baselines.\n"
    "Paper B (2021): Re-evaluation of Method X on Benchmark Y\n"
    "Text B: When re-evaluated under fairer hyperparameter tuning and stronger baselines "
    "on Benchmark Y, Method X shows no statistically significant gain over baseline models.\n"
    "JSON Output:\n"
    "{\n"
    '  "conflicting_claim": "Method X outperforms baseline methods on Benchmark Y.",\n'
    '  "conflict_type": "replication_failure",\n'
    '  "explanation": "Paper A reports that Method X beats existing baselines on Benchmark Y, '
    "whereas Paper B finds no meaningful improvement when testing against stronger baselines "
    "and tuned setups. Because Paper B cannot reproduce the claimed advantage under comparable "
    'evaluation standards, this reflects a replication failure."\n'
    "--- END WORKED EXAMPLE ---\n\n"
    "Now analyze the target pair and return valid JSON with conflicting_claim, "
    "conflict_type, and a 2-to-4-sentence explanation."
)


def format_papers_block(pair: dict) -> str:
    return (
        f"Pair ID: {pair['pair_id']}\n\n"
        f"=== PAPER A ({pair['paper_a']['year']}): {pair['paper_a']['title']} ===\n"
        f"{pair['text_a']}\n\n"
        f"=== PAPER B ({pair['paper_b']['year']}): {pair['paper_b']['title']} ===\n"
        f"{pair['text_b']}\n\n"
    )


def build_user_prompt(pair: dict, strategy: str) -> str:
    papers_block = format_papers_block(pair)
    if strategy == "zero_shot":
        return (
            f"{papers_block}"
            "Identify the conflict between Paper A and Paper B. "
            "Return JSON with conflicting_claim, conflict_type, and a 2-4 sentence explanation."
        )
    elif strategy == "structured_comparison":
        return (
            f"{papers_block}"
            "Perform a structured comparison of Paper A's claim and evidence against "
            "Paper B's claim and evidence (noting any differences in assumptions, data, "
            "proofs, or scope). Then output JSON with conflicting_claim, conflict_type, "
            "and a 2-4 sentence explanation."
        )
    elif strategy == "few_shot_worked_example":
        return (
            f"{papers_block}"
            "Using the worked example style, identify the conflict between Paper A and "
            "Paper B. Output JSON with conflicting_claim, conflict_type, and a "
            "2-4 sentence explanation."
        )
    else:
        raise ValueError(f"Unsupported prompting strategy: {strategy}")


def run_all_strategies(
    pairs_path: str = "data/pairs_input.json",
    output_path: str = "outputs/prompt_results.json",
    model: str = "gemini-3.5-flash-lite",
) -> None:
    client = genai.Client()  # Reads GEMINI_API_KEY from environment
    pairs = json.loads(Path(pairs_path).read_text(encoding="utf-8"))

    strategies = [
        ("zero_shot", ZERO_SHOT_SYSTEM),
        ("structured_comparison", STRUCTURED_COMPARISON_SYSTEM),
        ("few_shot_worked_example", FEW_SHOT_WORKED_EXAMPLE_SYSTEM),
    ]

    fallback_models = [model, "gemini-3.8-flash", "gemini-4-hydrogen"]
    results = []

    for pair in pairs:
        for strategy_name, system_prompt in strategies:
            print(f"Running {pair['pair_id']} [{strategy_name}]...")
            user_prompt = build_user_prompt(pair, strategy_name)

            response = None
            for candidate_model in fallback_models:
                for attempt in range(3):
                    try:
                        response = client.models.generate_content(
                            model=candidate_model,
                            contents=user_prompt,
                            config=types.GenerateContentConfig(
                                system_instruction=system_prompt,
                                temperature=0.0,
                                response_mime_type="application/json",
                                response_schema=ConflictAnalysis,
                            ),
                        )
                        break
                    except errors.ServerError:
                        if attempt < 2:
                            time.sleep(2 * (attempt + 1))
                        else:
                            response = None
                if response is not None:
                    break

            if response is None:
                raise RuntimeError(
                    f"All model attempts failed for {pair['pair_id']} [{strategy_name}]"
                )

            parsed = json.loads(response.text)
            sentence_count = count_sentences(parsed.get("explanation", ""))

            results.append(
                {
                    "pair_id": pair["pair_id"],
                    "strategy": strategy_name,
                    "explanation_sentence_count": sentence_count,
                    "within_2_to_4_sentences": 2 <= sentence_count <= 4,
                    "output": parsed,
                }
            )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} results (3 pairs x 3 strategies) to {out_file}")


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    run_all_strategies("data/pairs_input.json", "outputs/prompt_results.json")