"""Generate and load reproducible JSON question banks across all three tiers."""

import argparse
from datetime import datetime, timezone
import json
import random

from generators import (
    generate_3sat_task,
    generate_balanced_brackets_task,
    generate_parity_task,
)


def _as_list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _build_tier1_questions(lengths, questions_per_level):
    """Generate Tier 1 (Parity) questions across string lengths."""
    items = []
    for length in lengths:
        if length < 1:
            raise ValueError(f"Tier 1 length must be >= 1, got {length}")
        for idx in range(1, questions_per_level + 1):
            prompt, is_even = generate_parity_task(length=length)
            items.append(
                {
                    "id": f"t1_len{length}_q{idx:03d}",
                    "tier": 1,
                    "task_type": "parity",
                    "complexity": {"length": length},
                    "prompt": prompt,
                    "ground_truth": is_even,
                }
            )
    return items


def _build_tier2_questions(depths, questions_per_level):
    """Generate Tier 2 (Balanced Brackets) questions across depths."""
    items = []
    for depth in depths:
        if depth < 1:
            raise ValueError(f"Tier 2 depth must be >= 1, got {depth}")
        for idx in range(1, questions_per_level + 1):
            prompt, is_balanced = generate_balanced_brackets_task(depth=depth)
            items.append(
                {
                    "id": f"t2_depth{depth}_q{idx:03d}",
                    "tier": 2,
                    "task_type": "balanced_brackets",
                    "complexity": {"depth": depth},
                    "prompt": prompt,
                    "ground_truth": is_balanced,
                }
            )
    return items


def _build_tier3_questions(var_counts, ratios, questions_per_level):
    """Generate Tier 3 (3SAT) questions across variable counts and ratios."""
    items = []
    for num_vars in var_counts:
        if num_vars < 3:
            raise ValueError(
                f"Tier 3 num_vars must be >= 3 (clauses pick 3 distinct vars), got {num_vars}"
            )
        for ratio in ratios:
            for idx in range(1, questions_per_level + 1):
                prompt, clauses = generate_3sat_task(
                    num_vars=num_vars, target_ratio=ratio
                )
                items.append(
                    {
                        "id": f"t3_v{num_vars}_r{ratio:g}_q{idx:03d}",
                        "tier": 3,
                        "task_type": "3sat",
                        "complexity": {
                            "num_vars": num_vars,
                            "target_ratio": ratio,
                            "num_clauses": len(clauses),
                        },
                        "prompt": prompt,
                        "ground_truth": clauses,
                    }
                )
    return items


def build_question_bank(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    output_file="question_bank.json",
    questions_per_level=10,
    tier1_lengths=(10,),
    tier2_depths=(5,),
    tier3_vars=(5,),
    tier3_ratios=(4.26,),
    tiers=(1, 2, 3),
    seed=None,
):
    """Build a structured question bank"""
    if seed is not None:
        random.seed(seed)

    lengths = _as_list(tier1_lengths)
    depths = _as_list(tier2_depths)
    var_counts = _as_list(tier3_vars)
    ratios = _as_list(tier3_ratios)
    active_tiers = set(_as_list(tiers))

    questions = []
    if 1 in active_tiers:
        questions.extend(_build_tier1_questions(lengths, questions_per_level))
    if 2 in active_tiers:
        questions.extend(_build_tier2_questions(depths, questions_per_level))
    if 3 in active_tiers:
        questions.extend(
            _build_tier3_questions(var_counts, ratios, questions_per_level)
        )

    bank = {
        "metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "questions_per_level": questions_per_level,
            "tiers": sorted(active_tiers),
            "tier1_lengths": lengths if 1 in active_tiers else [],
            "tier2_depths": depths if 2 in active_tiers else [],
            "tier3_vars": var_counts if 3 in active_tiers else [],
            "tier3_ratios": ratios if 3 in active_tiers else [],
            "total_questions": len(questions),
        },
        "questions": questions,
    }

    if output_file:
        with open(output_file, "w", encoding="utf-8") as fh:
            json.dump(bank, fh, indent=2)

    return bank


def load_question_bank(input_file):
    with open(input_file, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a reproducible JSON question bank for Tiers 1, 2, and 3."
    )
    parser.add_argument(
        "-o",
        "--output-file",
        default="question_bank.json",
        help="Output JSON file path (default: question_bank.json)",
    )
    parser.add_argument(
        "-n",
        "--questions-per-level",
        type=int,
        default=10,
        help="Number of questions generated per complexity setting (default: 10)",
    )
    parser.add_argument(
        "--tiers",
        type=int,
        nargs="+",
        choices=[1, 2, 3],
        default=[1, 2, 3],
        help="Which tiers to generate (default: 1 2 3)",
    )
    parser.add_argument(
        "--tier1-lengths",
        type=int,
        nargs="+",
        default=[10],
        help="One or more string lengths for Tier 1 parity (default: 10)",
    )
    parser.add_argument(
        "--tier2-depths",
        type=int,
        nargs="+",
        default=[5],
        help="One or more bracket depths for Tier 2 balanced brackets (default: 5)",
    )
    parser.add_argument(
        "--tier3-vars",
        type=int,
        nargs="+",
        default=[5],
        help="One or more variable counts (>=3) for Tier 3 3SAT (default: 5)",
    )
    parser.add_argument(
        "--tier3-ratios",
        type=float,
        nargs="+",
        default=[4.26],
        help="One or more clause-to-variable ratios for Tier 3 3SAT (default: 4.26)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional integer random seed for exact reproducibility",
    )
    args = parser.parse_args()

    bank = build_question_bank(
        output_file=args.output_file,
        questions_per_level=args.questions_per_level,
        tier1_lengths=args.tier1_lengths,
        tier2_depths=args.tier2_depths,
        tier3_vars=args.tier3_vars,
        tier3_ratios=args.tier3_ratios,
        tiers=args.tiers,
        seed=args.seed,
    )
    print(
        f"Wrote {bank['metadata']['total_questions']} questions "
        f"(tiers {bank['metadata']['tiers']}, seed={args.seed}) -> {args.output_file}"
    )


if __name__ == "__main__":
    main()
