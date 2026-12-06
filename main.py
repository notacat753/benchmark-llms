"""Main benchmark harness supporting both question bank and adaptive staircase modes."""

import argparse
from datetime import datetime, timezone
import json
import os

import benchmark
import question_bank

DEFAULT_MODELS = ["llama3.1:8b", "gemma4:31b"]
REMOTE_PREFIXES = ("gpt-", "o1", "o3", "o4", "chatgpt-")


def resolve_model_spec(model_entry):

    if model_entry.startswith("openai:"):
        return model_entry.split(":", 1)[1], False
    if model_entry.startswith("ollama:"):
        return model_entry.split(":", 1)[1], True
    if model_entry.lower().startswith(REMOTE_PREFIXES):
        return model_entry, False
    return model_entry, True


def run_bank_harness(
    models,
    bank_file="question_bank.json",
    tiers=(1, 2, 3),
    questions_per_level=10,
    repeats=1,
    system_prompt=None,
    seed=42,
    verbose=False,
    output_file=None,
):
    """Run all `models` against a shared JSON question bank and print collated tallies."""
    if os.path.exists(bank_file):
        print(f"Loading existing question bank from {bank_file}...")
        bank = question_bank.load_question_bank(bank_file)
    else:
        print(f"No {bank_file} found; generating a default bank (seed={seed})...")
        bank = question_bank.build_question_bank(
            output_file=bank_file,
            questions_per_level=questions_per_level,
            tiers=tiers,
            seed=seed,
        )

    results = []
    for raw_model in models:
        model_name, is_local = resolve_model_spec(raw_model)
        print(f"\n--- Evaluating {model_name} ({'local' if is_local else 'OpenAI'}) ---")
        summary = benchmark.evaluate_question_bank(
            model=model_name,
            bank=bank,
            tiers=tiers,
            repeats=repeats,
            local_model=is_local,
            system_prompt=system_prompt,
            warmup=True,
            verbose=verbose,
        )
        results.append(summary)

    _print_bank_collation(results)

    collated = {
        "mode": "bank",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "bank_file": bank_file,
        "bank_metadata": bank.get("metadata", {}),
        "tiers": list(tiers),
        "repeats": repeats,
        "system_prompt": system_prompt,
        "results": results,
    }
    if output_file:
        with open(output_file, "w", encoding="utf-8") as fh:
            json.dump(collated, fh, indent=2)
        print(f"\nSaved collated question-bank results to {output_file}")

    return collated


def _print_bank_collation(results):
    """Print side-by-side per-complexity, per-tier, and overall tallies across models."""
    print("\n" + "=" * 110)
    print("QUESTION BANK BENCHMARK SUMMARY")
    print("=" * 110)
    print(
        f"{'Model':<18} | {'Slice':<22} | {'Correct':>7} | {'Incorrect':>9} | "
        f"{'Illegible':>9} | {'Accuracy':>9} | {'Warmup':>8} | {'Avg Time':>9}"
    )
    print("-" * 110)
    for res in results:
        warmup_str = f"{res['warmup_time_sec']:.2f}s" if res["local_model"] else "-"
        first_row = True
        levels = res.get("per_level", [])
        multi_level_tiers = {
            t
            for t in res["per_tier"]
            if sum(1 for lv in levels if lv["tier"] == t) > 1
        }
        for tier, t_stats in sorted(res["per_tier"].items()):
            tier_levels = [lv for lv in levels if lv["tier"] == tier]
            if tier in multi_level_tiers:
                for lv in tier_levels:
                    w_col = warmup_str if first_row else ""
                    slice_str = f"T{tier}: {lv['label']}"
                    print(
                        f"{res['model']:<18} | {slice_str:<22} | {lv['correct']:>7} | "
                        f"{lv['incorrect']:>9} | {lv['illegible']:>9} | "
                        f"{lv['accuracy_pct']:>8.1f}% | {w_col:>8} | "
                        f"{lv['avg_time_sec']:>8.2f}s"
                    )
                    first_row = False
            w_col = warmup_str if first_row else ""
            t_label = (
                f"Tier {tier} (subtotal)"
                if tier in multi_level_tiers
                else f"T{tier}: {tier_levels[0]['label']}"
            )
            print(
                f"{res['model']:<18} | {t_label:<22} | {t_stats['correct']:>7} | "
                f"{t_stats['incorrect']:>9} | {t_stats['illegible']:>9} | "
                f"{t_stats['accuracy_pct']:>8.1f}% | {w_col:>8} | "
                f"{t_stats['avg_time_sec']:>8.2f}s"
            )
            first_row = False
        c, inc, ill = res["tally"]
        print(
            f"{res['model']:<18} | {'ALL':<22} | {c:>7} | {inc:>9} | {ill:>9} | "
            f"{res['accuracy_pct']:>8.1f}% | {'':>8} | {res['avg_time_sec']:>8.2f}s"
        )
        print("-" * 110)


def _merge_staircase_runs(existing_runs, new_run):
    merged = list(existing_runs)
    for idx, run in enumerate(merged):
        if run["model"] == new_run["model"] and run["tier"] == new_run["tier"]:
            merged[idx] = new_run
            return merged
    merged.append(new_run)
    return merged


def run_staircase_harness(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    models,
    tiers=(1, 2, 3),
    questions_per_step=40,
    min_correct_pct=75.0,
    start_complexity=None,
    step_size=None,
    max_complexity=None,
    target_ratio=4.26,
    system_prompt=None,
    seed=42,
    verbose=False,
    binary_search=False,
    early_stop=False,
    merge=False,
    output_file=None,
):
    """Run adaptive max-difficulty search across all `models` and `tiers`."""
    all_runs = []
    merged_tiers = set(tiers)

    if merge and output_file and os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as fh:
            existing = json.load(fh)
        all_runs = list(existing.get("runs", []))
        merged_tiers.update(existing.get("tiers", []))
        print(
            f"Merge mode: loaded {len(all_runs)} existing run(s) from {output_file}."
        )

    for raw_model in models:
        model_name, is_local = resolve_model_spec(raw_model)
        print(f"\n=== Staircase Benchmark: {model_name} ({'local' if is_local else 'OpenAI'}) ===")
        warmup_time = benchmark.warmup_ollama_model(model_name) if is_local else 0.0

        for idx, tier in enumerate(tiers):
            summary = benchmark.find_max_difficulty(
                model=model_name,
                tier=tier,
                questions_per_step=questions_per_step,
                min_correct_pct=min_correct_pct,
                local_model=is_local,
                system_prompt=system_prompt,
                start_complexity=start_complexity,
                step_size=step_size,
                max_complexity=max_complexity,
                target_ratio=target_ratio,
                seed=seed,
                warmup=False,  # Already warmed once per model above
                verbose=verbose,
                binary_search=binary_search,
                early_stop=early_stop,
            )
            if idx == 0:
                summary["warmup_time_sec"] = round(warmup_time, 4)
            benchmark.print_staircase_table(summary)
            all_runs = _merge_staircase_runs(all_runs, summary)

            # Save checkpoint after each finished tier so partial runs are never lost
            if output_file:
                checkpoint = {
                    "mode": "staircase",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "tiers": sorted(merged_tiers),
                    "questions_per_step": questions_per_step,
                    "min_correct_pct": min_correct_pct,
                    "search_strategy": "binary" if binary_search else "linear",
                    "early_stop": early_stop,
                    "target_ratio": target_ratio,
                    "system_prompt": system_prompt,
                    "seed": seed,
                    "runs": all_runs,
                }
                with open(output_file, "w", encoding="utf-8") as fh:
                    json.dump(checkpoint, fh, indent=2)

    _print_staircase_collation(all_runs, min_correct_pct)

    collated = {
        "mode": "staircase",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tiers": sorted(merged_tiers),
        "questions_per_step": questions_per_step,
        "min_correct_pct": min_correct_pct,
        "search_strategy": "binary" if binary_search else "linear",
        "early_stop": early_stop,
        "target_ratio": target_ratio,
        "system_prompt": system_prompt,
        "seed": seed,
        "runs": all_runs,
    }
    if output_file:
        with open(output_file, "w", encoding="utf-8") as fh:
            json.dump(collated, fh, indent=2)
        print(f"\nSaved collated staircase results to {output_file}")

    return collated


def _print_staircase_collation(all_runs, min_correct_pct):
    """Print a final cross-model comparison of max passing difficulty per tier."""
    print("\n" + "=" * 98)
    print(f"STAIRCASE MAX-DIFFICULTY SUMMARY (Threshold >= {min_correct_pct:.1f}%)")
    print("=" * 98)
    print(
        f"{'Model':<20} | {'Tier & Task':<22} | {'Max Passing':<16} | "
        f"{'Steps Run':>9} | {'Warmup':>8} | {'Overall Avg':>11}"
    )
    print("-" * 98)
    for run in all_runs:
        param = run["complexity_param"]
        max_val = run["max_passing_complexity"]
        max_str = f"{param}={max_val}" if max_val is not None else "None"
        levels = run["levels"]
        mean_t = (
            sum(lvl["avg_time_sec"] for lvl in levels) / len(levels) if levels else 0.0
        )
        w_str = f"{run['warmup_time_sec']:.2f}s" if run["local_model"] else "-"
        tier_label = f"T{run['tier']} ({run['task_type']})"
        print(
            f"{run['model']:<20} | {tier_label:<22} | {max_str:<16} | "
            f"{len(levels):>9} | {w_str:>8} | {mean_t:>10.2f}s"
        )
    print("=" * 98)


def main():
    parser = argparse.ArgumentParser(
        description="CS 6041 LLM Computation Benchmark Harness."
    )
    parser.add_argument(
        "--staircase",
        action="store_true",
        help="Run adaptive max-difficulty ramp instead of fixed question-bank evaluation",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help=(
            f"Models to test (default: {' '.join(DEFAULT_MODELS)}; "
            "pass gpt-4o-mini to include OpenAI)"
        ),
    )
    parser.add_argument(
        "--tiers",
        type=int,
        nargs="+",
        choices=[1, 2, 3],
        default=[1, 2, 3],
        help="Which tiers to evaluate (default: 1 2 3)",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="Optional system prompt passed to query_llm (default: None)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for question generation (default: 42)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional JSON file path to save collated tallies and raw responses",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print each individual question verdict and raw response",
    )

    # Question-bank mode options
    bank_group = parser.add_argument_group("Question-Bank Mode Options (default)")
    bank_group.add_argument(
        "-b",
        "--bank-file",
        default="question_bank.json",
        help="Question bank JSON path to load, or create if missing (default: question_bank.json)",
    )
    bank_group.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Times to ask each bank question per model (default: 1)",
    )

    # Staircase mode options
    stair_group = parser.add_argument_group("Staircase Mode Options (--staircase)")
    stair_group.add_argument(
        "-m",
        "--questions",
        type=int,
        default=40,
        help="Questions per difficulty step in staircase mode (default: 40)",
    )
    stair_group.add_argument(
        "-n",
        "--threshold",
        type=float,
        default=75.0,
        help="Minimum correctness %% to advance difficulty (default: 75.0)",
    )
    stair_group.add_argument(
        "--start",
        type=int,
        default=None,
        help="Override starting complexity (best used with a single --tiers value)",
    )
    stair_group.add_argument(
        "--step",
        type=int,
        default=None,
        help="Override complexity increment step",
    )
    stair_group.add_argument(
        "--max-complexity",
        type=int,
        default=None,
        help="Override upper complexity cap",
    )
    stair_group.add_argument(
        "--ratio",
        type=float,
        default=4.26,
        help="Clause-to-variable ratio for Tier 3 3SAT (default: 4.26)",
    )
    stair_group.add_argument(
        "--binary-search",
        action="store_true",
        help="Use exponential doubling + binary search instead of linear steps",
    )
    stair_group.add_argument(
        "--early-stop",
        action="store_true",
        help="Abort a step early once passing min_correct_pct is mathematically impossible",
    )
    stair_group.add_argument(
        "--merge",
        action="store_true",
        help="Update matching (model, tier) in existing -o JSON instead of overwriting",
    )

    args = parser.parse_args()

    if args.staircase:
        run_staircase_harness(
            models=args.models,
            tiers=args.tiers,
            questions_per_step=args.questions,
            min_correct_pct=args.threshold,
            start_complexity=args.start,
            step_size=args.step,
            max_complexity=args.max_complexity,
            target_ratio=args.ratio,
            system_prompt=args.system_prompt,
            seed=args.seed,
            verbose=args.verbose,
            binary_search=args.binary_search,
            early_stop=args.early_stop,
            merge=args.merge,
            output_file=args.output,
        )
    else:
        run_bank_harness(
            models=args.models,
            bank_file=args.bank_file,
            tiers=args.tiers,
            questions_per_level=args.questions,
            repeats=args.repeats,
            system_prompt=args.system_prompt,
            seed=args.seed,
            verbose=args.verbose,
            output_file=args.output,
        )


if __name__ == "__main__":
    main()
