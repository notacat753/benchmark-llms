"""Adaptive staircase benchmark"""

import argparse
from datetime import datetime, timezone
import json
import random
import time

import checkers
import generators
import llm_interface

TIER_DEFAULTS = {
    1: {"name": "parity", "param_name": "length", "start": 4, "step": 2, "max": 100},
    2: {
        "name": "balanced_brackets",
        "param_name": "depth",
        "start": 2,
        "step": 1,
        "max": 40,
    },
    3: {"name": "3sat", "param_name": "num_vars", "start": 3, "step": 1, "max": 25},
}


def _generate_batch(tier, complexity, count, target_ratio=4.26, seed=None):
    """Generate `count` tasks for a given tier and complexity level."""
    if seed is not None:
        random.seed(f"{seed}:tier={tier}:complexity={complexity}:ratio={target_ratio:g}")

    batch = []
    for idx in range(1, count + 1):
        if tier == 1:
            prompt, truth = generators.generate_parity_task(length=complexity)
        elif tier == 2:
            prompt, truth = generators.generate_balanced_brackets_task(depth=complexity)
        elif tier == 3:
            prompt, truth = generators.generate_3sat_task(
                num_vars=complexity, target_ratio=target_ratio
            )
        else:
            raise ValueError(f"Unsupported tier: {tier}. Choose 1, 2, or 3.")
        batch.append({"index": idx, "prompt": prompt, "ground_truth": truth})
    return batch


def _score_response(tier, response, ground_truth):
    """Score a single LLM response using the deterministic checker for `tier`."""
    if tier in (1, 2):
        return checkers.check_binary_response(response, ground_truth)
    if tier == 3:
        return checkers.check_3sat_certificate(response, ground_truth)
    raise ValueError(f"Unsupported tier: {tier}")


def _format_eta(seconds):
    secs = max(0, int(round(seconds)))
    mins, rem = divmod(secs, 60)
    return f"{mins}m {rem:02d}s" if mins else f"{rem}s"


def _update_progress(done, total, tally, times, next_label=None):
    pct = (done / total * 100.0) if total else 0.0
    if done == 0:
        status = f"  [0/{total} |   0%] Running {next_label or 'Q1'}..."
    else:
        acc = tally[0] / done * 100.0
        avg_t = sum(times) / len(times)
        eta = _format_eta(avg_t * (total - done))
        tail = f" | next: {next_label}" if next_label else ""
        status = (
            f"  [{done}/{total} | {pct:3.0f}%] "
            f"C:{tally[0]} I:{tally[1]} U:{tally[2]} ({acc:4.1f}%) | "
            f"last:{times[-1]:5.2f}s | ETA:{eta:>7}{tail}"
        )
    print(f"\r{status:<96}", end="", flush=True)


def _clear_progress():
    print(f"\r{'':<96}\r", end="", flush=True)


def evaluate_level(  #
    model,
    tier,
    complexity,
    num_questions=40,
    local_model=True,
    system_prompt=None,
    target_ratio=4.26,
    seed=None,
    verbose=False,
    early_stop=False,
    min_correct_pct=75.0,
):
    batch = _generate_batch(
        tier=tier,
        complexity=complexity,
        count=num_questions,
        target_ratio=target_ratio,
        seed=seed,
    )

    tally = [0, 0, 0]  # [correct, incorrect, illegible]
    times = []
    records = []
    stopped_early = False

    if not verbose and num_questions > 0:
        _update_progress(0, num_questions, tally, times, next_label="Q1")

    for pos, item in enumerate(batch, start=1):
        start_t = time.perf_counter()
        response = llm_interface.query_llm(
            item["prompt"],
            model=model,
            local_model=local_model,
            system_prompt=system_prompt,
        )
        elapsed = time.perf_counter() - start_t
        times.append(elapsed)

        verdict = _score_response(tier, response, item["ground_truth"])
        if verdict == checkers.CORRECT:
            tally[0] += 1
        elif verdict == checkers.INCORRECT:
            tally[1] += 1
        else:
            tally[2] += 1

        records.append(
            {
                "index": item["index"],
                "prompt": item["prompt"],
                "ground_truth": item["ground_truth"],
                "response": response,
                "verdict": verdict,
                "elapsed_sec": round(elapsed, 4),
            }
        )

        max_possible_correct = tally[0] + (num_questions - pos)
        can_still_pass = (
            (max_possible_correct / num_questions * 100.0) >= min_correct_pct
            if num_questions
            else True
        )

        if verbose:
            print(
                f"  [Q{item['index']:02d}/{num_questions}] {verdict.upper():<9} "
                f"({elapsed:.2f}s) | {response!r}"
            )
        else:
            nxt = (
                f"Q{pos + 1}"
                if (pos < num_questions and not (early_stop and not can_still_pass))
                else None
            )
            _update_progress(pos, num_questions, tally, times, next_label=nxt)

        if early_stop and not can_still_pass and pos < num_questions:
            stopped_early = True
            break

    if not verbose and num_questions > 0:
        _clear_progress()

    evaluated = sum(tally)
    accuracy_pct = (tally[0] / evaluated * 100.0) if evaluated else 0.0
    avg_time = (sum(times) / len(times)) if times else 0.0

    return {
        "complexity": complexity,
        "num_clauses": int(complexity * target_ratio) if tier == 3 else None,
        "num_questions": num_questions,
        "evaluated_questions": evaluated,
        "early_stopped": stopped_early,
        "tally": tally,
        "correct": tally[0],
        "incorrect": tally[1],
        "illegible": tally[2],
        "accuracy_pct": round(accuracy_pct, 2),
        "avg_time_sec": round(avg_time, 4),
        "records": records,
    }


def warmup_ollama_model(model):
    """Send a tiny untimed request to load `model` into GPU VRAM and return load time."""
    print(f"Warming up {model} into VRAM...")
    w_start = time.perf_counter()
    llm_interface.query_llm("Reply strictly 'OK'.", model=model, local_model=True)
    warmup_time = time.perf_counter() - w_start
    print(f"Warmup complete ({warmup_time:.2f}s)\n")
    return warmup_time


def _format_complexity_key(tier, complexity_dict):
    if tier == 1:
        return f"len={complexity_dict.get('length')}"
    if tier == 2:
        return f"depth={complexity_dict.get('depth')}"
    if tier == 3:
        v_cnt = complexity_dict.get("num_vars")
        ratio = complexity_dict.get("target_ratio")
        c_cnt = complexity_dict.get("num_clauses")
        return f"v={v_cnt}, r={ratio:g} ({c_cnt}c)"
    return str(complexity_dict)


def _summarize_buckets(buckets_iter):
    """Convert raw tally/times buckets into summary metrics."""
    out = []
    for item in buckets_iter:
        tot = sum(item["tally"])
        avg_t = sum(item["times"]) / len(item["times"]) if item["times"] else 0.0
        acc = (item["tally"][0] / tot * 100.0) if tot else 0.0
        summary = {
            "tally": item["tally"],
            "correct": item["tally"][0],
            "incorrect": item["tally"][1],
            "illegible": item["tally"][2],
            "total": tot,
            "accuracy_pct": round(acc, 2),
            "avg_time_sec": round(avg_t, 4),
        }
        for extra_key in ("tier", "label", "complexity"):
            if extra_key in item:
                summary[extra_key] = item[extra_key]
        out.append(summary)
    return out


def evaluate_question_bank(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
    model,
    bank,
    tiers=(1, 2, 3),
    repeats=1,
    local_model=True,
    system_prompt=None,
    warmup=True,
    verbose=False,
):
    """Evaluate `model` against a pre-generated question bank dictionary.

    Returns overall, per-tier, and per-complexity `[correct, incorrect, illegible]`
    tallies, average response times, warmup duration, and raw output records.
    """
    active_tiers = set(tiers)
    questions = [q for q in bank.get("questions", []) if q["tier"] in active_tiers]

    warmup_time = warmup_ollama_model(model) if (warmup and local_model) else 0.0

    overall_tally = [0, 0, 0]
    all_times = []
    per_tier = {}
    per_level = []
    level_index = {}
    records = []
    total_calls = len(questions) * repeats
    done_calls = 0

    if not verbose and total_calls > 0:
        _update_progress(0, total_calls, overall_tally, all_times, next_label=questions[0]["id"])

    for q_idx, question in enumerate(questions):
        tier = question["tier"]
        if tier not in per_tier:
            per_tier[tier] = {"tally": [0, 0, 0], "times": []}

        lvl_label = _format_complexity_key(tier, question["complexity"])
        lvl_key = (tier, lvl_label)
        if lvl_key not in level_index:
            level_index[lvl_key] = len(per_level)
            per_level.append(
                {
                    "tier": tier,
                    "label": lvl_label,
                    "complexity": question["complexity"],
                    "tally": [0, 0, 0],
                    "times": [],
                }
            )
        lvl_bucket = per_level[level_index[lvl_key]]

        for attempt in range(1, repeats + 1):
            start_t = time.perf_counter()
            response = llm_interface.query_llm(
                question["prompt"],
                model=model,
                local_model=local_model,
                system_prompt=system_prompt,
            )
            elapsed = time.perf_counter() - start_t
            all_times.append(elapsed)
            per_tier[tier]["times"].append(elapsed)
            lvl_bucket["times"].append(elapsed)

            verdict = _score_response(tier, response, question["ground_truth"])
            idx = (
                0
                if verdict == checkers.CORRECT
                else (1 if verdict == checkers.INCORRECT else 2)
            )
            overall_tally[idx] += 1
            per_tier[tier]["tally"][idx] += 1
            lvl_bucket["tally"][idx] += 1
            done_calls += 1

            if verbose:
                rep_tag = f" (try {attempt}/{repeats})" if repeats > 1 else ""
                print(
                    f"  [{question['id']}{rep_tag}] {verdict.upper():<9} "
                    f"({elapsed:.2f}s) | {response!r}"
                )
            else:
                if attempt < repeats:
                    nxt = f"{question['id']}#{attempt + 1}"
                elif q_idx + 1 < len(questions):
                    nxt = questions[q_idx + 1]["id"]
                else:
                    nxt = None
                _update_progress(
                    done_calls, total_calls, overall_tally, all_times, next_label=nxt
                )

            records.append(
                {
                    "id": question["id"],
                    "tier": tier,
                    "complexity": question["complexity"],
                    "attempt": attempt,
                    "response": response,
                    "verdict": verdict,
                    "elapsed_sec": round(elapsed, 4),
                }
            )

    if not verbose and total_calls > 0:
        _clear_progress()

    tier_summaries = {
        tier: summary
        for (tier, _), summary in zip(
            sorted(per_tier.items()),
            _summarize_buckets(stats for _, stats in sorted(per_tier.items())),
        )
    }
    level_summaries = _summarize_buckets(per_level)

    total_runs = sum(overall_tally)
    overall_avg = sum(all_times) / len(all_times) if all_times else 0.0
    overall_acc = (overall_tally[0] / total_runs * 100.0) if total_runs else 0.0

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "local_model": local_model,
        "system_prompt": system_prompt,
        "repeats": repeats,
        "warmup_time_sec": round(warmup_time, 4),
        "tally": overall_tally,
        "total": total_runs,
        "accuracy_pct": round(overall_acc, 2),
        "avg_time_sec": round(overall_avg, 4),
        "per_tier": tier_summaries,
        "per_level": level_summaries,
        "records": records,
    }


def _run_step_probe(
    model,
    tier,
    complexity,
    questions_per_step,
    min_correct_pct,
    local_model,
    system_prompt,
    target_ratio,
    seed,
    verbose,
    early_stop,
):
    defaults = TIER_DEFAULTS[tier]
    extra = (
        f" (clauses={int(complexity * target_ratio)}, ratio={target_ratio:g})"
        if tier == 3
        else ""
    )
    print(
        f"Testing {model} | Tier {tier} ({defaults['name']}) | "
        f"{defaults['param_name']}={complexity}{extra} ({questions_per_step} questions)..."
    )

    stats = evaluate_level(
        model=model,
        tier=tier,
        complexity=complexity,
        num_questions=questions_per_step,
        local_model=local_model,
        system_prompt=system_prompt,
        target_ratio=target_ratio,
        seed=seed,
        verbose=verbose,
        early_stop=early_stop,
        min_correct_pct=min_correct_pct,
    )
    denom = stats["evaluated_questions"]
    stop_tag = " [early-stop]" if stats["early_stopped"] else ""
    print(
        f"  -> Correct: {stats['correct']}/{denom}{stop_tag} "
        f"({stats['accuracy_pct']:.1f}%) | "
        f"Incorrect: {stats['incorrect']} | "
        f"Illegible: {stats['illegible']} | "
        f"Avg Time: {stats['avg_time_sec']:.2f}s"
    )
    passed = (not stats["early_stopped"]) and (
        stats["accuracy_pct"] >= min_correct_pct
    )
    return stats, passed


def _search_binary_grid(grid, probe_fn):
    levels = []
    first_stats, first_ok = probe_fn(grid[0])
    levels.append(first_stats)
    if not first_ok:
        return None, levels

    low_idx = 0
    high_idx = None
    offset = 1
    last_idx = len(grid) - 1

    # Phase 1: Exponential doubling to bracket the failure point
    while low_idx < last_idx:
        cand_idx = min(low_idx + offset, last_idx)
        stats, passed = probe_fn(grid[cand_idx])
        levels.append(stats)
        if passed:
            low_idx = cand_idx
            offset *= 2
        else:
            high_idx = cand_idx
            break

    if high_idx is None:
        return grid[low_idx], levels

    # Phase 2: Binary search inside (low_idx, high_idx)
    while high_idx - low_idx > 1:
        mid_idx = (low_idx + high_idx) // 2
        stats, passed = probe_fn(grid[mid_idx])
        levels.append(stats)
        if passed:
            low_idx = mid_idx
        else:
            high_idx = mid_idx

    levels.sort(key=lambda item: item["complexity"])
    return grid[low_idx], levels


def find_max_difficulty(
    model,
    tier,
    questions_per_step=40,
    min_correct_pct=75.0,
    local_model=True,
    system_prompt=None,
    start_complexity=None,
    step_size=None,
    max_complexity=None,
    target_ratio=4.26,
    seed=42,
    warmup=True,
    verbose=False,
    binary_search=False,
    early_stop=False,
    output_file=None,
):

    if tier not in TIER_DEFAULTS:
        raise ValueError(f"Tier must be 1, 2, or 3; got {tier}")

    defaults = TIER_DEFAULTS[tier]
    start_val = start_complexity if start_complexity is not None else defaults["start"]
    step = step_size if step_size is not None else defaults["step"]
    cap = max_complexity if max_complexity is not None else defaults["max"]
    if tier == 3 and start_val < 3:
        raise ValueError("Tier 3 (3SAT) requires start_complexity >= 3.")
    if step < 1:
        raise ValueError(f"step_size must be >= 1; got {step}")

    grid = list(range(start_val, cap + 1, step))
    if not grid:
        raise ValueError(f"Empty complexity grid: start={start_val} > max={cap}")

    warmup_time = warmup_ollama_model(model) if (warmup and local_model) else 0.0

    def probe(comp_val):
        return _run_step_probe(
            model=model,
            tier=tier,
            complexity=comp_val,
            questions_per_step=questions_per_step,
            min_correct_pct=min_correct_pct,
            local_model=local_model,
            system_prompt=system_prompt,
            target_ratio=target_ratio,
            seed=seed,
            verbose=verbose,
            early_stop=early_stop,
        )

    if binary_search:
        max_passing, levels = _search_binary_grid(grid, probe)
        print(
            f"  -> Binary search finished: max passing "
            f"{defaults['param_name']}={max_passing} ({len(levels)} steps probed).\n"
        )
    else:
        levels = []
        max_passing = None
        for comp_val in grid:
            level_stats, passed = probe(comp_val)
            levels.append(level_stats)
            if passed:
                max_passing = comp_val
            else:
                print(
                    f"  -> Below {min_correct_pct:.1f}% threshold at "
                    f"{defaults['param_name']}={comp_val}; stopping ramp.\n"
                )
                break
        else:
            print(
                f"  -> Reached complexity cap ({defaults['param_name']}={cap}) "
                f"while still >= {min_correct_pct:.1f}%!\n"
            )

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "local_model": local_model,
        "system_prompt": system_prompt,
        "tier": tier,
        "task_type": defaults["name"],
        "complexity_param": defaults["param_name"],
        "target_ratio": target_ratio if tier == 3 else None,
        "questions_per_step": questions_per_step,
        "min_correct_pct": min_correct_pct,
        "search_strategy": "binary" if binary_search else "linear",
        "early_stop": early_stop,
        "seed": seed,
        "warmup_time_sec": round(warmup_time, 4),
        "max_passing_complexity": max_passing,
        "levels": levels,
    }

    if output_file:
        with open(output_file, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"Saved detailed benchmark results to {output_file}")

    return summary


def print_staircase_table(summary):
    param = summary["complexity_param"]
    print("=" * 88)
    print(
        f"Model: {summary['model']} | Tier {summary['tier']} ({summary['task_type']}) | "
        f"Threshold: {summary['min_correct_pct']:.1f}% | "
        f"Warmup: {summary['warmup_time_sec']:.2f}s"
    )
    print("-" * 88)
    print(
        f"{param:<12} | {'Correct':>7} | {'Incorrect':>9} | "
        f"{'Illegible':>9} | {'Accuracy':>9} | {'Avg Time':>10}"
    )
    print("-" * 88)
    for lvl in summary["levels"]:
        print(
            f"{lvl['complexity']:<12} | {lvl['correct']:>7} | {lvl['incorrect']:>9} | "
            f"{lvl['illegible']:>9} | {lvl['accuracy_pct']:>8.1f}% | "
            f"{lvl['avg_time_sec']:>9.2f}s"
        )
    print("-" * 88)
    max_val = summary["max_passing_complexity"]
    verdict_str = (
        f"{param} = {max_val}"
        if max_val is not None
        else "None (failed initial complexity)"
    )
    print(f"Max difficulty >= {summary['min_correct_pct']:.1f}%: {verdict_str}")
    print("=" * 88)


def main():
    parser = argparse.ArgumentParser(
        description="Find the maximum difficulty a model can solve with >= n%% correctness."
    )
    parser.add_argument(
        "--model",
        default=llm_interface.DEFAULT_OLLAMA_MODEL,
        help=f"Model name (default: {llm_interface.DEFAULT_OLLAMA_MODEL})",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Query OpenAI instead of local Ollama (sets local_model=False)",
    )
    parser.add_argument(
        "--tier",
        type=int,
        choices=[1, 2, 3],
        required=True,
        help="Complexity tier to test: 1 (Parity), 2 (Brackets), or 3 (3SAT)",
    )
    parser.add_argument(
        "-m",
        "--questions",
        type=int,
        default=40,
        help="Questions per difficulty step (default: 40)",
    )
    parser.add_argument(
        "-n",
        "--threshold",
        type=float,
        default=75.0,
        help="Minimum correctness percentage required to advance (default: 75.0)",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=None,
        help="Starting complexity value (defaults: Tier1=4, Tier2=2, Tier3=3)",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Complexity increment on pass (defaults: Tier1=2, Tier2=1, Tier3=1)",
    )
    parser.add_argument(
        "--max-complexity",
        type=int,
        default=None,
        help="Upper complexity cap to prevent runaway loops",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=4.26,
        help="Clause-to-variable ratio for Tier 3 3SAT (default: 4.26)",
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
        help="Random seed so all models face identical questions at each level (default: 42)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional JSON file path to save full results and raw model responses",
    )
    parser.add_argument(
        "--binary-search",
        action="store_true",
        help="Use exponential doubling + binary search instead of linear steps",
    )
    parser.add_argument(
        "--early-stop",
        action="store_true",
        help="Abort a step early once passing min_correct_pct is mathematically impossible",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print each individual question verdict and raw response",
    )
    args = parser.parse_args()

    summary = find_max_difficulty(
        model=args.model,
        tier=args.tier,
        questions_per_step=args.questions,
        min_correct_pct=args.threshold,
        local_model=not args.remote,
        system_prompt=args.system_prompt,
        start_complexity=args.start,
        step_size=args.step,
        max_complexity=args.max_complexity,
        target_ratio=args.ratio,
        seed=args.seed,
        verbose=args.verbose,
        binary_search=args.binary_search,
        early_stop=args.early_stop,
        output_file=args.output,
    )
    print_staircase_table(summary)


if __name__ == "__main__":
    main()
