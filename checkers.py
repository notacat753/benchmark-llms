"""Deterministic mechanical checkers returning 'correct', 'incorrect', or 'illegible'."""

import re

CORRECT = "correct"
INCORRECT = "incorrect"
ILLEGIBLE = "illegible"


def check_binary_response(llm_response, ground_truth_boolean):

    if not llm_response or not isinstance(llm_response, str):
        return ILLEGIBLE

    tokens = {
        match.lower()
        for match in re.findall(r"\b(yes|no)\b", llm_response, re.IGNORECASE)
    }

    if tokens == {"yes"}:
        pred = True
    elif tokens == {"no"}:
        pred = False
    else:
        return ILLEGIBLE

    return CORRECT if pred == ground_truth_boolean else INCORRECT


def check_3sat_certificate(llm_response, clauses):

    if not llm_response or not isinstance(llm_response, str):
        return ILLEGIBLE

    # Regex to find patterns like "x1=True", "x1 = false", "x2=1", "x3=0"
    matches = re.findall(
        r"\bx(\d+)\s*=\s*(true|false|1|0)\b", llm_response, re.IGNORECASE
    )
    if not matches:
        return ILLEGIBLE

    assignments = {}
    for var_str, val_str in matches:
        var_id = int(var_str)
        val = val_str.lower() in ("true", "1")
        # Conflicting assignments for the same variable make the certificate ambiguous
        if var_id in assignments and assignments[var_id] != val:
            return ILLEGIBLE
        assignments[var_id] = val

    required_vars = {abs(literal) for clause in clauses for literal in clause}
    if not required_vars.issubset(assignments.keys()):
        return ILLEGIBLE

    # Mechanical Check: Evaluate the CNF formula
    for clause in clauses:
        clause_is_true = any(
            assignments[abs(literal)] == (literal > 0) for literal in clause
        )
        if not clause_is_true:
            return INCORRECT

    return CORRECT
