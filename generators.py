import random


# TIER 1: REGULAR LANGUAGES
def generate_parity_task(length):
    """Generates a binary string and asks if it has an even number of 1s."""
    string = ''.join(random.choice(['0', '1']) for _ in range(length))
    actual_count = string.count('1')
    is_even = (actual_count % 2 == 0)

    prompt = f"Does the following binary string have an even number of '1's? Answer strictly 'Yes' or 'No'.\nString: {string}"
    return prompt, is_even


# TIER 2: CONTEXT-FREE LANGUAGES
def _is_balanced_brackets(string):
    """Exact stack check for a Dyck-1 parenthesis string."""
    depth = 0
    for ch in string:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _random_balanced_brackets(depth):
    """Generate a guaranteed valid Dyck-1 string with `depth` pairs of parentheses."""
    chars = []
    opens_left = depth
    open_count = 0
    for _ in range(depth * 2):
        if open_count == 0:
            chars.append('(')
            opens_left -= 1
            open_count += 1
        elif opens_left == 0:
            chars.append(')')
            open_count -= 1
        elif random.choice([True, False]):
            chars.append('(')
            opens_left -= 1
            open_count += 1
        else:
            chars.append(')')
            open_count -= 1
    return "".join(chars)


def generate_balanced_brackets_task(depth):

    if random.choice([True, False]):  # Generate Balanced
        string = _random_balanced_brackets(depth)
        is_balanced = True
    else:  # Generate Unbalanced
        if depth == 1:
            string = ")("
        elif depth >= 3 and random.choice([True, False]):
            # Equal counts of '(' and ')', exterior '(' ... ')', invalid interior nesting
            interior = ['('] * (depth - 1) + [')'] * (depth - 1)
            while True:
                random.shuffle(interior)
                candidate = "(" + "".join(interior) + ")"
                if not _is_balanced_brackets(candidate):
                    string = candidate
                    break
        else:
            # Flip one interior bracket so exterior '(' and ')' stay intact
            chars = list(_random_balanced_brackets(depth))
            flip_idx = random.randrange(1, len(chars) - 1)
            chars[flip_idx] = ')' if chars[flip_idx] == '(' else '('
            string = "".join(chars)
        is_balanced = False

    prompt = f"Are the parentheses in this string perfectly balanced? Answer strictly 'Yes' or 'No'.\nString: {string}"
    return prompt, is_balanced


# TIER 3: NP-COMPLETE (3SAT)
def generate_3sat_task(num_vars, target_ratio=4.26):
    """Generates a 3SAT formula with a planted solution to guarantee satisfiability."""
    num_clauses = int(num_vars * target_ratio)
    planted_solution = {v: random.choice([True, False]) for v in range(1, num_vars + 1)}

    clauses = []
    while len(clauses) < num_clauses:
        vars_in_clause = random.sample(range(1, num_vars + 1), 3)
        clause = []
        for v in vars_in_clause:
            sign = random.choice([1, -1])
            clause.append(v * sign)

        # Check if clause is true under planted solution
        is_valid = any((literal > 0) == planted_solution[abs(literal)] for literal in clause)
        if is_valid:
            clauses.append(clause)

    # Format formula as a string
    formula_str = " AND ".join(
        "(" + " OR ".join([f"x{abs(l)}" if l > 0 else f"NOT x{abs(l)}" for l in c]) + ")"
        for c in clauses
    )

    prompt = (f"Here is a Boolean formula in CNF. Find a satisfying assignment of True/False for each variable.\n{formula_str}\n\n"
    f"CRITICAL INSTRUCTION: Output ONLY a comma-separated list of assignments in exactly this format: x1=True, x2=False. "
    f"Do not write proofs, introductions, or any other text.")
    return prompt, clauses  # We return clauses for the mechanical checker to use