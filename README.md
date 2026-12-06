# CS 6041: Empirical Complexity Benchmarking of LLMs Across the Chomsky Hierarchy

Empirical study (Track B) measuring how large language models scale with formal computational complexity across three tiers:

- **Tier 1 — Regular Languages (DFA):** Binary string parity (even/odd count of `'1'`s).
- **Tier 2 — Context-Free Languages (PDA):** Dyck-1 balanced parentheses 
- **Tier 3 — NP-Complete Certificate Finding:** Planted 3SAT in CNF parameterized by variable count.

Every response is scored deterministically by a mechanical checker into three honest categories: **`correct`**, **`incorrect`**, or **`illegible`**.

---

### CLI Scripts

#### 1. `question_bank.py` — Build Reproducible JSON Question Banks
Pre-generates a fixed set of tasks so multiple models can be evaluated on identical questions.

**Example (Tier 3 ratio pilot bank):**
```bash
.venv/bin/python question_bank.py \
  -o tier3_pilot_bank.json \
  --tiers 3 \
  -n 15 \
  --tier3-vars 4 5 \
  --tier3-ratios 1.5 2.5 3.5 4.26 6.0 \
  --seed 42
```


---

#### 2. `benchmark.py` — Single-Model Adaptive Staircase Runner
Finds the maximum complexity a single model can solve at `>= n%` accuracy on a chosen tier.

**Example:**
```bash
.venv/bin/python benchmark.py --model llama3.1:8b --tier 1 -m 20 -n 75 --binary-search -o tier1_llama.json
```

---

#### 3. `main.py` — Multi-Model Benchmark Harness
Top-level script that evaluates a list of models in either **Question-Bank mode** (default) or **Staircase mode** (`--staircase`)

**Examples:**
```bash
# 1. Fixed Question-Bank evaluation (e.g., Tier 3 ratio pilot)
.venv/bin/python -u main.py \
  -b tier3_pilot_bank.json \
  --tiers 3 \
  --models llama3.1:8b gemma4:12b phi4:14b \
  --system-prompt "" \
  -o tier3_pilot_results.json

# 2. Multi-model binary-search staircase across all 3 tiers
.venv/bin/python -u main.py \
  --staircase --binary-search \
  --models llama3.1:8b gemma4:12b phi4:14b qwen2.5:14b devstral:24b gemma4:31b \
  -m 20 -n 75 --system-prompt "" \
  -o staircase_results.json

# 3. Append a new model (or re-run a single tier) into an existing JSON in place
export OPENAI_API_KEY="your-key-here"
.venv/bin/python -u main.py \
  --staircase --binary-search \
  --models gpt-4o-mini \
  -m 20 -n 75 --system-prompt "" \
  --merge -o staircase_results.json
```
