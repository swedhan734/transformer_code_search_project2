# Failure analysis and reward hacking

## Observed failure (LSA diagnostic, seed 11)

Query: `list all prime numbers up to a numeric bound`.
Label: `f069.py::sieve_primes`. LinUCB selected 75% vector and 25% lexical. The returned five functions were:

1. `f068.py::is_prime`
2. `f064.py::fibonacci_number`
3. `f037.py::euclidean_distance`
4. `f066.py::greatest_common_divisor`
5. `f067.py::least_common_multiple`

Reward = 0. The first result checks primality of one number, not enumeration. Related mathematical vocabulary is insufficient to distinguish the requested operation. This is an actual logged example, not MiniLM evidence. See `rl_results/lsa/failure_examples.csv`. Inspect fresh MiniLM failures after running the final evaluation.

## Reward hacking experiment

The identifier-only shortcut deliberately ignores semantics. It retrieves only code units with exact function names in the query. On the 72 held-out requests, it achieves 24/24 identifier hits and 0/48 paraphrase hits. The overall 24/72 = 33.33% masks the two extremes. An identifier-only benchmark could give it 100%. A test checks that target identifiers are absent from paraphrases and that training/test targets do not overlap. Both query types are separately reported; duplicate results are rejected. These are safeguards against the stated shortcut, not guarantees of semantic understanding.

The LSA LinUCB policy scores 100% on identifiers and 46.67% on paraphrases; the best fixed method scores 100% and 58.33%, respectively. The policy did not beat that baseline. The 20-output manual review queue is generated, but must be reviewed by the group rather than claimed complete. Mark relevance, ambiguity and errors in `manual_review_queue.csv` and retain the raw logs. Use a new independent held-out set if findings lead to tuning.
