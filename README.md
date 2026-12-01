# Project 2 — Query-Aware Hybrid Code Search Using LinUCB

**Addis Ababa University | Selected Topics in Software Engineering | Ruth Tamiru**

This project extends the group's original [Transformer Code Search](https://github.com/mustef2/transformer_code_search) application with a contextual bandit that learns query-dependent hybrid search weights from offline relevance feedback.

## Group members

| Name | Student ID |
|---|---|
| Afomia Birhamu | ATE/6823/14 |
| Eyob Mulugeta | ATE/4878/14 |
| Mohammed Amino | ATE/4497/14 |
| Mustefa Meka | ATE/4355/14 |
| Adem Yibre | ATE/9662/15 |

## 1. Problem and solution

Developers often remember what code does but not the function name. Keyword search is effective for exact identifiers, while a semantic encoder can help with descriptions that use different words. Project 1 already supports BM25, MiniLM (`all-MiniLM-L6-v2`), hybrid weighting, AST extraction of functions and methods, ZIP/local/GitHub sources, filtering, incremental SQLite indexing and Streamlit. Its default weight is 75% semantic / 25% lexical. Project 2 adds a contextual bandit that learns a weight for each query. The Transformer is not fine-tuned; the ranking policy learns from simulated relevance feedback.

Target user: a developer searching Python repositories. Success criterion: higher held-out Hit@5 than strong fixed baselines, with no degradation hidden by identifier-heavy queries. The hypothesis is evaluated against fixed and random search policies.

## 2. Architecture

```mermaid
flowchart TD
    A[Python source: ZIP, folder or GitHub] --> B[Original AST parser and persistent index]
    B --> C[MiniLM embeddings and BM25 documents]
    Q[Developer query] --> X[Observable query features]
    X --> L[LinUCB selects semantic weight]
    Q --> R[Original ranking engine]
    C --> R
    L --> R
    R --> T[Top five code functions]
    T --> F[Offline relevance labels: Hit at 5]
    F --> U[Update selected arm during training only]
    U --> L
```

The Streamlit app loads a frozen MiniLM policy after training. Ordinary interactive searches do not update it because they have no verified relevance labels. Original modes remain available. The policy is trained on unfiltered top-five search, so transfer to arbitrary filters, repositories or requested result counts is not established.

## 3. Decisions and reward

The seven arms are the actual search configurations evaluated in Project 1. We retain them for continuity (semantic weight first):

| Arm | Semantic | Lexical |
|---:|---:|---:|
| 0 | 0% | 100% |
| 1 | 70% | 30% |
| 2 | 75% | 25% |
| 3 | 80% | 20% |
| 4 | 85% | 15% |
| 5 | 90% | 10% |
| 6 | 100% | 0% |

Score = w × semantic + (1 − w) × lexical. The original code maps cosine to [0,1] and normalizes BM25 by its maximum. Scores are ranking scores, not probabilities. At either extreme only the selected retrieval channel is needed during live ranking; offline precomputation computes both channels once per query. The original app still indexes embeddings even for BM25, so BM25 is the cheapest ranking choice by design, not a measured end-to-end cost claim.

Reward = 1 if any labelled relevant function is among the first five distinct results; otherwise 0. This follows Class 3 slide 29. Hit@5 is the mean reward, not Precision@5. Additional metrics: Hit@1, Precision@5, Recall@5, and MRR@5 (zero if no relevant function is in the first five). The expanded benchmark has one labelled target per query, so Recall@5 equals Hit@5 and Precision@5 equals Hit@5 / 5. These are not independent indicators of improvement.

## 4. Learner: disjoint LinUCB

Context vector x has five entries observable before retrieval: bias 1, query word count capped at 15 and divided by 15, snake_case/camelCase indicator, fraction of code punctuation, and digit indicator. No target label, relevance score, test split or query ID is supplied to the policy.

Each arm starts with A = identity and b = zero. For each training query, choose the arm maximizing `theta.T @ x + alpha * sqrt(x.T @ solve(A,x))`, where `theta = solve(A,b)`. Update only that arm: `A += outer(x,x)` and `b += reward*x`. Alpha = 0.5, a modest fixed exploration coefficient selected as a design default, not optimized using test results. Linear systems are solved instead of explicitly inverting matrices. At test time choose using predicted reward alone; no exploration or updates. Equal scores use randomized ties in training and the first arm in evaluation. Deployment uses seed 11 selected in advance, not the best test seed.

See `code_search/learner.py`, `code_search/adaptive.py`, `code_search/reward.py`.

## 5. Reproducibility

Python 3.10 or later; a CPU laptop is sufficient. Internet access is required for the initial dependency and MiniLM model downloads.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python run_rl_evaluation.py --backend transformer
streamlit run app.py
```

The application supports local directories, ZIP archives and public GitHub repositories. Adaptive search loads a trained MiniLM policy; original search modes remain available. The evidence panel displays evaluation graphs and policy comparisons. Diagnostic experiments are reproducible with `python run_rl_evaluation.py --backend lsa` and `python run_rl_evaluation.py --backend legacy`. The LSA backend uses TF-IDF and truncated SVD; the legacy backend replays saved Project 1 rankings. Neither provides a deployable MiniLM policy.

## 6. Offline evaluation protocol

`benchmark/corpus.json` contains 72 AI-assisted illustrative Python functions. `benchmark/queries.json` contains 216 labelled requests (two paraphrases and one identifier query per function). The functions are parsed and indexed, not executed. The split is by target function: 48 training targets (144 requests) and 24 held-out targets (72 requests); all 72 functions remain searchable at both stages. No target function is shared across training and test query groups. Labels are author-intended single targets; independent human relevance verification has not been established. This limits the conclusions that can be drawn from the benchmark.

For each query and each of the seven arms, run the original ranking engine and store the actual top-five IDs and reward in `reward_table.csv` (1512 rows in the expanded benchmark). LinUCB is trained from scratch with seeds 11, 22, 33, 44, 55, shuffling the same 144 training queries for each seed. Only the selected arm's reward is passed to the learner; the full table is used by the evaluation environment and to select a strong fixed baseline from training data. The frozen policy is evaluated on identical held-out queries and order for each policy within each seed. Results are summarized using arithmetic mean and sample standard deviation across seeds; this measures training/order randomness, not independent corpus sampling uncertainty.

Comparators: LinUCB, best fixed (highest training mean Hit@5, ties choose lowest semantic weight), cheapest (BM25), semantic only, uniform random, and Project 1 default 75/25. Fixed deterministic methods have zero seed variation apart from floating point roundoff. Evaluation files include `summary.csv`, `per_seed.csv`, `heldout_log.csv`, `training_trace.csv`, `reward_table.csv`, `action_counts.csv`, `subgroups.csv`, `identifier_attack.csv`, `failure_examples.csv`, `manual_review_queue.csv`, `metadata.json`, policy and plots. Held-out curve is running mean reward across the frozen test sequence, not evidence of online learning; training curve shows the feedback process.

## 7. Actual results and limitations

### 7.1 MiniLM evaluation

Fresh MiniLM results on the expanded benchmark are not yet verified in the available evidence. The initial execution environment could not download the model due to a network resolution failure. The diagnostic and retrospective results below are reported separately and do not establish Transformer-based improvement.

### 7.2 LSA diagnostic (executed, five seeds, expanded benchmark)

| Policy | Mean Hit@5 | Sample SD | MRR@5 |
|---|---:|---:|---:|
| LinUCB | 0.6444 | 0.0610 | 0.4969 |
| Best fixed | 0.7222 | 0.0000 | 0.5759 |
| Cheapest (BM25) | 0.7222 | 0.0000 | 0.5759 |
| Semantic substitute (LSA) | 0.5556 | 0.0000 | 0.4269 |
| Random | 0.6361 | 0.0228 | 0.4868 |
| Project 1 weights (75/25, LSA) | 0.6528 | 0.0000 | 0.4942 |

LinUCB underperforms the best fixed choice by 7.78 percentage points and the 75/25 weight by 0.83 points. It slightly exceeds random (0.83 points); this is not strong evidence of learning generalization. Small training data, coarse features and a sparse linear model are plausible explanations, not proven causes. The Transformer may change the outcome, so no actual MiniLM quality claim follows from these numbers. For future work, consider more independent training queries, weights between 0 and 0.7, and query/document score-confidence features, tuning only on a validation split before a new test. These extensions are not included in the evaluated design.

![Diagnostic comparison](rl_results/lsa/comparison.png)

![Diagnostic reward curve](rl_results/lsa/reward_curve.png)

![Diagnostic action counts](rl_results/lsa/action_counts.png)

### 7.3 Retrospective replay of saved Project 1 MiniLM rankings

The original repository includes actual saved rankings for ten queries and all seven weights. In this diagnostic, seven old queries train and three evaluate. All seven arms have Hit@5 = 1 on all ten, so every compared policy has held-out Hit@5 = 1.000 ± 0.000 across five seeds. The old requests were already evaluated in Project 1 and are not a fresh held-out benchmark. This is a useful ceiling-effect failure analysis, not proof of improvement. The original Project 1 evaluation is available in `evaluation_results/` and in the linked original repository.

## 8. Reward hacking and failure analysis

**Risk:** copied function names can reward lexical matching without demonstrating semantic understanding. A deliberately weak attack retrieves only documents whose exact function name appears in the query. On the expanded held-out set it obtains Hit@5 of 100% on 24 identifier queries and 0% on 48 paraphrases. This is an executed check. The guard verifies paraphrases do not contain their target's exact identifier; train/test target isolation and duplicate-result rejection are automated tests. Identifier and paraphrase scores are reported separately. A 20-output manual review queue is generated in CSV; independent manual review has not been verified.

In the LSA diagnostic, LinUCB's identifier Hit@5 is 100%, but paraphrase Hit@5 is 46.67%, versus 58.33% for best fixed BM25. This exposes its limitation and demonstrates why aggregate Hit@5 is insufficient. A specific diagnostic failure is documented in `FAILURE_ANALYSIS.md`. The shortcut guard detects this defined attack; it does not eliminate every form of reward hacking or prove relevance labels are exhaustive.

![Diagnostic subgroup scores](rl_results/lsa/subgroup_comparison.png)

## 9. Engineering quality and tests

The test suite passed **24 tests** (16 original, 8 new), including a verified macOS run using Python 3.13.3 that completed in 4.06 seconds. The new tests cover reward boundaries/duplicates, single-arm updates, learning on a known toy environment, reproducibility and test-reward isolation, dataset isolation and identifier shortcut, policy serialization/backend gating, original search/fusion parity and adaptive filtering, and legacy replay. Fake encoder tests validate the interface, not real MiniLM quality. The original indexing and evaluation modules are retained.

## 10. Repository layout

```text
app.py                          # original UI + adaptive mode + evidence panel
code_search/
  parser.py, database.py, indexer.py, search.py, evaluation.py
  github.py, sources.py         # original source and indexing functionality
  learner.py, adaptive.py, reward.py  # Project 2
run_rl_evaluation.py            # reward table, multi-seed training and evaluation
run_evaluation.py, run_performance_benchmark.py  # retained Project 1 tools
benchmark/corpus.json, queries.json
rl_results/lsa/, legacy/        # actual diagnostic results
rl_results/transformer/         # generated on fresh MiniLM run
README.md, FAILURE_ANALYSIS.md
requirements.txt, tests/
```

## 11. References and AI disclosure

- Ruth Tamiru, Selected Topics in Software Engineering, Class 3: RL I, November 14, 2026, slides 15–16, 18, 24, 26–30 (LinUCB, reward table, held-out evaluation, code-search scenario).
- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW. https://arxiv.org/abs/1003.0146
- Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction, 2nd ed., Chapter 2. MIT Press. http://incompleteideas.net/book/the-book-2nd.html
- Sentence Transformers model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Original group code: https://github.com/mustef2/transformer_code_search (provided ZIP, archive commit 540929e3131be68a8ef0cae0017f464dd2864226).

AI assistance (ChatGPT) was used to extend the original code, design the benchmark and tests, implement the learner and evaluation pipeline, and draft documentation and presentation materials. Feedback is simulated from labelled data; no live user feedback was collected. Diagnostic and retrospective results are distinguished from fresh Transformer evaluation.
