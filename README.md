# Semantic cache reliability

Code, test cases and raw results for the paper **Evaluating Semantic Cache Reliability in LLM-Powered Applications** ([PDF](paper/Semantic_Cache_Reliability_Paper.pdf)).

A semantic cache answers a new question with the stored answer to a similar one. This repo measures how often that answer is wrong, and what helps.

![Wrong-hit share and request error against hit rate](figures/fig_hit_vs_error.png)

## Main results

| Question | Result |
|---|---|
| Is "wrong answers per request" enough? | No. On HWU64 it reads 4.5% while 25.5% of cache hits carry a wrong label (MiniLM, threshold 0.90). |
| Does it matter what gets stored? | Yes. Same data, encoder and threshold: 7.5%, 24.6% or 55.5% wrong hits, depending on the storage rule (bge, 0.80, BANKING77). |
| Do benchmark thresholds survive hard cases? | No. MiniLM accepts 59% and bge 42% of the English test pairs that need a different answer. |
| Can calibration keep a 5% target? | A confidence bound on the wrong-hit share kept it in 60 of 60 runs, and switched the cache off in 30 of them. |
| Do extra checks help? | A small learned verifier adds 1 to 4 points of hit rate at 5% wrong hits. A word-rule guard helps on HWU64 and hurts on BANKING77 and CLINC150. |

## Text test cases

[`testsuite/cases.csv`](testsuite/cases.csv) has 240 pairs: 12 categories, 20 pairs each. `same_answer` is 1 when the cached answer would be right. [`results/testsuite_pairs.csv`](results/testsuite_pairs.csv) adds the score of every model on every pair.

![Test suite results](figures/fig_testsuite.png)

## Run it

Python 3.11 or newer (developed on 3.13), CPU only, about 6 GB of free memory.

```bash
pip install -r requirements.txt
./run_all.sh
```

The full run takes about two hours on two cores. To check quickly without downloads, `python3 -m pytest -q` runs the unit tests, and `python3 paper/tables.py` rebuilds the paper's result tables from `results/`.

| Path | What it holds |
|---|---|
| `scripts/download.py` | Fetches models and datasets. Model files are checked against SHA-256 values, and no package code is run. |
| `scr/` | Cache and simulator, encoders, metrics, rule guard, learned verifier, dataset loaders |
| `experiments/1_stream.py` | Hit rate, request error and wrong-hit share: 3 datasets, 4 encoders, 4 storage rules, 14 thresholds, 5 orders |
| `experiments/2_calibration.py` | Thresholds chosen on 4,000 requests, tested on the next 8,000 |
| `experiments/3_verifiers.py` | Guard, cross-encoder and learned verifier, plus a live cache |
| `experiments/4_testsuite.py` | The 240 text test cases |
| `experiments/5_hinglish.py` | Hindi-English requests against an English cache |
| `experiments/6_latency.py` | Time per step |
| `experiments/7_extra.py`, `8_metrics.py` | Pooled summaries, intervals, AUC, precision, recall, F1 |
| `experiments/9_figures.py` | All figures |
| `results/` | Every number in the paper, as CSV |
| `tests/` | Unit tests, including the simulator against a slow reference version |
| `paper/` | The paper and the scripts that build it (`tables.py`, then `node build.js` with the `docx` npm package) |

## Use the cache

```python
from scr.cache import SemanticCache
from scr.embed import embed
from scr.guard import conflict

cache = SemanticCache(lambda t: embed("minilm", t, cache=False), tau=0.90, verify=lambda new, old: not conflict(new, old))
answer, hit = cache.get("How do I lock my SIM?", call_your_llm)
```

## Limits

- Two requests count as having the same answer when their dataset labels match. No LLM answers were generated or judged.
- The test pairs are few and were written to be hard, so they do not estimate how often such cases occur in real traffic.
- The guard and the test suite cover similar kinds of change, so the guard's score on the suite is optimistic.
- In `results/hwu_wrong_hits_sample.csv`, the 60 verdicts come from one reading by an AI assistant.
- `6_latency.py` will give different times on other machines.

## Use of AI

Claude (Anthropic) was used to plan and write the experiments, draft and label the test pairs, and draft the paper.

## Licence and sources

Code and test pairs: MIT. Models and datasets are not included here and keep their own licences: [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets), [CLINC150](https://github.com/clinc/oos-eval), [HWU64](https://github.com/xliuhw/NLU-Evaluation-Data), [Hinglish-TOP](https://github.com/google-research-datasets/Hinglish-TOP-Dataset). `results/hwu_wrong_hits_sample.csv` quotes short dataset requests as examples.
