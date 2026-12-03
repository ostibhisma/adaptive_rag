# Simple Adaptive RAG — research experiment

Three main retrieval strategies, two direct-answer controls, a persistent local vector database, and readable CSV results. No separate database server, API key, agent framework, or front end required. The original TF-IDF + logistic regression training code and BGE-small embedding model are retained.

## 1. Install and run

Use Python 3.11 or 3.12 and recent Ollama. On macOS, open Ollama or run `ollama serve` in another terminal if the server is not running.

```bash
cd adaptive_rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3:4b
```

First run: 5 SQuAD single-passage + 5 HotpotQA multi-hop + 2 constructed unanswerable questions. All five conditions run on each question (60 evaluations). The first run downloads datasets and BGE and trains on 1,002 balanced HotpotQA training examples (334 per class). A separate balanced 300-example subset of the training split is reserved for classifier validation. The saved classifier is reused thereafter.

```bash
python run.py --clf-train true --n 5 --unanswerable 2 --output outputs/smoke
```

Alternatively, repeat the exact previous 10-question HotpotQA benchmark included in `sample_benchmark/`. This tests the same questions as the earlier project; it is not representative of the mixed-question experiment.

```bash
python run.py --clf-train true --benchmark-dir sample_benchmark --output outputs/old_questions
```

Once the smoke results are sensible, run the 700-question experiment (300 per answerable question type + 100 constructed unanswerable):

```bash
python run.py --clf-train false --n 300 --unanswerable 100 --output outputs/full
```

For report-style controls, ablations and paired statistics, add `--extended` (11 strategies instead of 5). Use a new directory for every run. Results are flushed after each question/strategy, so an interrupted experiment retains completed rows. An interrupted or failed run is not a complete experiment.

```bash
python run.py --clf-train false --benchmark-dir outputs/full/benchmark --extended --output outputs/full_extended
```

Compare Gemma with Qwen using the same benchmark, corpus, classifier and judge:

```bash
ollama pull gemma3:4b
python run.py --clf-train false --ollama-model gemma3:4b --judge-model qwen3:4b --benchmark-dir outputs/smoke/benchmark --output outputs/gemma_smoke
```

The default generator and judge are Qwen3:4B. Qwen3 thinking is disabled. Change `--ollama-model` to `qwen2.5:3b` if desired. Keep the generator fixed across conditions in a run, and keep the judge fixed across model comparisons. The judge and generator default to the same model for local simplicity; human validation is important. Switching between different local models may increase latency due to model loading. Run the test suite with `python -m unittest discover -s tests -v`.

## 2. Flow

```text
Question -> original logistic regression -> predicted difficulty
    easy   -> try a direct LLM answer (no retrieval)
              if the LLM abstains/fails -> dense, K=2
    medium -> dense, K=3
    hard   -> hybrid (dense + BM25 + RRF), K=4

If retrieval is used:
    retrieve -> generate candidate -> check candidate against evidence
    supported -> return candidate
    unsupported / uncertain / technical checker failure -> one additional search
        search for missing evidence, switch to hybrid, increase K by 2
        merge distinct chunks (cap --max-k, default 8) -> generate final answer
    final generator can abstain if evidence is insufficient

Separately: evaluate final answer and actual context, then save CSV rows.
```

The classifier is a difficulty proxy, not a proven detector of whether RAG is necessary. A confident direct answer may still be wrong. The experiment measures this risk rather than assuming all easy questions are safe without retrieval. There is no gold route label in the dataset. Adaptive K and algorithm choices are explicit rules driven by predicted difficulty and evidence, not gold answers. BM25-only is supported by the retriever but the report's main routes are dense and hybrid. The adaptive path never consults answer keys, gold supporting facts, answerability labels, or question type to make its decisions.

The evidence checker triggers a retry; it cannot force an otherwise valid generated answer into an unconditional refusal. The final generator uses the same evidence-only answer prompt as the fixed baselines and decides whether to abstain. The independent final faithfulness score can reveal unsupported answers that survive this design. This deliberately differs from the original report's strict final-check refusal gate (which previously rejected every answer).

## 3. Conditions

| Method | Behavior |
|---|---|
| `naive` | Dense, fixed K=5 |
| `hybrid` | Dense + BM25 + reciprocal rank fusion, fixed K=5 |
| `adaptive` | Direct/dense/hybrid, dynamic K, evidence check and targeted retry |
| `adaptive_rag_only` | Identical adaptive rules, but direct answering disabled |
| `direct_llm` | Always answer from model knowledge, no index |

Optional `--extended`: `hybrid_k10`, `hybrid_reformulation` (always rewrite and retrieve again), `routing_only`, `evidence_only`, `routing_evidence` (retry original question, not rewritten), and `gold_hop_router` (diagnostic uses known question type; not a deployable method). The oracle summary selects the best observed score for each question post hoc and is not an online model. Neither the oracle nor the diagnostic is evidence of deployable performance.

## 4. Outputs

Open the three main CSVs in Excel, Numbers or pandas. No results are pre-filled or fabricated.

| File | Meaning |
|---|---|
| `question_results.csv` | One row per question and strategy, expected answer, route, K, metrics, errors and **llm_answer in the last column** |
| `summary_metrics.csv` | One row per strategy; means of numeric metrics and counts |
| `routing_study.csv` | Same metrics by question type and by the subset actually selected for direct answering or retrieval by Adaptive |
| `run.log` | Progress, indexing, classifier predictions, model JSON responses, retries, retrieval queries, answers and exceptions |
| `classifier_validation.csv`, `classifier_confusion_matrix.csv` | Held-out classifier results, if training metadata available |
| `human_review.csv` | Up to 100 stratified judge-eligible generated answers with retrieved context; fill human columns manually |
| `oracle_summary.csv` | Post-hoc per-metric upper bound on observed conditions |
| `paired_statistics.csv` | Optional extended analysis: paired bootstrap CIs (10,000 resamples), Wilcoxon, Holm-corrected p, paired Cohen's d |
| `configuration.csv` | Actual run settings and question count |
| `benchmark/benchmark.csv`, `benchmark/corpus.csv` | Exact inputs for reproducing the run |

All score/rate columns use 0–1 (e.g. 0.75 = 75%). Blank = not applicable or missing, **not zero**. Summary values are arithmetic means over applicable rows; counts show denominators. The `retrieved_chunk_ids` field and saved corpus/configuration identify context used in each row. The log shows raw responses; `llm_answer` is the final normalized refusal or short answer.

### Metric definitions

- Exact Match / token F1: answerable questions only; maximum against accepted gold aliases. Incorrect refusal or failed generation scores zero. `reference_exact_match` and `reference_f1` additionally score the original reference answer on constructed negatives; this reveals when a direct LLM knows an answer missing from the index.
- Faithfulness: supported factual claims divided by total claims, using the fixed judge with question, final answer, final retrieved passages only. For a concise answer, interpret the question and answer as one proposition. Direct answers, refusals and invalid judge outputs are blank. A correct answer can have low faithfulness. Compare score coverage and failures along with means; do not compare a direct answer's blank score to 0.
- Recall@5/10: fraction of gold supporting sentences covered by the first ranked candidate list at those cutoffs. The ranker already computes at least ten candidates internally; only selected K are delivered. `final_evidence_recall` and `joint_evidence_recall` measure the passages actually delivered to final generation (zero for answerable direct rows; blank for constructed negatives). Text/offset matching is strict and can miss fragmented facts. For SQuAD the first valid answer-containing sentence is the reference evidence, not a human-annotated reasoning chain. Article recall/precision and MRR are title-level metrics.
- Abstention: `correct_refusal` for constructed unanswerable questions; `false_refusal` for answerable questions. `task_success` is exact correctness for answerable questions or refusal for unanswerable ones, as in the report's combined abstention criterion. Technical errors never count as a successful refusal. A direct answer to a corpus-unanswerable question may be factually correct but counts as an abstention-task failure; inspect reference EM/F1 separately.
- Routing: `rag_used`, `direct_attempted`, `direct_used`, initial/final algorithm, initial/final K, first evidence check, retry. `difficulty_correct` is computed only when a comparable original Hotpot difficulty label exists. No fabricated gold single-hop difficulty labels.
- Cost: wall-clock pipeline latency, LLM calls, actual reported prompt/completion tokens, retrieval rounds, dense/BM25 operations. Judge calls and tokens are separate from pipeline costs. Missing token counts are blank. Index building and training excluded. Search rank depth and delivered K are distinct.

### Direct-answer study

In `routing_study.csv`, compare `adaptive` versus `adaptive_rag_only` and `direct_llm` for the group `adaptive_selected_direct`. Every row is based on the same question IDs. Compare F1, task_success, false refusals, average K, tokens and latency. Also compare the overall rows in `summary_metrics.csv` to assess the impact of skipping RAG on the entire benchmark. If no questions are selected for direct answering, the group contains zero questions and blank means; do not claim a speed benefit. Self-assessed confidence is not calibrated certainty.

### Human validation

Open `human_review.csv`. For each answer count factual claims and supported claims against the actual context only, enter them into `human_total_claims` and `human_supported_claims`, save as CSV. Then run:

```bash
python review.py outputs/smoke/human_review.csv
```

`human_agreement.csv` reports agreement, binary fully-supported Cohen's kappa and mean scores. If kappa is below 0.7 or undefined, automated faithfulness should not be treated as validated. Inspect human results and describe limitations. No human annotation is simulated.

## 5. Where ChromaDB is located

`src/retrieval.py` initializes `chromadb.PersistentClient(path='outputs/chroma_db')`. It uses BGE vectors and cosine HNSW search. The corpus fingerprint includes chunking and embedding settings. The same saved benchmark reuses the same collection; changing the corpus or chunk size creates a different collection. The SQLite/index files are stored under `outputs/chroma_db/`. BM25 uses `rank_bm25` in memory on the same chunks. Reciprocal rank fusion is a short rank formula with constant 60. LangChain handles chunk splitting; scikit-learn handles the classifier, pandas handles CSV reports; scipy handles paired tests. No need for a Chroma server.

## 6. Important research differences from the report

This version uses SQuAD single-passage questions as a practical proxy for single-hop questions instead of the report's NQ/TriviaQA. HotpotQA supplies multi-hop questions. A shared restricted corpus of dataset-provided Wikipedia excerpts plus distractors is used, not a frozen 50,000-article Wikipedia dump. Synthetic unanswerable questions remove their annotated evidence articles while protecting answerable questions' reference articles; alternative evidence may remain, so audit negatives manually. The default chunk size is 512 characters with overlap 100 to avoid the fragmentation observed in earlier experiments; use `--chunk-size 120 --chunk-overlap 5` for the report's original setting. Model/route choices and the final refusal mechanism also differ as explained above. Exact per-question token-budget matching is **not implemented**: measured token costs and optional fixed controls are reported, but are not an equal-budget experiment. Revise methodology or add that experiment before making budget-matched claims. The optional analyses do not eliminate the need for human validation or contamination discussion.

## 7. Troubleshooting

- Ollama unavailable: start the app/server, `ollama list`, pull the requested model. Use current Ollama for JSON-schema and `think` support.
- No classifier: run with `--clf-train true`. To deliberately retrain, use a fresh `--cache` directory; do not replace the classifier during a paired comparison.
- Output already exists: use a different `--output`. No old CSV/logs are silently overwritten.
- Hugging Face network/download errors: verify internet access; optional HF token can increase rate limits. Dataset and embedding downloads are needed the first time.
- Invalid outputs: inspect `run.log`, `status`, `pipeline_warnings`, `judge_error`; structured calls retry once and errors are recorded separately.
- A weak adaptive result is a research result, not a reason to adjust metrics or force it to win. Use the small benchmark to diagnose the system before scaling up.

Automated tests use mocked model/retriever responses and synthetic dataset fixtures. Live Ollama, ChromaDB and dataset-download integration must be checked on the target machine. They were not executed here.
