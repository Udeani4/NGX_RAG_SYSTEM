# NGX Annual Report Analyst

A question-answering system over Nigerian Exchange (NGX) annual reports. Ask a question about a
company's results; it finds the right pages in the reports, answers with **citations to the exact
PDF page**, and can **calculate** ratios and **forecast** share prices with tools.

**Live demo:** https://huggingface.co/spaces/udeanidean/ngx-report-analyst

Reports covered: **Dangote Cement (DANGCEM), Zenith Bank (ZENITHBANK), Stanbic IBTC (STANBIC)**,
2024 and 2025 (6 reports, 2,214 text chunks).

---

## Results

Every change was measured on a hand-checked set of **74 questions** (lookup, comparison, narrative
and "not in the reports" questions), each with its verified PDF page. Full log:
[`eval/results/experiments.csv`](eval/results/experiments.csv).

### Retrieval: is the right page in the top 5?

| Exp | Change | hit@5 | MRR |
|---|---|---|---|
| E1 | Baseline: fixed chunks + dense search | 0.500 | 0.317 |
| E2 | Layout-aware parsing + repeated headings | 0.544 | 0.372 |
| E3 | + Company / year filters | 0.574 | 0.390 |
| E4 | + Hybrid BM25 keyword search (RRF) | 0.618 | 0.446 |
| **E5** | **+ Cross-encoder reranker (bge-reranker-base)** | **0.735** | **0.514** |
| E6 | + Split comparison questions by company | 0.735 | 0.511 |
| E7 | Fine-tuned embedder, dense + filters (vs E3) | 0.676 | 0.463 |
| E8 | Fine-tuned embedder in the E5 pipeline | 0.721 | 0.492 |
| E12 | App setting: rerank pool 20 instead of 40 (faster on CPU) | 0.706 | — |

### Answers: graded by an LLM judge (Claude Haiku 5.5), checked against hand grades

| Exp | Answer writer | Judge accuracy | Faithfulness | Refusal accuracy |
|---|---|---|---|---|
| E1 | Qwen2.5-3B (local, 4-bit) | 0.405 | 0.397 | 0.500 |
| E5 | Qwen2.5-3B + best retrieval | 0.486 | 0.544 | 0.333 |
| E11 | Claude Haiku 5.5 + best retrieval | 0.912 | 0.985 | 1.000 |
| **E10** | **Claude Haiku 5.5 agent with tools** | **0.959** | 0.868 | **1.000** |

### Agent: 16 questions needing a calculation or a forecast

| Exp | Tool calling | Correct | Used the calculator | Broken tool calls | Cost |
|---|---|---|---|---|---|
| E9 | Hand-written JSON | 0.938 | 100% | 3 | $0.033 |
| **E10** | **Native API tool use** | **1.000** | 100% | 0 | $0.035 |

---

## How it works

```
question
   │
   ├─► company / year filter (aliases + "year Y is also in the Y+1 report")
   │
   ├─► dense search: bge-small-en-v1.5 + FAISS ──┐
   └─► keyword search: BM25 ─────────────────────┴─► RRF merge (top 40)
                                                        │
                                                        ▼
                                        cross-encoder reranker ─► top 5 passages
                                                        │
                                                        ▼
               Claude Haiku 5.5 agent ◄──► tools: search_reports · calculate · forecast_price (SARIMA)
                                                        │
                                                        ▼
                                  answer with [COMPANY YEAR p.N] citations linked to the PDF page
```

The deployed app (Gradio on Hugging Face Spaces) adds a tool-call trace, a source list, a
500-character question limit and a **daily API spend cap**.

## What didn't work (and what I learned)

- **Fine-tuning the embedder (E7, E8):** it helped plain dense search (0.574 → 0.676) but not the
  full pipeline (0.735 → 0.721), because the reranker already fixes the ordering. Not kept.
- **Splitting comparison questions (E6):** no gain over E5 (hit@5 0.735 both), so the simpler pipeline was kept.
- **The small local model was the bottleneck:** with the same retrieval, swapping Qwen 3B for
  Claude Haiku 5.5 took judge accuracy from 0.486 to 0.912 (E5 → E11).
- **Two bugs found by the evaluation:** showing the agent only the first 1,500 characters of a
  chunk hid figures (e.g. a dividend at character 1,715), and refusals were wrongly counted as
  "did maths in its head". Both fixed and re-measured.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/01`–`06` | One notebook per stage, with outputs: basic RAG → evaluation → better retrieval → fine-tuning → agent → deployment |
| `app/app.py` | The deployed Gradio app (retrieval + tools + agent + UI) |
| `app/requirements.txt` | The app's dependencies |
| `config/best_pipeline.json` | The winning retrieval settings (E5) |
| `eval/questions.csv`, `eval/questions_stage5.csv` | The test questions with verified answers and pages |
| `eval/results/` | Per-question results of every experiment and `experiments.csv` |
| `data_collection.py` | Stage 0: downloads the reports and price history |
| `glossary.md` | Every term used in the project, explained |

## How to run

The notebooks run on **Google Colab** (a free T4 GPU for Stages 1–4; CPU is enough for 5–6), with
the project folder on Google Drive.

1. Collect the reports and prices with `data_collection.py`, or place the PDFs in Drive and list them in `documents.csv`.
2. Run the notebooks in order. Each one explains its steps and records its experiment in `experiments.csv`.
3. For Stages 2, 5 and 6, add a Colab secret `ANTHROPIC_API_KEY`; for deployment also `HF_TOKEN`.

The report PDFs, models and built indexes are not in this repository (size and copyright); the
notebooks rebuild them.

## Limitations

- Pages that are only images (e.g. some balance sheets) have no text layer and are not indexed; OCR is not done yet.
- 3 companies × 2 years; answers outside these reports are refused.
- The forecast is a simple monthly SARIMA model for illustration, not investment advice.
