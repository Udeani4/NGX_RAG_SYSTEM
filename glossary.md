# Glossary — NGX Annual Report Analyst

Plain-language definitions of the terms used in this project's notebooks, results and README.
Terms are grouped by topic and follow the order of the guide's stages. Where a term has a
setting or a file in this project, it is shown in `code`.

**Topics**

1. [The project and the data](#1-the-project-and-the-data)
2. [Finance terms in the reports](#2-finance-terms-in-the-reports)
3. [RAG basics](#3-rag-basics)
4. [Reading PDFs and chunking](#4-reading-pdfs-and-chunking)
5. [Embeddings and vector search](#5-embeddings-and-vector-search)
6. [Better retrieval (Stage 3)](#6-better-retrieval-stage-3)
7. [Language models and generation](#7-language-models-and-generation)
8. [Evaluation (Stage 2)](#8-evaluation-stage-2)
9. [Fine-tuning (Stage 4)](#9-fine-tuning-stage-4)
10. [Agents and tools (Stage 5)](#10-agents-and-tools-stage-5)
11. [Forecasting](#11-forecasting)
12. [Shipping the app (Stage 6)](#12-shipping-the-app-stage-6)
13. [Tools, libraries and platforms](#13-tools-libraries-and-platforms)
14. [The experiments E1–E12](#14-the-experiments-e1e12)

---

## 1. The project and the data

| Term | Meaning |
|---|---|
| **NGX** | Nigerian Exchange Group, the stock exchange in Lagos. Every company in this project is listed there. |
| **Annual report** | The yearly document a listed company publishes, with its financial statements, notes, and management and governance sections. This project uses 6 of them: 3 companies × 2 years (2024 and 2025). |
| **Ticker** | The short code a company trades under. Here: `DANGCEM` (Dangote Cement), `ZENITHBANK` (Zenith Bank), `STANBIC` (Stanbic IBTC Holdings). |
| **The guide** | `NGX_Annual_Report_Analyst_LLM_RAG_Guide.pdf`, the step-by-step plan this project follows. |
| **Stage 0–6** | The guide's steps. 0: set up and collect data · 1: a basic end-to-end RAG system · 2: an evaluation harness · 3: better retrieval · 4: fine-tuning · 5: an agent with tools · 6: ship it and present it. Notebooks `01`–`06` match them. |
| **🔧 Modification (M1, M2, …)** | A numbered, explained departure from the guide, listed in a table in each notebook. For example M32 shows the agent whole chunks instead of the first 1,500 characters. |
| **`documents.csv`** | The list of the 6 PDFs: company, year and file path. Made in Stage 0. |
| **Price history** | Daily share prices for each ticker (`data/prices/`), used by the forecast tool. |
| **Colab** | Google Colaboratory, the free online notebook service the notebooks run in. It has an optional GPU (T4). |
| **Google Drive / `PROJECT`** | The project folder `MyDrive/ngx-report-analyst` holds data, indexes, results and the app. Colab mounts it at `/content/drive/MyDrive/...`. |

## 2. Finance terms in the reports

| Term | Meaning |
|---|---|
| **Group vs Company** | "Group" figures include all subsidiaries; "Company" figures are the parent company alone. Reports print both, so questions must say which one. |
| **Comparative** | Last year's figure printed next to this year's. The 2025 report repeats the 2024 numbers, which is why a 2024 question can also be answered from the 2025 report (see *also_ok*). |
| **Revenue** | Money earned from sales before costs. |
| **PBT** | Profit before tax. |
| **PAT / Net profit** | Profit after tax. |
| **EPS** | Earnings per share: profit for the year ÷ number of shares. Nigerian reports often print it in kobo. |
| **Dividend per share** | Cash paid to shareholders for each share they hold. |
| **Naira (₦, N) / kobo** | Nigeria's currency. 100 kobo = ₦1, so "400 kobo" = ₦4.00. Report tables are often in ₦ millions. |
| **Total assets** | Everything the company owns, from the balance sheet (statement of financial position). |
| **P/E ratio** | Price-to-earnings: share price ÷ EPS. It shows how many years of current earnings the price represents. Stage 5's questions ask the agent to work it out. |
| **Impairment** | A write-down when an asset (e.g. a loan) is worth less than recorded. Common in bank reports. |
| **IFRS** | International Financial Reporting Standards, the accounting rules these reports follow (e.g. IFRS 9 for loans). |

## 3. RAG basics

| Term | Meaning |
|---|---|
| **LLM** | Large language model: a neural network trained on text that writes text. Here: Qwen2.5-3B (Stages 1–4) and Claude Haiku 5.5 (Stages 2 judge, 5 and 6). |
| **RAG** | Retrieval-Augmented Generation. Instead of trusting the model's memory, you **retrieve** relevant passages from the reports and give them to the model, which **generates** an answer from them. |
| **Retriever** | The part that finds passages for a question (embeddings + FAISS + BM25 + reranker in this project). |
| **Generator** | The LLM that writes the final answer from the retrieved passages. |
| **Corpus** | All the text you search over: the 6 reports, split into chunks. |
| **Context** | The passages placed in the prompt for the model to read. |
| **Prompt / system prompt** | The text sent to the model. The system prompt holds the standing rules ("answer only from the context, cite pages, say *could not find* if it isn't there"). |
| **Citation** | A reference such as `[DANGCEM 2025 p.21]` telling the reader where a fact came from. In the app, citations link to the PDF page. |
| **Grounded / grounding** | An answer is grounded when every claim comes from the retrieved context. |
| **Hallucination** | A confident claim that is not in the sources (an invented figure, say). |
| **Refusal** | The model says it could not find the answer. Correct when the reports really don't contain it; a *false refusal* when they do. |
| **Pipeline** | The full chain from question to answer: filter → search → merge → rerank → generate. |

## 4. Reading PDFs and chunking

| Term | Meaning |
|---|---|
| **Text layer** | The hidden, selectable text inside a PDF. Some pages are only pictures of tables with no text layer, so nothing can be extracted without OCR. |
| **OCR** | Optical character recognition: reading text from an image of a page. |
| **PyMuPDF (`fitz`) / pdfplumber** | Python libraries that read text (and table layout) from PDFs. |
| **PDF page vs printed page** | Questions use the **PDF page number** (1 = first page of the file), not the number printed at the bottom of the page. |
| **Chunk** | A piece of a page's text, about 2,000 characters, stored and searched as one unit. |
| **Chunk size / overlap** | `CHUNK_SIZE = 2000`, `CHUNK_OVERLAP = 300`. Neighbouring chunks share 300 characters, so a sentence on a boundary is not cut in half everywhere. |
| **Layout-aware parsing** | Reading a page in visual blocks (columns, tables) rather than as one stream, and repeating section headings in each chunk. This made `chunks_layout.parquet` (2,214 chunks) and was experiment E2. |
| **Metadata** | Extra fields stored with each chunk: company, year, page. They make filtering and citations possible. |
| **Parquet** | A compact table file format (`.parquet`), read with pandas. |
| **`PASSAGE_CHARS`** | How many characters of each chunk the Stage 5 agent sees. Raised from the guide's 1,500 to 2,600 (M32) because 1,500 cut off figures, e.g. question 114's dividend. |

## 5. Embeddings and vector search

| Term | Meaning |
|---|---|
| **Embedding** | A list of numbers (a vector) that represents the meaning of a text. Similar meanings give vectors that point in similar directions. |
| **Embedding model / embedder** | The model that turns text into embeddings. Here `BAAI/bge-small-en-v1.5` (384 numbers per text). |
| **`QUERY_PREFIX`** | A short instruction bge models expect in front of a *question* (not in front of passages). It improves search quality. |
| **Cosine similarity / inner product** | How closely two vectors point the same way. With normalised vectors, the inner product equals the cosine. Higher = more similar. |
| **Normalise** | Scale a vector to length 1, so only its direction counts. |
| **Dense retrieval** | Search by embeddings (meaning). The opposite of sparse/keyword search like BM25. |
| **FAISS** | Facebook AI Similarity Search, a library that stores embeddings in an **index** and finds the nearest ones quickly. Files: `faiss_layout.index` (used), `faiss_layout_ft.index` (fine-tuned, not used). |
| **Index** | The stored, searchable structure: the FAISS file for vectors, or the BM25 word statistics. |
| **Top-k (`TOP_K = 5`)** | How many passages are kept and shown to the model. |

## 6. Better retrieval (Stage 3)

| Term | Meaning |
|---|---|
| **Metadata filter** | Search only the chunks of the company and year named in the question (experiment E3). |
| **Aliases** | Words that identify a company in a question: `zenith` → ZENITHBANK, `dangote` → DANGCEM, `stanbic`/`ibtc` → STANBIC. |
| **Year rule (Y / Y+1)** | A question about year Y also searches the Y+1 report, because that report prints year Y as the comparative. |
| **BM25** | A keyword ranking method. It scores a chunk by how often the question's words appear, weighting rare words more and long chunks slightly less. Strong on exact figures and line-item names. Library: `rank_bm25`. |
| **Tokenise** | Split text into units (words for BM25; sub-word pieces called *tokens* for LLMs). |
| **Hybrid search** | Running dense search and BM25 together and merging their results (experiment E4). |
| **RRF** | Reciprocal Rank Fusion: merges ranked lists using only each chunk's rank. Score = Σ 1/(k + rank) with `rrf_k = 60`. A chunk near the top of both lists wins. |
| **`hybrid_depth = 40`** | How many results each method contributes before merging. |
| **Reranker / cross-encoder** | A second, slower model that reads the question and each candidate passage *together* and scores how well they match. More accurate than embeddings, which look at each text separately. Here `BAAI/bge-reranker-base` (experiment E5). |
| **Rerank pool** | How many merged candidates the reranker re-scores: 40 in E5, 20 in the app to save CPU time (E12). |
| **Query decomposition** | Splitting a comparison question ("Compare A and B") into one search per company (experiment E6). |
| **`best_pipeline.json`** | Records the winning retrieval settings (E5) so later stages and the app use exactly the same pipeline. |

## 7. Language models and generation

| Term | Meaning |
|---|---|
| **Token** | The unit an LLM reads and writes, roughly ¾ of an English word. API prices are per million tokens. |
| **Input / output tokens** | Tokens sent to the model (prompt + context) and tokens it writes back. Output costs more. |
| **Context window** | The most tokens a model can take in one request. |
| **Qwen2.5-3B-Instruct** | A small open model (3 billion parameters) that runs on Colab's GPU. The generator in Stages 1–4. Its limits were the main answer-quality bottleneck (E5 → E11). |
| **Instruct model** | A model tuned to follow instructions and chat, as opposed to a raw "base" model. |
| **Parameters / weights** | The learned numbers inside a model. "3B" = 3 billion. |
| **4-bit quantisation** | Storing weights in 4 bits instead of 16 so a model fits in less GPU memory, with a small quality loss. Done with `bitsandbytes`. |
| **GPU / T4 / CPU** | A GPU runs models fast. Colab's free one is the NVIDIA T4. The HF Space and the Stage 5 agent run on CPU only, which works because the LLM is reached by API. |
| **Claude Haiku 5.5 (`claude-haiku-5-5`)** | Anthropic's small, low-cost model, used through the API: judge in Stage 2, agent in Stages 5–6, answer writer in E11. $0.10 / $0.50 per million input / output tokens. |
| **API / API key** | Calling a model over the internet. The key is a secret password for your account. It lives only in the Colab secret `ANTHROPIC_API_KEY` and the HF Space secret, never in a file. |
| **Effort** | A Claude setting (`low` … `max`) for how hard the model thinks. The project uses `medium`. |
| **Thinking blocks** | The model's reasoning steps, returned as separate parts of the response. The code reads only the text and tool-call parts. |
| **Temperature / greedy decoding** | How random the model's word choices are. Low or greedy = repeatable answers, which is what you want for evaluation. |

## 8. Evaluation (Stage 2)

| Term | Meaning |
|---|---|
| **Evaluation harness** | Code that runs every test question through the system and scores it automatically, so experiments can be compared. |
| **`questions.csv`** | The 74 test questions with reference answers, company, year and correct page. |
| **`questions_stage5.csv`** | 16 extra questions (ids 101–116) that need a calculation or a forecast, for the Stage 5 agent. |
| **Gold / reference answer** | The known correct answer and page for a question. |
| **`also_ok`** | Other pages that also contain the answer (e.g. the comparative in the next year's report). Retrieving them also counts as correct. |
| **`verified`** | `yes` once you have checked a question's answer and page against the PDF. Only verified questions are scored. |
| **Question type** | `lookup` (one figure), `comparison` (two companies or years), `narrative` (a description, e.g. strategy), `refusal` (not in the reports; the right answer is to refuse). |
| **dev / test split** | Dev questions may be looked at while improving the system; test questions are kept aside to check that gains are real. |
| **Held-out set** | Data kept out of tuning or training so it gives an honest score. |
| **Data leakage** | When test information sneaks into tuning or training, making scores look better than they are. |
| **Hit@k (hit@1, @3, @5, @10, @20)** | Share of questions whose correct page is in the top *k* retrieved chunks. **hit@5** is the headline retrieval score. |
| **MRR** | Mean Reciprocal Rank: the average of 1/(rank of the first correct chunk). 1.0 = always first, 0.5 = typically second. It rewards putting the right page high. |
| **Reachable** | Whether a question's page is in the index at all. Pages with no text layer are not. |
| **`PAGE_TOLERANCE`** | How many pages off still counts as a hit (0 = exact page). |
| **Comparison coverage** | For comparison questions, whether pages for *both* sides were retrieved. |
| **Hand grading** | You marking answers yourself (`E1_grades.csv`). Used to check the automatic judge. |
| **LLM-as-judge** | Using a model (Claude Haiku 5.5) to grade answers against the reference. |
| **Judge accuracy** | Share of answers the judge marks correct. |
| **Faithfulness** | Whether every claim in an answer is backed by the retrieved context. It catches hallucination even when the answer happens to be right. |
| **Judge agreement** | How often the judge agrees with your hand grades. It shows whether the judge can be trusted. |
| **Key figure found** | Whether the reference answer's main number appears in the model's answer. A cheap automatic check. |
| **Invalid citation / no citation** | A cited page that wasn't among the retrieved passages / an answer with no citation. |
| **Refusal accuracy / false refusals** | Share of `refusal` questions correctly refused / share of answerable questions wrongly refused. |
| **`experiments.csv`** | The results table, one row per experiment, written by `log_experiment()`. |
| **Experiment (E1, E2, …)** | One run of the evaluation with a single change, so its effect can be measured. Nothing is "saved" except settings and scores, apart from the fine-tuned embedder in Stage 4. |
| **Ablation** | Turning one component off or on to see what it contributes. The E-series works this way. |

## 9. Fine-tuning (Stage 4)

| Term | Meaning |
|---|---|
| **Fine-tuning** | Further training of an existing model on your own data so it suits your task better. |
| **Synthetic questions / pairs** | Questions written by an LLM for chunks of the reports, giving (question, passage) training pairs without hand-writing them. |
| **Contrastive learning** | Training embeddings so a question lands close to its own passage and far from others. |
| **MultipleNegativesRankingLoss** | The loss used for this (sentence-transformers). In each batch, every *other* passage acts as a wrong answer (an "in-batch negative"). |
| **Hard negative** | A wrong passage that looks very similar (same company, other year). Harder to tell apart, so more useful in training. A suggested idea, not done. |
| **Loss** | The number training tries to make smaller; lower = the model fits the training task better. |
| **Epoch / batch / step** | One pass over all training data / the group of pairs processed together / one update of the weights. |
| **Warm-up** | Starting with a small learning rate for the first steps (10% here, M26) so training is stable. |
| **Learning rate** | How big each weight update is. |
| **Overfitting** | Learning the training data's quirks (e.g. the synthetic question style) instead of the real task. The held-out pages vs E7 comparison checks for it. |
| **LoRA / QLoRA** | Fine-tuning a large model by training small added matrices (A and B) instead of all weights. QLoRA does it on a 4-bit model. Only set up in notebook 04 (M30), not trained. |
| **`models/bge-small-ngx`** | The fine-tuned embedder. Saved, but not used, because E8 did not beat E5. |

## 10. Agents and tools (Stage 5)

| Term | Meaning |
|---|---|
| **Agent** | An LLM that decides by itself which tools to call, reads their results and repeats until it can answer. |
| **Tool** | A Python function the agent may call. Here: `search_reports` (the E5 retrieval), `calculate` (safe arithmetic) and `forecast_price` (SARIMA price forecast). |
| **Tool call / tool result** | The agent's request to run a tool with given arguments / the output sent back to it. |
| **Agent loop** | Ask the model → run any tools it requests → send results back → repeat, up to a step limit, until it gives a final answer. |
| **JSON tool calling (E9)** | The model writes its tool requests as JSON text that our code parses. It can break when the JSON is malformed (`s5_json_errors`). |
| **Native tool use (E10)** | The API's built-in tool calling: tools are declared with a schema, and the model returns structured tool calls. No parsing errors. |
| **Tool schema** | A description of a tool's name, purpose and arguments, given to the model. |
| **`resolve_expected`** | Fills the forecast placeholders in `questions_stage5.csv` at run time with the forecast tool's actual output, so the answer key matches the tool. |
| **Stage 5 metrics (`s5_…`)** | `correct` (answer right overall), `numbers_ok` (expected figures present), `tools_ok` (needed tools used), `calc_used` (used `calculate` for maths), `maths_in_text` (did maths in its head instead — bad), `cited`, `right_page` (cited a correct page), `json_errors`, `llm_calls` (average per question), `cost_usd`. |

## 11. Forecasting

| Term | Meaning |
|---|---|
| **Time series** | Values recorded over time, here monthly share prices. |
| **ARIMA** | AutoRegressive Integrated Moving Average: predicts the next values from past values (AR), past errors (MA) and differences between periods (I). |
| **SARIMA** | ARIMA plus a **S**easonal part for patterns that repeat each year. Fitted with `statsmodels`. |
| **Forecast horizon** | How far ahead to predict, e.g. 3 months. Question 113 needed the 3rd month (Oct), not the 1st. |
| **Confidence interval** | The range the true value is likely to fall in. It widens the further ahead you forecast. |
| **Monthly resampling** | Turning daily prices into one value per month before fitting. |

## 12. Shipping the app (Stage 6)

| Term | Meaning |
|---|---|
| **Gradio** | A Python library for building simple web interfaces for ML models. The app uses `gr.Blocks` with a question box, answer, sources and a tool-call trace. |
| **`app.py`** | The web app file: the E5 retrieval, the three tools, the E10 agent and the interface. Notebook 06 imports this same file to test it (M45). |
| **Hugging Face (HF)** | A platform for sharing models and apps. |
| **HF Space** | A free hosted app on Hugging Face. This project's Space runs on CPU. |
| **Space secret / variable** | Private (`ANTHROPIC_API_KEY`) and public (`DAILY_BUDGET_USD`) settings of a Space, read by the app as environment variables. |
| **HF token (`HF_TOKEN`)** | A key with *write* permission that lets the notebook create and upload the Space. It is stored as a Colab secret. |
| **`huggingface_hub` / `HfApi`** | The Python library used to deploy: `create_repo`, `add_space_secret`, `upload_folder`, etc. |
| **YAML front matter** | The block between `---` lines at the top of the Space's `README.md` (sdk, sdk_version, app_file, …). It tells HF how to run the app. |
| **Daily spend cap** | The app stops calling the API once the day's estimated cost reaches `DAILY_BUDGET_USD` ($0.20), raising `BudgetExceeded`. It resets at midnight UTC. |
| **Static paths / PDF links** | `gr.set_static_paths` lets the app serve the report PDFs, so a citation opens the right page (`…#page=N`). |
| **`share=True`** | Gives a temporary public link to the app running inside Colab, for testing. |
| **Environment variable** | A named setting supplied by the system (e.g. `os.environ['ANTHROPIC_API_KEY']`) rather than written in code. |
| **Latency** | How long the user waits for an answer. A smaller rerank pool reduces it. |
| **README / demo video / CV bullet** | Stage 6's presentation pieces: the project write-up, a short recorded walkthrough, and a one-line achievement with real numbers. |

## 13. Tools, libraries and platforms

| Name | Used for |
|---|---|
| **Python / pandas / NumPy** | The language; tables (DataFrames); number arrays. |
| **Jupyter notebook (`.ipynb`)** | Code and explanations in cells. The project's notebooks run in Colab. |
| **sentence-transformers** | Loading and fine-tuning the bge embedder and reranker. |
| **transformers** | Loading Qwen and other Hugging Face models. |
| **PyTorch (`torch`)** | The deep-learning engine under the models. The app installs the CPU-only build. |
| **faiss-cpu** | Vector index (see FAISS). |
| **rank_bm25** | BM25 keyword search. |
| **anthropic** | The official Python SDK for calling Claude. |
| **statsmodels** | SARIMA forecasting. |
| **pyarrow** | Reads and writes Parquet files. |
| **`requirements.txt`** | The list of packages (and versions) to install. |
| **Colab secrets** | The key icon in Colab that stores keys privately; read with `userdata.get(...)`. |
| **git** | Version control for the local copy of the project. |

## 14. The experiments E1–E12

| Exp | Change | Headline result |
|---|---|---|
| **E1** | Baseline (Stage 1): fixed-size chunks, dense search, Qwen 3B | hit@5 0.500, judge 0.405 |
| **E2** | Layout-aware parsing + repeated headings | hit@5 0.544 |
| **E3** | + Metadata filters (company, year) | hit@5 0.574 |
| **E4** | + Hybrid BM25 (RRF) | hit@5 0.618 |
| **E5** | + Reranker (bge-reranker-base, pool 40) — **best retrieval** | hit@5 0.735, MRR 0.514, judge 0.486 |
| **E6** | + Split comparison questions by company | hit@5 0.735 (no gain) |
| **E7** | Fine-tuned embedder: dense + filters (compare with E3) | hit@5 0.676 |
| **E8** | Fine-tuned embedder in the best pipeline (compare with E5) | hit@5 0.721 (not kept) |
| **E9** | Agent with hand-written JSON tool calls (Claude Haiku 5.5) | Stage 5 correct 0.938 |
| **E10** | Agent with native tool calling (Claude Haiku 5.5) — **used in the app** | Stage 5 correct 1.000; judge 0.959 on the 74 questions |
| **E11** | E5 pipeline + Claude Haiku 5.5 as answer writer, no agent | judge 0.912 |
| **E12** | The app's retrieval with rerank pool 20 instead of 40 (Stage 6) | To be measured in notebook 06 |
