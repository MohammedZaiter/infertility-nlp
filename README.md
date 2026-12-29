# Infertility on TikTok: an end-to-end NLP / LLM pipeline

An applied NLP / LLM project on infertility content on TikTok. It reproduces the research team's manual
judgements (content type, presenter type) automatically, extracts higher-level features (ESHRE
psychosocial needs, misinformation signal, emotions, clinical entities, patient-journey stage) and uses them
to answer impact questions about how this content is received by people experiencing infertility.

Team: Ali Tarhini, Mohammad Zaiter, Ali Khalil.

> **Data:** the team's 1,000 videos and gold labels were not available, so we collected our own 246 videos and
> 2,421 comments. The data is private and is not stored with the code. `demo-data` makes synthetic files for a
> quick try-out; never report results from those. See [Running on the real data](#running-on-the-real-data).

**The results are preliminary.** All reference labels were made by AI and no person has checked them.

## Where to look

| To see | Open |
|---|---|
| The story in 27 slides, with speaker notes | [docs/presentation/Infertility_on_TikTok.pptx](docs/presentation/Infertility_on_TikTok.pptx) |
| Every result as an interactive dashboard, with a live try-out | [app/dashboard.py](app/dashboard.py): see [Dashboard](#dashboard) for the two commands that start it |
| Scores for every model and task | [reports/EVALUATION_REPORT.md](reports/EVALUATION_REPORT.md) ([PDF](reports/EVALUATION_REPORT.pdf)) |
| What the impact analysis found | [reports/IMPACT_FINDINGS.md](reports/IMPACT_FINDINGS.md) ([PDF](reports/IMPACT_FINDINGS.pdf)) |
| Each requirement of the brief, with status and evidence | [docs/REQUIREMENTS_CHECKLIST.md](docs/REQUIREMENTS_CHECKLIST.md) |
| The brief itself | [docs/brief/Infertility_NLP_Student_Project.pdf](docs/brief/Infertility_NLP_Student_Project.pdf) |
| Privacy and ethics rules, and where the code enforces them | [docs/ETHICS_AND_DATA_HANDLING.md](docs/ETHICS_AND_DATA_HANDLING.md) |
| Raw score tables, confusion tables and impact results | [results/](results/) |
| The three QLoRA adapters for Qwen2.5-1.5B-Instruct | [trained_models/](trained_models/) |
| The 22 medical statements a clinician must still approve | [docs/clinical_review/GUIDELINES_TO_CHECK.xlsx](docs/clinical_review/GUIDELINES_TO_CHECK.xlsx) |

A good reading order: the slides, then the dashboard, then the evaluation report, then the code.

## Repository layout

```
README.md  pyproject.toml
configs/config.yaml            all settings (paths, labels, models, hyper-parameters)
src/infertility_nlp/
  pipeline.py                  CLI: demo-data | prepare | task1 | task2 | task3 | task4 | check-labels | report | all
  config.py  evaluation.py  llm.py
  data/                        io (loading/validation), ethics, splits, synthetic
  task1_comments/              scrape, text, sentiment, aggregate, validate
  task2_transcribe/            gate, transcribe
  task3_classify/              baselines, encoder, run, second_reading
  task4_features/              lexicons, claims, extract, impact, gap_check
  reporting/                   plots, report
app/dashboard.py               Streamlit dashboard over the saved results, with a live try-out page
tests/                         89 tests
tools/
  collect_tiktok.py            links -> videos.csv, label sheet and sound files
  label_workbook.py            label sheets and the clinical review workbook
  make_kaggle_zip.py           packs the code for the Kaggle notebooks
  presentation/                rebuilds the slides from a finished run
notebooks/
  kaggle_gpu_run.ipynb         full-size GPU run
  kaggle_task4_only.ipynb      only the Task 4 language model, from finished results
knowledge/guidelines.jsonl     RAG corpus for the misinformation feature (needs clinical sign-off)
docs/                          brief, requirements checklist, ethics, slides, clinical review sheet
reports/                       evaluation report and impact findings (md + pdf), figures/
results/                       task1/ … task4/: saved results of the real-data run
trained_models/                lora_content_type, lora_presenter_type, lora_task4_extractor
```

Two kinds of folders sit side by side:

| Kept in the repository | Made by a run, never committed |
|---|---|
| `results/`: the real-data run, as submitted | `outputs/`: what the pipeline writes (`task1/` … `task4/`, `reports/`, `figures/`) |
| `reports/`: the report and figures of that run | `data/`: raw, processed and annotation files |
| `trained_models/`: the adapters of that run | `models/`: adapters and encoders the pipeline trains |

A new run never touches the left column. To publish a new run, copy `outputs/task*` to `results/`,
`outputs/reports` and `outputs/figures` to `reports/`, and `models/lora_*` to `trained_models/`.

## Architecture

```mermaid
flowchart LR
  subgraph Inputs
    V[videos.csv<br/>caption · bio · hashtags · engagement]
    G[gold_labels.csv<br/>content & presenter type]
    M[data/media/*.mp4]
  end
  V & G --> P[prepare<br/>clean · pseudonymise · fixed split]
  P --> T1[Task 1<br/>Apify comments → sentiment<br/>twitter-roberta / CAMeLBERT]
  M --> T2[Task 2<br/>Silero-VAD music gate → Whisper large-v3<br/>confidence & hallucination flags]
  T2 --> T3[Task 3<br/>majority · keywords · TF-IDF<br/>encoder fine-tune · few-shot LLM · LoRA LLM]
  P --> T3
  T2 --> T4[Task 4 features<br/>needs · emotion · journey · NER<br/>claims + RAG over guidelines]
  T1 --> I[Impact analysis<br/>Q1–Q4, robust regression,<br/>effect sizes, BH correction]
  T4 --> I
  T3 & I --> R[EVALUATION_REPORT.md + figures]
```

Each stage reads and writes plain files (`data/processed/`, `outputs/`), so any stage can be re-run on its own.

## Quick start (CPU laptop)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\pip install -e ".[ml,dev]"
.\.venv\Scripts\python -m infertility_nlp.pipeline demo-data          # synthetic look-alike data
.\.venv\Scripts\python -m infertility_nlp.pipeline all --fast --llm   # every stage + report
.\.venv\Scripts\python -m pytest                                      # 89 tests
```

The report lands in `outputs/reports/EVALUATION_REPORT.md` and the figures in `outputs/figures/`.
For the full-size models (Whisper large-v3, XLM-R, QLoRA on Qwen2.5-1.5B), use
[`notebooks/kaggle_gpu_run.ipynb`](notebooks/kaggle_gpu_run.ipynb) on a free Kaggle T4.
If Hugging Face downloads stall at 0 bytes, set `HF_HUB_DISABLE_XET=1`.

### Dashboard

A Streamlit app shows the saved results of the real-data run: one page per task, the impact findings, the
requirements checklist, and a **Try it** page that runs the word-list features and the guideline search on any
text you type. It reads only `results/`, `reports/`, `docs/` and `knowledge/`, so it needs no GPU and no private data.

```powershell
.\.venv\Scripts\pip install -e ".[app]"
.\.venv\Scripts\streamlit run app/dashboard.py
```

| Page | Shows |
|---|---|
| Overview | Headline numbers, a clickable pipeline diagram, the main results, downloads of the reports and slides |
| Task 1 to Task 4 | Scores, charts and confusion tables of each task |
| Impact | The doctors-against-patients finding, its limits, and the other three questions |
| Requirements | Every requirement of the brief with its status, as a table you can filter |
| Try it | A caption or comment you type, analysed live with the matched words highlighted |

It opens at `http://localhost:8501`. Each page has its own address, for example `http://localhost:8501/impact` or
`http://localhost:8501/try-it`. On the overview, choose a pipeline stage to see what it does; on the Task 3 page,
click a bar to see where that model is wrong.

### Useful flags

| Flag | Meaning |
|---|---|
| `--fast` | CPU settings: DistilRoBERTa, shorter sequences, LLM limited to 240 train / 90 eval items, 1 epoch |
| `--models majority keyword tfidf_lr encoder llm_fewshot llm_lora` | choose the Task 3 models |
| `--llm` | Task 4: add the few-shot and LoRA LLM extractors |
| `--scrape` | Task 1: scrape comments with Apify (set `APIFY_TOKEN` first) |
| `--set key.sub=value …` | override any value in `configs/config.yaml` |

### Running on Kaggle

Both notebooks expect the code as a zip with `pyproject.toml` inside. Build it from the repository root:

```powershell
python tools/make_kaggle_zip.py        # writes infertility_nlp_project.zip (code only, no results or data)
```

Upload it as a private Kaggle dataset, as the first cell of each notebook describes.

## Running on the real data

1. Put `videos.csv` and `gold_labels.csv` (CSV/XLSX/JSON) in `data/raw/`. Common Apify and annotation column
   names are mapped automatically. Otherwise, add a `data.column_map` entry to `configs/config.yaml`.
2. Optional: put `<post_id>.mp4` files (sound is enough) in `data/media/` for transcription, and comments in
   `data/raw/comments.csv` (or use `--scrape` with `APIFY_TOKEN` set).
3. `python -m infertility_nlp.pipeline all` (or the Kaggle notebook).
4. **Human-in-the-loop** (required before trusting outputs):
   - fill `manual_label` in `data/annotation/comment_sentiment_sample.csv` (~10% of comments, blind to the
     model), then re-run `task1` to get accuracy / κ;
   - fill `data/annotation/task4_gold_sample.csv` (needs, emotions, journey, credibility), then re-run `task4`;
   - check transcripts with `needs_manual_check = True`;
   - have the clinical supervisor review `knowledge/guidelines.jsonl` and set `verified_by_supervisor`.

## How each requirement is met

Paths in this table are inside `src/infertility_nlp/`.

| Spec requirement | Implementation |
|---|---|
| **T1** Apify TikTok Comments Scraper for assigned Post IDs | `task1_comments/scrape.py`: batched, retried, resumable, handles pseudonymised at ingestion |
| T1 twitter-roberta (EN), Arabic BERT (AR); VADER only as comparison | `task1_comments/sentiment.py`: language routing, CAMeLBERT-DA sentiment for Arabic, VADER + domain lexicon as baselines |
| T1 per-video: pos/neg/neutral shares, net supportiveness, volume, reply depth | `task1_comments/aggregate.py` (`net_support = (pos − neg) / clear comments`, thread-depth walk with cycle guard) |
| T1 validate on ~10% hand-labelled sample (accuracy / κ) | `task1_comments/validate.py`: stratified blind sheet → accuracy, macro-F1 + CI, Cohen's κ, confusion matrix |
| T1 emojis, sarcasm, per-comment rating, "unclear" | emoji polarity table, sarcasm cues override positive predictions, `is_unclear` |
| **T2** Whisper large-v3 + voice-activity/music gate | `task2_transcribe/`: Silero VAD (heuristic 4 Hz-modulation fallback) before faster-whisper, `condition_on_previous_text=False` |
| T2 flag low-confidence Arabic dialect | `quality_flags`: low log-prob, high no-speech prob, compression ratio / repeated n-grams / boilerplate phrases, Arabic language-prob check |
| **T3 A** encoder fine-tuning, two tasks | `task3_classify/encoder.py`: class-weighted loss, early stopping on val macro-F1; `xlm-roberta-base` on the GPU |
| T3 B LoRA/QLoRA small LLM vs few-shot of the same model | `llm.py` + `task3_classify/run.py`: same Qwen base, few-shot vs LoRA (4-bit NF4 on GPU), label scoring so outputs are always valid labels |
| T3 fixed split, macro-F1, agreement, beat zero-training baseline | `data/splits.py` (persisted, no creator in two parts); macro-F1 with bootstrap CI, κ, per-class, per-language, confusion matrices, McNemar tests vs baselines |
| **Ethics** presenter type from text only | `ethics.assert_text_only` raises on visual/demographic fields; see [docs/ETHICS_AND_DATA_HANDLING.md](docs/ETHICS_AND_DATA_HANDLING.md) |
| **T4** ESHRE need tagging (multi-label) | rules → supervised → few-shot LLM → LoRA LLM; per-label F1 / κ |
| T4 misinformation signal + optional RAG | `task4_features/claims.py`: claim detection, TF-IDF retrieval over 22 guideline statements (WHO/ESHRE/ASRM/NICE), contradicted/supported/unverifiable with evidence ids |
| T4 fine-grained emotion, clinical NER, journey stage | `lexicons.py` gazetteer with surface-form normalisation (Femara→letrozole, in vitro→IVF…), emotion & journey extractors |
| T4 baseline → fine-tune → evaluate on held-out gold | `extract.py`: persisted gold-train/gold-test split, selection by 5-fold CV on gold-train only |
| T4 impact questions | `impact.py`: Q1–Q4 with Cliff's δ, bootstrap CIs, Mann–Whitney, HC3-robust OLS with controls, Benjamini–Hochberg |
| Reproducible, documented pipeline | single CLI, seeded, config-driven, checkpointed stages, 89 tests (unit + end-to-end + tiny-model smoke tests) |

## Validating the analysis with planted effects

The synthetic generator plants four known effects (E1–E4 in `data/synthetic.py`). Getting them back out is a
correctness test of the whole chain: extraction → aggregation → statistics. An early run did **not** recover
them. That exposed two generator bugs (gold labels not grounded in the text; an effect planted on the wrong
construct). After fixing those, all four effects are recovered and survive BH correction.

## Known limitations

- Synthetic text is templated, so lexicon-based components (sentiment lexicon, comment need tagger) look
  far better on it than they will on real comments. Their real accuracy has to come from the hand-labelled
  samples.
- Impact results are observational associations, not causal effects. Engagement is a snapshot at scrape time.
- On CPU the LLM runs use Qwen2.5-0.5B on a subset (`--fast`); the GPU notebook runs the full configuration.
- Section 8 of the spec (ethics rules) was missing from the PDF; the assumptions are listed in the ethics doc.
