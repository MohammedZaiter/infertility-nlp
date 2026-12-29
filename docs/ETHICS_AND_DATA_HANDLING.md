# Ethics and data handling

The specification grades "data handling & ethics compliance" against **section 8**, but the PDF we received ends
at section 7. Section 8 should be confirmed with the supervisors. Until then, the pipeline enforces the one
rule the spec states explicitly (presenter type from text only) plus standard social-media-research
safeguards (AoIR Internet Research Ethics 3.0; GDPR data minimisation and pseudonymisation).

## Rules and where the code enforces them

| # | Rule | Enforcement in code |
|---|------|---------------------|
| 1 | **Presenter type is inferred from textual signals only** (transcript, bio, caption, account description). Never from faces, appearance, voice or any visual cue. *(spec, non-negotiable)* | `data/ethics.py::assert_text_only` is called at the start of Task 3. It **raises** if a configured input field is not on the approved text list, or if its name hints at visual or demographic data (`face`, `thumbnail`, `avatar`, `gender`, `age`…). A unit test checks this. No OCR is run; if it is added, it may read overlaid *text* only. No face or person detection exists anywhere in the code. |
| 2 | No demographic inference (gender, age, ethnicity) about creators or commenters. | No such model or feature exists. The forbidden-field gate above also blocks demographic columns. |
| 3 | **Pseudonymise** user handles before anything is stored. | Commenter and creator handles go through salted SHA-256 (`pseudonymise`) at ingestion (`io.load_videos`, `scrape.normalise_items`). Set your own salt in the `INFERTILITY_NLP_SALT` environment variable for a real study, and keep it secret. |
| 4 | **Mask PII inside free text** (mentions, e-mails, phone numbers, URLs). | `mask_pii` runs on captions, bios, transcripts and comment text at ingestion. |
| 5 | **Data minimisation**: collect only what the research questions need. | The scraper stores id, parent id, hashed author, text, likes, reply count and timestamp. Profile pictures, follower lists and locations are not stored. |
| 6 | **No re-identification and no verbatim quotes in outputs** that could be searched back to a person. | Reports show aggregates and model scores. Error-analysis CSVs stay inside `outputs/` for the team. Paraphrase any example before using it in a publication. |
| 7 | **Secrets never in code or config.** | The Apify token is read only from `APIFY_TOKEN` (env var or the Kaggle / Colab secret store). `.gitignore` excludes `.env`. |
| 8 | **Raw data stays private.** | `.gitignore` excludes all of `data/`, `outputs/` and the working folder `models/`. The only model files in the repository are the three trained adapters in `trained_models/`. Don't push the real data to a public repository. |
| 9 | **Human oversight of automated judgements.** | Sentiment is compared with a blind labelled sample (Task 1). So far an AI labelled it, so a check by a person is still open. Low-confidence and Arabic-dialect transcripts are flagged for manual checking (Task 2). Every misinformation verdict carries its guideline evidence ids. The guideline knowledge base is marked `verified_by_supervisor: false` until the clinical supervisor signs it off. |
| 10 | **Careful framing of health content.** | The misinformation feature is a *research signal*, not a verdict on a creator. Impact results are reported as associations, not causes, with confidence intervals and multiple-testing correction. |
| 11 | **Annotator blinding.** | Hand-label sheets never show the model's prediction (`validate.export_sample`). |

## The real dataset used in this project

- 246 public TikTok videos and 2,421 public comments, collected with Apify in December 2026.
- Only the sound track of each video is kept (small video file with the picture removed), for speech-to-text.
- All 246 reference labels were drafted by an AI model that read the caption and bio only. No face, voice or
  picture was used. A person must confirm them. The report states this next to the scores.
- `data/raw` holds public account names and links, so it is private. `data/processed` holds hashed names.
- The Kaggle datasets and notebook must stay private.

## Synthetic data

The demo dataset (`data/synthetic.py`) is entirely generated. It contains no real people, posts or handles.
Every synthetic file carries `is_synthetic = True`. Reports and figures produced from it are stamped
"SYNTHETIC DEMO DATA — not research findings".

## Open questions for the supervisors

1. Please share section 8 of the specification so this document can be aligned with it word for word.
2. Is there an ethics approval / IRB reference for the dataset that should be cited in the report?
3. Retention period for scraped comments, and who may access `data/raw`?
