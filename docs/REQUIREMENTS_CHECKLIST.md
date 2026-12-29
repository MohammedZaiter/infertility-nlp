# Requirements checklist

Checked against all 4 pages of [the brief](brief/Infertility_NLP_Student_Project.pdf).
**Done** = built and run on the real data. **Partly** = built, but something is missing. **Not done** = no result yet.

## Task 1: comments

| Requirement | Status | Evidence or gap |
|---|---|---|
| Collect comments with Apify | Done | 2,421 comments from 230 videos |
| RoBERTa for English, an Arabic BERT for Arabic | Done | Twitter-RoBERTa and CAMeLBERT |
| VADER only as a comparison | Done | Agrees on 56% of 242 comments; the main model on 69% |
| Shares, net support, volume, reply depth per video | Partly | Replies were counted but not collected, so depth is only 0 or 1 |
| Hand-label about 10% and report accuracy and kappa | Partly | 242 comments labelled by AI, not by hand: accuracy 0.69, kappa 0.55 |
| Rules for emojis, sarcasm and unclear comments | Done | In the code and tested |

## Task 2: transcripts

| Requirement | Status | Evidence or gap |
|---|---|---|
| Whisper large-v3 | Done | 197 transcripts, about 46,000 words. Word error rate not measured |
| Speech and music gate | Done | Speech in 197 of 241 clips; the other 44 were skipped |
| Flag low-confidence Arabic | Done | 18 transcripts flagged for a person to check |
| Read text on screen (OCR) | Not done | Optional in the brief |

## Task 3: classifiers

| Requirement | Status | Evidence or gap |
|---|---|---|
| Approach A: fine-tuned encoder | Done | XLM-RoBERTa: 0.34 on content type, 0.31 on presenter type |
| Approach B: LoRA or QLoRA against few-shot, same model | Done | Content type 0.69 against 0.05. Presenter type 0.57 against 0.15 |
| Fixed split | Done | 171 / 37 / 38, no creator in two parts |
| Macro-F1 and agreement | Done | With 95% ranges, kappa and paired tests |
| Beat the zero-training baseline | Done | Both tasks, p at most 0.002 |
| Presenter type from text only | Done | The code refuses picture or appearance fields |
| Labels by the research team | **Not available** | Replaced by AI labels. An AI read 103 of them again; a person must still check them |

## Task 4: features and impact

| Requirement | Status | Evidence or gap |
|---|---|---|
| ESHRE needs, emotions, clinical terms, treatment stage | Done | Run on all 246 videos. Macro-F1 of the better method: 0.60 needs, 0.54 emotions, 0.48 stage. Clinical terms are not scored |
| Misinformation signal | Partly | Macro-F1 0.56, kappa 0.49. Sources of the 22 statements checked online, 5 corrected; a clinician must still approve them |
| Few-shot, then LoRA | Done | Same Qwen model, few-shot against QLoRA. Needs 0.11 to 0.37, emotions 0.23 to 0.33, stage 0.13 to 0.21, claims 0.35 to 0.26. Simple methods score higher |
| Evaluate on labelled test data | Partly | 65 test videos, labelled by AI |
| Search over ESHRE and WHO guidance (optional) | Done | Simple text search over the 22 statements |
| Answer at least one impact question | Done | Doctors against patients, see [reports/IMPACT_FINDINGS.md](../reports/IMPACT_FINDINGS.md) |

BERTopic is listed in the suggested tools. It was not used, because no task requires topic modelling.

## Grading

| Part | Weight | Where | Position today |
|---|---|---|---|
| Working code, repeatable pipeline | 30% | [src/](../src/infertility_nlp/), [tests/](../tests/) | Strong: 89 tests, one command, saved settings |
| Fine-tuned models, Tasks 3 and 4 | 25% | [results/](../results/) | Three QLoRA adapters are saved in [trained_models/](../trained_models/): two for Task 3, one for Task 4 |
| Evaluation report | 25% | [reports/EVALUATION_REPORT.md](../reports/EVALUATION_REPORT.md) | Complete for today's results; needs labels checked by people |
| Impact findings | 15% | [reports/IMPACT_FINDINGS.md](../reports/IMPACT_FINDINGS.md) | One question answered clearly, three with their limits |
| Data handling and ethics | 5% | [ETHICS_AND_DATA_HANDLING.md](ETHICS_AND_DATA_HANDLING.md) | Done, but **section 8 of the brief is missing from the PDF** |
