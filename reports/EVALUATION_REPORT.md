# Infertility on TikTok: evaluation report

Ali Tarhini, Mohammad Zaiter, Ali Khalil.

## Summary

**Status: all four tasks have been run and scored. All labels were made by AI.** The models were trained on the caption, the bio and the Whisper transcript
of 246 real videos. All models are scored on the same 38 test videos.

- **The fine-tuned LLM has the best score on both tasks.** Qwen2.5 1.5B with QLoRA reached macro-F1 0.69 on content type and
  0.57 on presenter type, with accuracy 0.84 on both.
- **It clearly beats every model that was not trained** (p at most 0.002 on both tasks).
- **Its lead over TF-IDF is not proven.** On presenter type it fixes 5 answers and breaks none (p = 0.06). On content type it
  fixes 7 and breaks 4 (p = 0.55).
- **XLM-RoBERTa performs about as well as TF-IDF:** 0.34 on content type and 0.31 on presenter type.
- **Doctors receive less supportive comments than patients.** The gap remains after adjusting for language, needs and
  views (-0.30 on a scale from -1 to 1, 95% range -0.47 to -0.13).
- **Task 4:** training on 85 videos beats word rules on emotions (0.54 against 0.31) and on claim quality (0.56 against 0.38). Rules
  are better on treatment stage (0.48 against 0.39). On needs they are equal (0.60 and 0.59).
- **Fine-tuning the LLM did not win on Task 4.** QLoRA beats few-shot on needs, emotions and stage, but not on claims. The simple
  methods are better than both on all four.
- **Comment sentiment:** the main model agrees with 69% of 242 labelled comments (kappa 0.55). VADER reaches 56% (0.31).

**The main weakness:** every reference label in this project was made by an AI model, and no person has checked them. This
covers the 246 video labels, the 242 comments and the 150 Task 4 videos. Scores show agreement with an AI, not with an expert.

## Why this dataset

The brief describes 1,000 videos labelled by the research team. We did not receive them, so we collected our own with Apify,
the tool named in the brief. We used eight hashtags on infertility, IVF, trying to conceive, PCOS and endometriosis, in
English and Arabic. That gave 315 rows. After removing duplicates and other languages, 270 videos were left, and 246 of
them could be labelled from their text.

This set fits the question, covers both languages and has every field the tasks need. Its limits: hashtag search favours
popular and recent videos, and it is a quarter of the planned size.

## Why this split

The split is 171 training, 37 validation and 38 test videos (about 70/15/15). It is balanced by content type and **no
creator appears in two parts**. Our first split was random, and 17 of its 37 test videos came from creators the model had
already seen. A model could then recognise a bio instead of learning the task.

## What was compared, and why

| Model | Learns from our labels? | Reason |
|---|---|---|
| Majority class | No | The floor any model must beat |
| Keyword rules | No | Baseline without training |
| TF-IDF + logistic regression | Yes | Cheap, and strong on small data |
| XLM-RoBERTa base (approach A) | Yes, all weights | Reads English and Arabic |
| Qwen2.5 1.5B, few-shot | No | What the LLM knows without training |
| Qwen2.5 1.5B, QLoRA (approach B) | Yes, small adapters | Shows the effect of fine-tuning on the same model |

We lead with macro-F1 because two classes hold 80% of the videos. Accuracy would reward a model that ignores the rest.

## Transcripts

The speech detector found speech in 197 of 241 clips, and Whisper large-v3 transcribed all 197: 100 in Arabic, 95 in English
and 2 marked as other languages. That is about 46,000 words. 18 transcripts are flagged for a person to check. We did not
measure word error rate, because there is no human transcript to compare with.

The run itself flagged 67 transcripts. Most were normal Arabic speech: the repeat check counted bytes, and an Arabic letter
takes two. We corrected the check and applied it to the saved transcripts. This changed the flags only, not the text or any
score.

## Error analysis

- **"Other" is never found.** The QLoRA model reads 4 of the 5 "other" test videos as patient and 1 as doctor. The class is a
  catch-all with no wording of its own.
- **Emotional support is missed.** Both test videos were wrong: one was read as a personal story, one as medical education.
- **Rare classes cannot be judged.** Humor, lifestyle, coach and clinic have one test video each. Getting humor and
  lifestyle right is a large part of the 0.69, and its 95% range is wide (0.30 to 0.81).
- **The few-shot result is fragile.** With two examples per class and transcripts, the LLM answered "promotion" for 35 of 38
  videos and scored 0.05. In an earlier short test with one example per class and no transcripts it scored 0.29. The gain from
  fine-tuning is real, but its exact size depends on the prompt.
- **On Task 4 the LLM had too little to learn from.** It must write a full answer with four parts, after 85 training videos.
  For treatment stage and claims its agreement is close to chance (kappa 0.07 and 0.03). It never found a behavioural or relational
  need. It was the best model on two single labels: grief (0.71, 8 test videos) and emotional needs (0.68, 25 test videos). An answer
  that cannot be read counts as empty; this run did not record how often that happened.
- **Neutral questions are scored as negative.** This is the most common sentiment error: 33 of the 99 neutral comments in the
  labelled sample. The model is weaker in Arabic (59% agreement) than in English (77%).

## How the labels were made

| Labels | Number | Made by | How |
|---|---|---|---|
| Content and presenter type | 246 | AI | From caption and bio. Used for training and testing |
| Second reading of these | 103 | AI (Claude) | From caption, bio and transcript, without showing the first label. Used only to check stability |
| Comment sentiment | 242 | AI (Claude) | Each comment read on its own |
| Task 4 needs, emotions, stage, claims | 150 | AI (Claude) | From transcript and caption. For long texts only the first 950 and last 300 characters were read |

The second reading kept the content type in 68 of 86 videos and the presenter type in 81 of 86. On the 38 test videos the numbers are 36
and 37. An AI agreeing with an AI shows that the labels are stable. It does not show that they are right.

"Misleading" was used when a video contradicts a guideline or strong evidence, or promises a cure or effect without support.

## The medical statements

The claim checker uses 22 statements from guidelines. We compared each with online sources, mostly search summaries and not the
full guideline texts. 12 were supported, 5 were corrected, 3 were supported in part and 2 could not be confirmed. The largest
correction: our text said embryo glue is not recommended, while ESHRE recommends it. The result and link for each statement are in
`knowledge/guidelines.jsonl`. A clinician still has to approve them.

## Two errors we found in our own analysis

- One video has no clear language. A model with one group per language fits that video perfectly, which breaks the formula for the
  p-value. The doctor and patient gap gave p = 0.0006 on one computer and p = 1.0 on another. We now leave such a video out of the
  regression. The gap stays -0.30, p < 0.001.
- The choice between rules and trained models came from one split into five parts, and it differed between computers. It now uses ten
  repeated splits that are the same everywhere. The test scores did not change.

The rest of this report is generated by the pipeline from the result files.

---
## Detailed results
_Generated 2026-12-28 by `python -m infertility_nlp.pipeline report`._

## 1. Data and split
- Videos with gold labels: **246**; split: {'train': 171, 'test': 38, 'val': 37} (stratified on `content_type`, fixed in `data/processed/splits.csv`).
- Reference labels made by: {'ai': 246}.
- **Limitation:** 246 of 246 reference labels were drafted by an AI model from the caption and bio only and were not confirmed by a person. For these, scores measure agreement with that AI, not with an expert.
- `content_type` distribution: {'medical_education': 100, 'personal_story': 98, 'emotional_support': 15, 'promotion': 13, 'lifestyle_tips': 13, 'humor_entertainment': 7}
- `presenter_type` distribution: {'patient': 104, 'doctor': 86, 'other': 20, 'coach': 19, 'clinic_brand': 17}
- Language: {'en': 139, 'ar': 106, 'und': 1}

## 2. Task 1 — comment sentiment
- Comments classified: **2421** with backend **transformer**; languages {'en': 1400, 'ar': 961, 'und': 60}.
- Label distribution: {'positive': 0.342, 'negative': 0.3358, 'neutral': 0.309, 'unclear': 0.0132}

Agreement with a ~10% sample of comments (n = 242), labelled by an AI model (Claude), not by a person:

| model | n | accuracy | macro_f1 | macro_f1_lo | macro_f1_hi | kappa |
|---|---|---|---|---|---|---|
| main:transformer | 242 | 0.694 | 0.521 | 0.481 | 0.563 | 0.546 |
| baseline:lexicon | 242 | 0.620 | 0.388 | 0.343 | 0.431 | 0.384 |
| baseline:vader | 242 | 0.558 | 0.399 | 0.350 | 0.450 | 0.306 |

Main model by language:

| language | n | accuracy | macro_f1 | kappa |
|---|---|---|---|---|
| ar | 91 | 0.593 | 0.605 | 0.401 |
| en | 146 | 0.774 | 0.573 | 0.655 |

VADER is kept only as the weak lexicon baseline required by the spec.

![sentiment by content](figures/task1_sentiment_by_content.png)

## 3. Task 2 — transcription
- Media files processed: 241 (source {'whisper': 241}); speech gate: {'speech': 197, 'no_speech': 44}.
- Flagged for manual check: 18; hallucination patterns: 9.

## 4. Task 3 — content-type and presenter-type classifiers
Test-set results (macro-F1 with 95% bootstrap CI; κ = Cohen's kappa vs the reference labels):

| task | model | n | accuracy | macro_f1 | macro_f1_lo | macro_f1_hi | kappa |
|---|---|---|---|---|---|---|---|
| content_type | llm_lora | 38 | 0.842 | 0.686 | 0.301 | 0.807 | 0.749 |
| content_type | tfidf_lr | 38 | 0.763 | 0.358 | 0.243 | 0.461 | 0.604 |
| content_type | encoder | 38 | 0.737 | 0.343 | 0.246 | 0.451 | 0.581 |
| content_type | keyword | 38 | 0.474 | 0.306 | 0.096 | 0.359 | 0.136 |
| content_type | majority | 38 | 0.421 | 0.099 | 0.069 | 0.122 | 0.000 |
| content_type | llm_fewshot | 38 | 0.105 | 0.055 | 0.009 | 0.105 | 0.036 |
| presenter_type | llm_lora | 38 | 0.842 | 0.566 | 0.338 | 0.589 | 0.728 |
| presenter_type | tfidf_lr | 38 | 0.711 | 0.316 | 0.262 | 0.361 | 0.513 |
| presenter_type | encoder | 38 | 0.684 | 0.309 | 0.248 | 0.356 | 0.488 |
| presenter_type | keyword | 38 | 0.579 | 0.216 | 0.143 | 0.285 | 0.204 |
| presenter_type | llm_fewshot | 38 | 0.474 | 0.153 | 0.123 | 0.177 | 0.157 |
| presenter_type | majority | 38 | 0.500 | 0.133 | 0.102 | 0.159 | 0.000 |

![model comparison](figures/task3_model_comparison.png)

By language (subsets with ≥ 10 test items):

| task | model | subset | n | macro_f1 | kappa |
|---|---|---|---|---|---|
| content_type | majority | lang=ar | 19 | 0.203 | 0.000 |
| content_type | majority | lang=en | 19 | 0.068 | 0.000 |
| content_type | keyword | lang=ar | 19 | 0.194 | -0.047 |
| content_type | keyword | lang=en | 19 | 0.396 | 0.139 |
| content_type | tfidf_lr | lang=ar | 19 | 0.342 | 0.301 |
| content_type | tfidf_lr | lang=en | 19 | 0.344 | 0.283 |
| content_type | encoder | lang=ar | 19 | 0.324 | 0.354 |
| content_type | encoder | lang=en | 19 | 0.365 | 0.424 |
| content_type | llm_fewshot | lang=ar | 19 | 0.119 | 0.053 |
| content_type | llm_fewshot | lang=en | 19 | 0.000 | 0.000 |
| content_type | llm_lora | lang=ar | 19 | 0.599 | 0.639 |
| content_type | llm_lora | lang=en | 19 | 0.851 | 0.703 |
| presenter_type | majority | lang=ar | 19 | 0.087 | 0.000 |
| presenter_type | majority | lang=en | 19 | 0.221 | 0.000 |
| presenter_type | keyword | lang=ar | 19 | 0.171 | 0.064 |
| presenter_type | keyword | lang=en | 19 | 0.367 | 0.517 |
| presenter_type | tfidf_lr | lang=ar | 19 | 0.280 | 0.199 |
| presenter_type | tfidf_lr | lang=en | 19 | 0.227 | 0.156 |
| presenter_type | encoder | lang=ar | 19 | 0.183 | 0.000 |
| presenter_type | encoder | lang=en | 19 | 0.234 | 0.269 |
| presenter_type | llm_fewshot | lang=ar | 19 | 0.133 | 0.101 |
| presenter_type | llm_fewshot | lang=en | 19 | 0.219 | 0.087 |
| presenter_type | llm_lora | lang=ar | 19 | 0.429 | 0.608 |
| presenter_type | llm_lora | lang=en | 19 | 0.734 | 0.635 |

**content_type** — best model: `llm_lora` (train/val/test = 171/37/38).
- McNemar llm_lora_vs_majority: fixes 16, breaks 0, p = 3.1e-05
- McNemar llm_lora_vs_keyword: fixes 14, breaks 0, p = 0.00012
- McNemar llm_lora_vs_llm_fewshot: fixes 29, breaks 1, p = 5.8e-08
- McNemar llm_lora_vs_tfidf_lr: fixes 7, breaks 4, p = 0.55
- Encoder validation macro-F1 by epoch: 0.096, 0.166, 0.228, 0.239, 0.228, 0.279, 0.342, 0.324, 0.312
- LoRA training loss: 0.148 → 0.040

![confusion content_type](figures/task3_confusion_content_type.png)

Most frequent confusions (gold → predicted): emotional_support → personal_story (1); emotional_support → medical_education (1); personal_story → lifestyle_tips (1)

Most indicative TF-IDF features per class (sanity check that the model reads sensible cues):

| label | top features |
|---|---|
| emotional_support | رحلة, may |
| humor_entertainment | pcos pcosproblems, girly, ivfjourney ivf, ttcjourney infertility, infertility |
| lifestyle_tips | sugar, insulin, blood, resistance, insulin resistance, better |
| medical_education | الجنين, الأجنة, البويضات, بعد, المنوي |
| personal_story | was, year, user, mama, ttcjourney ttccommunity, just |
| promotion | أفضل, url, الخصوبة |

**presenter_type** — best model: `llm_lora` (train/val/test = 171/37/38).
- McNemar llm_lora_vs_majority: fixes 13, breaks 0, p = 0.00024
- McNemar llm_lora_vs_keyword: fixes 10, breaks 0, p = 0.002
- McNemar llm_lora_vs_llm_fewshot: fixes 14, breaks 0, p = 0.00012
- McNemar llm_lora_vs_tfidf_lr: fixes 5, breaks 0, p = 0.062
- Encoder validation macro-F1 by epoch: 0.115, 0.312, 0.448, 0.459, 0.441, 0.459
- LoRA training loss: 0.927 → 0.017

![confusion presenter_type](figures/task3_confusion_presenter_type.png)

Most frequent confusions (gold → predicted): other → patient (4); clinic_brand → doctor (1); other → doctor (1)

Most indicative TF-IDF features per class (sanity check that the model reads sensible cues):

| label | top features |
|---|---|
| clinic_brand | المبايض, حمل, tips |
| coach | pcos, pmos, pcos pmos, helping, pcosproblems, your pcos |
| doctor | المجهري, أجنة, الحقن, ممكن, الأجنة, الحقن المجهري |
| other | how, تأخر الحمل |
| patient | infertility, was, but, ttcjourney, ttc, wife |

**Second reading of the labels.** 103 videos (all test videos and all flagged ones) were read again without showing the first label, this time with the transcript. Made by an AI model (Claude), like the first. 9 were left out because their text says too little. This checks consistency. It is **not** a check by a person.

| task | videos | n | same label | agreement | kappa |
|---|---|---|---|---|---|
| content_type | all | 86 | 68 | 0.791 | 0.702 |
| content_type | test | 38 | 36 | 0.947 | 0.916 |
| presenter_type | all | 86 | 81 | 0.942 | 0.914 |
| presenter_type | test | 38 | 37 | 0.974 | 0.959 |

Macro-F1 of the saved test predictions on both label sets:

| task | model | first labels | second labels |
|---|---|---|---|
| content_type | llm_lora | 0.686 | 0.702 |
| content_type | tfidf_lr | 0.358 | 0.372 |
| content_type | encoder | 0.343 | 0.262 |
| content_type | keyword | 0.306 | 0.310 |
| content_type | majority | 0.099 | 0.103 |
| content_type | llm_fewshot | 0.055 | 0.053 |
| presenter_type | llm_lora | 0.566 | 0.560 |
| presenter_type | tfidf_lr | 0.316 | 0.320 |
| presenter_type | encoder | 0.309 | 0.313 |
| presenter_type | keyword | 0.216 | 0.211 |
| presenter_type | llm_fewshot | 0.153 | 0.148 |
| presenter_type | majority | 0.133 | 0.129 |

## 5. Task 4 — feature extraction
Reference sample labelled by an AI model (Claude), not by a person: 85 videos to train, 65 held out to test, no creator in both. Macro-F1 and mean κ; needs and emotions are averaged over their four labels:

| target | model | f1 | kappa | support |
|---|---|---|---|---|
| claim_credibility | supervised | 0.565 | 0.492 | 65 |
| claim_credibility | rules | 0.382 | 0.049 | 65 |
| claim_credibility | llm_fewshot | 0.350 | 0.069 | 65 |
| claim_credibility | llm_lora | 0.257 | 0.032 | 65 |
| emotions | supervised | 0.537 | 0.461 | 36 |
| emotions | llm_lora | 0.328 | 0.235 | 36 |
| emotions | rules | 0.305 | 0.225 | 36 |
| emotions | llm_fewshot | 0.232 | 0.038 | 36 |
| eshre_needs | rules | 0.598 | 0.409 | 80 |
| eshre_needs | supervised | 0.594 | 0.435 | 80 |
| eshre_needs | llm_lora | 0.373 | 0.256 | 80 |
| eshre_needs | llm_fewshot | 0.106 | 0.014 | 80 |
| journey_stage | rules | 0.480 | 0.403 | 65 |
| journey_stage | supervised | 0.392 | 0.266 | 65 |
| journey_stage | llm_lora | 0.211 | 0.065 | 65 |
| journey_stage | llm_fewshot | 0.127 | -0.066 | 65 |

F1 per label (support = positive test videos):

| target | label | support | llm_fewshot | llm_lora | rules | supervised |
|---|---|---|---|---|---|---|
| emotions | anxiety | 3 | 0.083 | 0.000 | 0.400 | 0.500 |
| emotions | coping | 7 | 0.143 | 0.182 | 0.200 | 0.500 |
| emotions | grief | 8 | 0.267 | 0.706 | 0.154 | 0.500 |
| emotions | hope | 18 | 0.435 | 0.424 | 0.467 | 0.650 |
| eshre_needs | behavioural | 13 | 0.000 | 0.000 | 0.643 | 0.435 |
| eshre_needs | cognitive | 36 | 0.105 | 0.810 | 0.744 | 0.853 |
| eshre_needs | emotional | 25 | 0.129 | 0.681 | 0.605 | 0.588 |
| eshre_needs | relational | 6 | 0.190 | 0.000 | 0.400 | 0.500 |

![extractors](figures/task4_extractor_comparison.png)

Rules or supervised, chosen per target by 5-fold CV (10 repeats) on the gold-train part only: `{'need_behavioural': 'rules', 'need_relational': 'supervised', 'need_emotional': 'supervised', 'need_cognitive': 'supervised', 'emo_grief': 'supervised', 'emo_hope': 'supervised', 'emo_anxiety': 'rules', 'emo_coping': 'rules', 'journey_stage': 'supervised', 'claim_credibility': 'supervised'}`

## 6. Impact analysis
Videos analysed: 246 (205 with ≥ 5 comments for audience outcomes).

**Q1. Do emotional-support videos attract more supportive audiences than cognitive/educational ones?**
- Net supportiveness: emotional (not cognitive) mean 0.139 (n=80) vs cognitive (not emotional) mean -0.140 (n=89); Δ = 0.279 [95% CI 0.161, 0.395], Cliff's δ = 0.34, Mann–Whitney p = 0.00012
- Share of negative comments: emotional mean 0.309 (n=80) vs cognitive mean 0.378 (n=89); Δ = -0.070 [95% CI -0.131, -0.003], Cliff's δ = -0.19, Mann–Whitney p = 0.033
- Adjusted (needs, presenter, log views, language): β(need_emotional) = 0.033 [95% CI -0.151, 0.218], p = 0.72, n = 204, HC3 robust SEs; β(need_cognitive) = 0.001 [95% CI -0.162, 0.165], p = 0.99, n = 204, HC3 robust SEs

**Q2. Does lower-quality (misleading) content get more engagement than accurate content?**
- log views: misleading mean 12.127 (n=21) vs accurate mean 10.994 (n=105); Δ = 1.133 [95% CI 0.359, 1.926], Cliff's δ = 0.29, Mann–Whitney p = 0.037
- Engagement rate: misleading mean 0.052 (n=21) vs accurate mean 0.031 (n=105); Δ = 0.020 [95% CI 0.004, 0.038], Cliff's δ = 0.36, Mann–Whitney p = 0.0095
- Audience pushback (share negative): misleading mean 0.326 (n=21) vs accurate mean 0.392 (n=79); Δ = -0.066 [95% CI -0.139, 0.005], Cliff's δ = -0.19, Mann–Whitney p = 0.18
- Adjusted for content and presenter type: β(misleading) = 0.288 [95% CI -1.048, 1.625], p = 0.67, n = 125, HC3 robust SEs

**Q3. Do doctors and patients get measurably different reception for the same need type?**
- behavioural: doctor mean -0.206 (n=5) vs patient mean 0.140 (n=14); Δ = -0.346 [95% CI -0.589, -0.129], Cliff's δ = -0.77, Mann–Whitney p = 0.014
- relational: doctor mean -0.245 (n=12) vs patient mean 0.119 (n=15); Δ = -0.364 [95% CI -0.563, -0.148], Cliff's δ = -0.66, Mann–Whitney p = 0.0042
- emotional: doctor mean -0.147 (n=10) vs patient mean 0.191 (n=70); Δ = -0.338 [95% CI -0.571, -0.081], Cliff's δ = -0.43, Mann–Whitney p = 0.029
- cognitive: doctor mean -0.226 (n=50) vs patient mean 0.157 (n=25); Δ = -0.382 [95% CI -0.518, -0.237], Cliff's δ = -0.66, Mann–Whitney p = 3.4e-06
- All needs together: doctor mean -0.239 (n=60) vs patient mean 0.194 (n=97); Δ = -0.433 [95% CI -0.536, -0.323], Cliff's δ = -0.60, Mann–Whitney p = 2.9e-10
- Only ar videos: doctor mean -0.250 (n=50) vs patient mean -0.023 (n=11); Δ = -0.227 [95% CI -0.473, 0.018], Cliff's δ = -0.34, Mann–Whitney p = 0.077
- Only en videos: doctor mean -0.183 (n=10) vs patient mean 0.224 (n=85); Δ = -0.407 [95% CI -0.542, -0.274], Cliff's δ = -0.62, Mann–Whitney p = 0.0015
- Adjusted for language, needs and views: β(is_doctor) = -0.298 [95% CI -0.469, -0.127], p = 0.00063, n = 156, HC3 robust SEs
- Interaction doctor × cognitive: β(is_doctor:need_cognitive) = 0.117 [95% CI -0.110, 0.344], p = 0.31, n = 156, HC3 robust SEs
- Check on 81 labelled comments to doctors and 123 to patients: the gap per comment is -0.36 with the sentiment model and -0.33 [95% CI -0.55, -0.12] with the reference labels, labelled by an AI model (Claude), not by a person

**Q4. Which needs are highly expressed in comments but under-addressed by creators?**

| need | comment_expression_rate | creator_coverage_rate | gap_ratio | gap_ratio_ci_lo | gap_ratio_ci_hi | share_of_need_comments | share_of_creator_coverage | relative_gap |
|---|---|---|---|---|---|---|---|---|
| behavioural | 0.022 | 0.159 | 0.138 | 0.087 | 0.212 | 0.092 | 0.124 | 0.742 |
| relational | 0.056 | 0.154 | 0.364 | 0.269 | 0.516 | 0.236 | 0.121 | 1.954 |
| emotional | 0.083 | 0.427 | 0.195 | 0.149 | 0.247 | 0.350 | 0.333 | 1.050 |
| cognitive | 0.077 | 0.541 | 0.142 | 0.117 | 0.171 | 0.322 | 0.422 | 0.763 |

Most under-addressed need: **relational** (word-list tagger; indicative: comments are tagged with word lists that have not been scored, while videos may be tagged by a trained model, so the two sides are not measured in the same way).

![impact](figures/task4_impact_q1_q3.png)

![impact](figures/task4_unmet_need_map.png)

Benjamini–Hochberg correction across the primary tests:

| test | p | p_bh | significant_bh_0.05 |
|---|---|---|---|
| q1_net_support_emotional_vs_cognitive | 0.000124 | 0.000433 | True |
| q1_regression_need_emotional | 0.722 | 0.722 | False |
| q2_log_views_misleading | 0.0374 | 0.0654 | False |
| q2_regression_log_views | 0.672 | 0.722 | False |
| q3_doctor_vs_patient_cognitive | 3.39e-06 | 2.37e-05 | True |
| q3_interaction | 0.312 | 0.436 | False |
| q3_doctor_adjusted_for_language | 0.00063 | 0.00147 | True |

Do the findings depend on how the features are read? The same analysis with the chosen mix, with rules only and with the supervised models only:

| result | chosen | rules | supervised |
|---|---|---|---|
| q1_difference | 0.279 | 0.147 | 0.279 |
| q1_p | 0.000124 | 0.182 | 0.000124 |
| q1_adjusted | 0.0335 | 0.0718 | 0.0273 |
| q1_adjusted_p | 0.722 | 0.275 | 0.772 |
| q2_n_misleading | 21 | 2 | 21 |
| q2_adjusted_p | 0.672 | 0.447 | 0.672 |
| q3_adjusted | -0.298 | -0.36 | -0.298 |
| q3_adjusted_p | 0.00063 | 5.18e-06 | 0.00063 |
| q4_behavioural | 0.742 | 0.791 | 0.777 |
| q4_relational | 1.95 | 1.39 | 1.94 |
| q4_emotional | 1.05 | 1.66 | 1.04 |
| q4_cognitive | 0.763 | 0.641 | 0.759 |

## 7. Honest limitations
- Task 4 labels come from a small sample, so its scores are uncertain, and errors in the features carry over into the impact analysis.
- Impact analyses are observational: associations, not causal effects (no randomisation of content).
- Engagement is a snapshot at scrape time; older videos have had more time to accumulate views.
- Arabic dialect transcripts and comments are the weakest link; flagged items need manual review.
- The guideline knowledge base must be checked by the clinical supervisor before the misinformation feature is used in any publication (`verified_by_supervisor` is false for every entry).
