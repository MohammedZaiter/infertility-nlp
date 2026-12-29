# Impact findings

Ali Tarhini, Mohammad Zaiter, Ali Khalil.

**Answered question: are doctors and patients received differently?** Yes. Doctors receive less supportive comments.

## Evidence

Net support is the share of positive comments minus the share of negative comments, from -1 to 1. Only videos with at
least 5 comments are used.

| Videos | Doctors | Patients | Difference (95% range) | p |
|---|---|---|---|---|
| All | -0.24 (60 videos) | 0.19 (97 videos) | -0.43 (-0.54 to -0.32) | < 0.001 |
| Medical information needs only | -0.23 (50) | 0.16 (25) | -0.38 (-0.52 to -0.24) | < 0.001 |
| English only | -0.18 (10) | 0.22 (85) | -0.41 (-0.54 to -0.27) | 0.002 |
| Arabic only | -0.25 (50) | -0.02 (11) | -0.23 (-0.47 to 0.02) | 0.08 |

Most doctors here speak Arabic and most patients speak English, so language could explain the gap. After adjusting for
language, needs and views, the gap is **-0.30 (-0.47 to -0.13), p < 0.001**. It also holds after correcting for multiple
tests, and with either way of finding the needs (-0.36 with word lists, -0.30 with trained models).

![Net support by presenter](figures/task4_impact_q1_q3.png)

## What it may mean

Patients tell their story and receive empathy. Doctors receive questions and requests. This is our reading; the data does
not prove it.

## Why to be careful

- The sentiment model scores some plain questions as negative. This does not explain the gap: on 204 comments that were
  labelled separately, the gap per comment is -0.33 (-0.55 to -0.12), against -0.36 with the model.
- Those 204 labels were made by an AI model, not by a person.
- In Arabic alone the gap is not significant. There are only 11 patient videos.
- Up to 12 comments per video were collected.
- This is an association. It does not show that being a doctor causes less support.

## The other three questions

| Question | Result today |
|---|---|
| Do emotional videos get more support than educational ones? | Partly: by 0.28 (0.16 to 0.40), p < 0.001 with the trained model, but not proven with word lists (0.15, p = 0.18). Patients also make most emotional videos. After adjusting for who speaks, the effect is gone: 0.03 (-0.15 to 0.22), p = 0.72 |
| Does misleading content get more reach? | Not shown. The 21 misleading videos have more views than the 105 accurate ones (p = 0.04). This does not hold after correcting for several tests (p = 0.07) or adjusting for content, speaker and language (p = 0.67) |
| Which needs are voiced but not addressed? | Relational needs (partner, family): 24% of needs in comments, 12% of needs covered by creators |

**The answer to the last question depends on the method.** With word lists on both sides, emotional needs came first (1.7 times
larger share in comments) and relational needs second (1.4 times). When a trained model reads the videos, relational needs
come first (2.0 times) and emotional needs are nearly balanced (1.05 times). Only the relational gap appears in both. Comments are
still read with word lists that have not been scored.

The misleading or accurate label also comes from a model. It agrees only moderately with the AI-made reference labels (kappa 0.49).

![Needs voiced and addressed](figures/task4_unmet_need_map.png)
