"""SYNTHETIC demo dataset — for exercising and testing the pipeline only.

The real study data (1,000 TikTok videos + the research team's gold labels) are not distributed with the code.
This module generates a look-alike dataset with *known, planted* effects so that:
  * every stage can run end-to-end on a laptop;
  * the impact analysis can be checked: it should recover the planted effects (a correctness test);
  * nobody mistakes demo numbers for findings — every file carries ``is_synthetic = True``.

Planted effects (ground truth the analysis should rediscover):
  E1 emotional-support videos draw more supportive comments than educational ones;
  E2 misleading content gets more views/engagement but more negative comments;
  E3 for cognitive (educational) content, doctors receive more positive reception than patients;
  E4 comments voice emotional/relational needs far more often than creators address them.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

CONTENT_TYPES = ["medical_education", "personal_story", "emotional_support", "promotion",
                 "lifestyle_tips", "humor_entertainment"]
CONTENT_P = [0.26, 0.24, 0.15, 0.13, 0.14, 0.08]
PRESENTERS = ["patient", "doctor", "coach", "clinic_brand", "other"]

# Which presenters plausibly produce which content (rows follow CONTENT_TYPES).
PRESENTER_GIVEN_CONTENT = {
    "medical_education": [0.10, 0.60, 0.10, 0.15, 0.05],
    "personal_story": [0.85, 0.02, 0.05, 0.00, 0.08],
    "emotional_support": [0.45, 0.05, 0.40, 0.02, 0.08],
    "promotion": [0.03, 0.17, 0.20, 0.55, 0.05],
    "lifestyle_tips": [0.25, 0.10, 0.50, 0.05, 0.10],
    "humor_entertainment": [0.55, 0.10, 0.05, 0.00, 0.30],
}

# ESHRE need domains each content type tends to address.
NEEDS_GIVEN_CONTENT = {
    "medical_education": {"cognitive": 0.95, "behavioural": 0.35, "emotional": 0.05, "relational": 0.03},
    "personal_story": {"emotional": 0.75, "relational": 0.35, "cognitive": 0.20, "behavioural": 0.10},
    "emotional_support": {"emotional": 0.95, "relational": 0.30, "cognitive": 0.05, "behavioural": 0.10},
    "promotion": {"cognitive": 0.45, "behavioural": 0.30, "emotional": 0.10, "relational": 0.02},
    "lifestyle_tips": {"behavioural": 0.90, "cognitive": 0.30, "emotional": 0.10, "relational": 0.05},
    "humor_entertainment": {"emotional": 0.40, "relational": 0.30, "cognitive": 0.02, "behavioural": 0.02},
}

BIOS = {
    "patient": ["TTC since 2021 | IVF warrior", "Sharing my infertility journey", "PCOS + endo | 3 rounds of IVF",
                "Mama in waiting", "Our road to baby", ""],
    "doctor": ["Reproductive endocrinologist | MD", "Fertility specialist, board certified OBGYN",
               "Dr. | IVF consultant | evidence-based fertility care", "Embryologist & fertility doctor", ""],
    "coach": ["Certified fertility coach | mindset & nutrition", "Holistic fertility coaching - book a call",
              "Fertility yoga & wellness coach", "Helping women conceive naturally | coach", ""],
    "clinic_brand": ["Official account of a fertility & IVF center", "Fertility clinic | book your consultation",
                     "Fertility supplements for him & her | shop now", "IVF center - 20 years of experience"],
    "other": ["Just vibes", "Lifestyle | travel | life", "Content creator", "Mom of 2 | storyteller", ""],
}
BIOS_AR = {
    "patient": ["رحلتي مع تأخر الإنجاب", "محاولة الحمل منذ ٣ سنوات"],
    "doctor": ["طبيب متخصص في علاج العقم وأطفال الأنابيب", "استشاري أمراض النساء والعقم"],
    "coach": ["مدربة خصوبة معتمدة", "مدربة تغذية وصحة إنجابية"],
    "clinic_brand": ["الحساب الرسمي لمركز أطفال الأنابيب", "مركز علاج العقم - احجزي موعدك"],
    "other": ["صانع محتوى", "حياة يومية"],
}

PRESENTER_CUES = {
    "patient": ["I've been trying to conceive for {n} years.", "My husband and I started our journey {n} years ago.",
                "As someone going through IVF myself,"],
    "doctor": ["As a fertility doctor I see this every day.", "In my clinic we often explain to patients that",
               "Medically speaking,"],
    "coach": ["In my coaching program we work on this.", "As a fertility coach, my clients ask me this a lot.",
              "Book a call with me if you want support."],
    "clinic_brand": ["At our center we offer", "Our clinic team is here for you.", "Use code BABY10 for a discount."],
    "other": ["So my friend told me this story.", "Okay this is random but", "Storytime:"],
}

CONTENT_SENTENCES = {
    "medical_education": [
        "AMH is a blood marker that reflects ovarian reserve, not whether you can get pregnant naturally.",
        "IUI places washed sperm in the uterus around ovulation.", "ICSI injects a single sperm into each egg.",
        "IVF success rates depend strongly on the woman's age.", "Letrozole is often used to induce ovulation in PCOS.",
        "Male factor infertility contributes to about half of cases, so both partners should be tested.",
        "A semen analysis is a simple first test for the male partner.",
        "Progesterone support is commonly given after embryo transfer.",
    ],
    "personal_story": [
        "Today we got our beta results.", "This was our third failed transfer and I'm heartbroken.",
        "We finally have a positive test after two years.", "Egg retrieval day, they got 12 eggs.",
        "Another negative test this month.", "We lost our pregnancy at eight weeks.",
        "Starting stims tomorrow for round two of IVF.",
    ],
    "emotional_support": [
        "If you're struggling with infertility, you are not alone.", "Your feelings are valid, it's okay to grieve.",
        "Sending love to everyone in the two week wait.", "Infertility does not define your worth.",
        "Take a breath, you are doing your best.", "Hope is not lost, keep going.",
    ],
    "promotion": [
        "Book your free consultation today.", "Our IVF package includes all medications.",
        "Our fertility supplement boosts egg quality, shop the link.", "Limited offer on egg freezing this month.",
        "Our success rates are among the highest in the region.",
    ],
    "lifestyle_tips": [
        "Here are five foods I eat to support fertility.", "Cut down on caffeine and alcohol while trying.",
        "Gentle exercise and good sleep help you cope with treatment.", "Try a short meditation before your transfer.",
        "Quitting smoking improves fertility for both partners.",
    ],
    "humor_entertainment": [
        "POV: your mother-in-law asks when the baby is coming.", "Things not to say to someone doing IVF, part 3.",
        "Me pretending I'm fine during the two week wait.", "When the clinic calls and you drop everything.",
    ],
}
CONTENT_SENTENCES_AR = {
    "medical_education": ["هرمون AMH يعكس مخزون المبيض ولا يحدد القدرة على الحمل الطبيعي.",
                          "الحقن المجهري يعني حقن حيوان منوي واحد في كل بويضة."],
    "personal_story": ["اليوم نتيجة التحليل كانت سلبية مرة أخرى.", "رحلتي مع أطفال الأنابيب كانت صعبة جدا."],
    "emotional_support": ["لا تفقدي الأمل، أنتِ لستِ وحدك.", "مشاعرك طبيعية ومن حقك أن تحزني."],
    "promotion": ["احجزي استشارتك المجانية اليوم.", "عرض خاص على تجميد البويضات هذا الشهر."],
    "lifestyle_tips": ["قللي من القهوة وحافظي على النوم الجيد.", "الرياضة الخفيفة تساعد على تحمل العلاج."],
    "humor_entertainment": ["لما حماتك تسأل متى الحمل للمرة العاشرة.", "أنا في فترة الانتظار بعد الترجيع."],
}

MISLEADING_CLAIMS = [
    "Eating pineapple core guarantees implantation.", "Stress alone is the reason you are not pregnant.",
    "This supplement cures PCOS and endometriosis naturally.", "With our protocol IVF works 100% of the time.",
    "A low AMH means you can never get pregnant naturally.", "Raising your legs after sex doubles your chances.",
]
ACCURATE_CLAIMS = [
    "Smoking reduces fertility in both women and men.", "Female fertility declines with age, especially after 35.",
    "If you are under 35 and have tried for a year, see a specialist.",
    "Folic acid is recommended before conception.",
]

EMOTION_SENTENCES = {
    "grief": ["I cried all night after the negative.", "The loss still hurts every day."],
    "hope": ["I really believe this is our year.", "There is always hope."],
    "anxiety": ["The waiting is making me so anxious.", "I'm terrified of another failed cycle."],
    "coping": ["Therapy and journaling helped me cope.", "I take it one day at a time."],
}

NEED_SENTENCES = {
    "behavioural": ["Here's what I changed in my daily routine.", "Try to keep a regular sleep schedule.",
                    "Plan small daily habits that you can stick to."],
    "relational": ["My husband has been my rock through this.", "Family gatherings are the hardest part.",
                   "Talk to your partner about how you both feel."],
    "emotional": ["It's okay to not be okay.", "Some days the sadness is overwhelming.",
                  "Your feelings are valid."],
    "cognitive": ["Let me explain what the test results mean.", "Here is how the procedure actually works.",
                  "This is what the numbers on your report mean."],
}
JOURNEY_SENTENCES = {
    "before_treatment": ["We are trying to conceive and haven't started treatment yet.",
                         "We have our first consultation next week."],
    "during_treatment": ["I'm on day 8 of stims right now.", "Egg retrieval is tomorrow.",
                         "Currently in the two week wait after transfer."],
    "after_treatment": ["We finally have our rainbow baby after IVF.", "I'm pregnant after three rounds of IVF."],
}

COMMENTS = {
    "positive": ["Sending you so much love ❤️", "This gave me hope 🙏", "Thank you doctor, very helpful!",
                 "Congratulations!! 😭❤️", "Praying for you 🙏", "You are so strong 💪",
                 "Finally someone explains this clearly 👏", "Baby dust to everyone ✨"],
    "negative": ["This is misinformation", "Stop selling false hope to desperate people",
                 "Great, another clinic ad 🙄", "Wow thanks for the totally original advice 🙄",
                 "This is not true at all", "Disgusting how they profit from our pain 😡"],
    "neutral": ["What clinic is this?", "How much does IVF cost there?", "Day 5 transfer here",
                "Which country is this?", "Is this covered by insurance?", "Part 2?"],
    "unclear": ["😶", "...", "??", "k", "hmm"],
}
COMMENTS_AR = {
    "positive": ["الله يرزقك يا رب ❤️", "شكرا دكتور معلومات مفيدة", "ربنا يعوضك خير", "مبروك 🙏"],
    "negative": ["كلام غير صحيح", "حسبي الله، تجارة بأوجاع الناس", "إعلان مرة ثانية 🙄"],
    "neutral": ["كم سعر العملية؟", "وين العيادة؟", "متى النتيجة؟"],
    "unclear": ["😶", "؟؟"],
}
NEED_COMMENTS = {
    "emotional": ["I feel so alone in this", "I can't stop crying, how do you cope?", "I'm so tired of being strong"],
    "relational": ["My husband doesn't understand what I'm going through", "How do you tell family to stop asking?"],
    "behavioural": ["What should I eat during the two week wait?", "Should I stop working out during IVF?"],
    "cognitive": ["What does low AMH actually mean?", "What is the difference between IUI and IVF?"],
}


@dataclass(frozen=True)
class SyntheticData:
    videos: pd.DataFrame
    gold: pd.DataFrame
    comments: pd.DataFrame
    latent: pd.DataFrame  # simulated gold for Task 4 features (stands in for hand labels)


def _pid(i: int) -> str:
    return str(7_300_000_000_000_000_000 + i * 7919)


def _hash(text: str) -> str:
    return "u_" + hashlib.sha256(text.encode()).hexdigest()[:16]


def _pick(rng: np.random.Generator, items: list, k: int = 1) -> list:
    k = min(k, len(items))
    return list(rng.choice(items, size=k, replace=False))


def _video(rng: np.random.Generator, i: int, content: str, presenter: str, arabic: bool) -> tuple[dict, dict]:
    needs = [n for n, p in NEEDS_GIVEN_CONTENT[content].items() if rng.random() < p] or \
            [max(NEEDS_GIVEN_CONTENT[content], key=NEEDS_GIVEN_CONTENT[content].get)]
    claim_roll = rng.random()
    misleading_p = {"promotion": 0.45, "lifestyle_tips": 0.30, "medical_education": 0.10}.get(content, 0.08)
    if presenter == "coach":
        misleading_p += 0.15
    if presenter == "doctor":
        misleading_p *= 0.4
    claim = "misleading" if claim_roll < misleading_p else ("accurate" if claim_roll < misleading_p + 0.35 else "no_claim")
    emotions = [e for e in EMOTION_SENTENCES if rng.random() < (0.35 if "emotional" in needs else 0.08)]
    journey = rng.choice(["before_treatment", "during_treatment", "after_treatment", "not_applicable"],
                         p=[0.30, 0.35, 0.10, 0.25] if content == "personal_story" else [0.25, 0.15, 0.05, 0.55])

    pool = CONTENT_SENTENCES_AR if arabic else CONTENT_SENTENCES
    sentences = _pick(rng, pool[content], int(rng.integers(1, 4)))
    if rng.random() < 0.25:  # topic bleed makes the task realistically hard
        other = rng.choice([c for c in CONTENT_TYPES if c != content])
        sentences += _pick(rng, pool[other], 1)
    if not arabic and rng.random() < 0.7:
        sentences.insert(0, rng.choice(PRESENTER_CUES[presenter]).format(n=int(rng.integers(1, 6))))
    if not arabic:
        if claim == "misleading":
            sentences.append(rng.choice(MISLEADING_CLAIMS))
        elif claim == "accurate":
            sentences.append(rng.choice(ACCURATE_CLAIMS))
        for emo in emotions:
            sentences.append(rng.choice(EMOTION_SENTENCES[emo]))
        for need in needs:  # cues are usually, not always, explicit (15% implicit = realistic difficulty)
            if rng.random() < 0.85:
                sentences.append(rng.choice(NEED_SENTENCES[need]))
        if journey != "not_applicable" and rng.random() < 0.85:
            sentences.append(rng.choice(JOURNEY_SENTENCES[journey]))
    rng.shuffle(sentences)
    music_only = rng.random() < 0.12
    transcript = "" if music_only else " ".join(sentences)
    # Simulated annotators label what is visible in the text, so gold must follow the text:
    if arabic or music_only:
        claim, emotions, journey = "no_claim", [], "not_applicable"
    elif claim == "no_claim" and any(s in CONTENT_SENTENCES["medical_education"] for s in sentences):
        claim = "accurate"  # educational sentences are (accurate) medical claims too

    tags = {"medical_education": "#ivf #fertilitydoctor #amh", "personal_story": "#ivfjourney #ttc #infertility",
            "emotional_support": "#infertilitysupport #ttccommunity", "promotion": "#ivfclinic #fertility",
            "lifestyle_tips": "#fertilitydiet #ttctips", "humor_entertainment": "#ivfhumor #ttcproblems"}[content]
    caption = sentences[0] if (music_only or rng.random() < 0.6) else rng.choice(["", "part 2", "watch till the end"])
    bio = rng.choice((BIOS_AR if arabic else BIOS)[presenter]) if rng.random() < 0.85 else ""

    base_views = rng.lognormal(9.5, 1.4)
    if claim == "misleading":
        base_views *= 1.8  # E2: misleading content travels further
    if content in ("humor_entertainment", "personal_story"):
        base_views *= 1.25
    views = int(base_views)
    likes = int(views * rng.beta(2, 25))
    n_comments = int(np.clip(rng.lognormal(2.3, 0.7), 0, 60))
    video = {
        "post_id": _pid(i), "caption": caption, "hashtags": tags, "bio": bio, "transcript": transcript,
        "author_id": _hash(f"author{i % 700}"), "likes": likes, "comments": n_comments,
        "shares": int(likes * rng.beta(2, 20)), "views": views,
        "post_date": (pd.Timestamp("2023-01-01") + pd.Timedelta(days=int(rng.integers(0, 700)))).strftime("%Y-%m-%d"),
        "language": "ar" if arabic else "en", "has_speech": not music_only, "is_synthetic": True,
    }
    latent = {"post_id": video["post_id"], "needs": "|".join(sorted(needs)), "claim_credibility": claim,
              "emotions": "|".join(sorted(emotions)), "journey_stage": journey}
    return video, latent


def _comment_sentiment_probs(content: str, presenter: str, claim: str, needs: list[str]) -> np.ndarray:
    pos, neu, neg = 0.45, 0.35, 0.12
    if "emotional" in needs and "cognitive" not in needs:
        pos += 0.30  # E1: planted on the need type, the construct the analysis measures
    if content == "medical_education":
        pos -= 0.08
    if content == "promotion":
        neg += 0.20
    if claim == "misleading":
        neg += 0.18  # E2
    if "cognitive" in needs and presenter == "doctor":
        pos += 0.15  # E3
    if "cognitive" in needs and presenter == "patient":
        pos -= 0.10
        neg += 0.08
    probs = np.clip(np.array([pos, neu, neg, 0.05]), 0.01, None)
    return probs / probs.sum()


def _comments_for(rng: np.random.Generator, video: dict, content: str, presenter: str, latent: dict) -> list[dict]:
    rows: list[dict] = []
    needs = latent["needs"].split("|")
    probs = _comment_sentiment_probs(content, presenter, latent["claim_credibility"], needs)
    labels = ["positive", "neutral", "negative", "unclear"]
    arabic = video["language"] == "ar"
    for j in range(video["comments"]):
        is_reply = bool(rows) and rng.random() < 0.25
        parent = rows[int(rng.integers(len(rows)))]["comment_id"] if is_reply else ""
        need = ""
        if rng.random() < 0.18:  # E4: audiences voice emotional / relational needs
            need = rng.choice(list(NEED_COMMENTS), p=[0.45, 0.25, 0.15, 0.15])
            text, sentiment = rng.choice(NEED_COMMENTS[need]), "negative" if need in ("emotional", "relational") else "neutral"
            if arabic:
                text = rng.choice(COMMENTS_AR["neutral"])
                sentiment, need = "neutral", ""
        else:
            sentiment = rng.choice(labels, p=probs)
            text = rng.choice((COMMENTS_AR if arabic else COMMENTS)[sentiment])
        rows.append({
            "post_id": video["post_id"], "comment_id": f"{video['post_id']}_{j}", "parent_id": parent,
            "author_hash": _hash(f"c{rng.integers(0, 50_000)}"), "text": text,
            "likes": int(rng.poisson(3)), "reply_count": 0,
            "created_at": video["post_date"] + "T12:00:00Z", "language": video["language"],
            "true_sentiment": sentiment, "true_need": need, "is_synthetic": True,
        })
    counts = pd.Series([r["parent_id"] for r in rows if r["parent_id"]]).value_counts().to_dict()
    for r in rows:
        r["reply_count"] = int(counts.get(r["comment_id"], 0))
    return rows


def generate(n_videos: int = 1000, seed: int = 42, arabic_share: float = 0.15, label_noise: float = 0.06) -> SyntheticData:
    rng = np.random.default_rng(seed)
    videos, gold, comments, latent = [], [], [], []
    for i in range(n_videos):
        content = rng.choice(CONTENT_TYPES, p=CONTENT_P)
        presenter = rng.choice(PRESENTERS, p=PRESENTER_GIVEN_CONTENT[content])
        arabic = rng.random() < arabic_share
        video, lat = _video(rng, i, content, presenter, arabic)
        comments += _comments_for(rng, video, content, presenter, lat)
        # Annotator noise: real gold labels are not perfectly separable either.
        g_content = rng.choice(CONTENT_TYPES) if rng.random() < label_noise else content
        g_presenter = rng.choice(PRESENTERS) if rng.random() < label_noise else presenter
        videos.append(video)
        gold.append({"post_id": video["post_id"], "content_type": g_content, "presenter_type": g_presenter})
        latent.append(lat)
    return SyntheticData(pd.DataFrame(videos), pd.DataFrame(gold), pd.DataFrame(comments), pd.DataFrame(latent))
