// Builds the project presentation from deck_data.json (made by export_deck_data.py).
// Usage: node build_deck.js deck_data.json out.pptx      (needs: npm install pptxgenjs jszip sharp)
// The charts follow the data file. The sentences are written by hand: re-read them after a new run.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
const { applyTheme } = require("./apply_theme.js");

const [dataFile, outFile] = process.argv.slice(2);
const D = JSON.parse(fs.readFileSync(dataFile, "utf8"));

const THEME = {
  name: "Fertility", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: {
    dk1: "2B1B2E", lt1: "FFFFFF", dk2: "5B2245", lt2: "F8EFF3", accent1: "8E3563", accent2: "E8836B",
    accent3: "4F8A7B", accent4: "C9A5B8", accent5: "6B5B73", accent6: "F3C9BC", hlink: "8E3563", folHlink: "6B5B73",
  },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Infertility on TikTok";
pres.author = "Ali Tarhini, Mohammad Zaiter, Ali Khalil";
const C = pres.SchemeColor;
const FOOT = "Preliminary: the reference labels were drafted by AI and are not checked by a person yet";

// ---------- layouts
// The motif: an egg cell whose nucleus is a play button (fertility + video)
const cellSvg = (ring, body, core, play, around) => {
  const small = around ? Array.from({ length: 14 }, (_, i) => {
    const a = (i / 14) * 2 * Math.PI, r = 28 + (i % 3) * 7;
    return `<circle cx="${500 + 445 * Math.cos(a)}" cy="${500 + 445 * Math.sin(a)}" r="${r}" fill="#${core}" fill-opacity="0.55"/>`;
  }).join("") : "";
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="1000">${small}
    <circle cx="500" cy="500" r="385" fill="#${ring}" fill-opacity="0.45"/><circle cx="500" cy="500" r="320" fill="#${body}" fill-opacity="0.9"/>
    <circle cx="410" cy="395" r="70" fill="#FFFFFF" fill-opacity="0.16"/><circle cx="500" cy="500" r="150" fill="#${core}"/>
    <path d="M455 420 L590 500 L455 580 Z" fill="#${play}" stroke="#${play}" stroke-width="22" stroke-linejoin="round"/></svg>`;
};
const png = async (svg) => "image/png;base64," + (await sharp(Buffer.from(svg)).png().toBuffer()).toString("base64");
const picture = (data, x, y, d) => ({ image: { x, y, w: d, h: d, data } });
const ph = (name, type, x, y, w, h, o) => ({ placeholder: { options: { name, type, x, y, w, h, margin: 0, ...o }, text: "" } });
const defineLayouts = (art) => {
pres.defineSlideMaster({
  title: "COVER", background: { color: C.text2 },
  objects: [picture(art.cover, 7.6, 0.95, 5.6),
    ph("title", "title", 0.8, 1.7, 6.7, 2.2, { fontSize: 46, bold: true, color: C.background1, align: "left", valign: "bottom" }),
    ph("body", "body", 0.8, 4.15, 6.9, 1.6, { fontSize: 20, color: C.accent6, align: "left", valign: "top" })],
});
pres.defineSlideMaster({
  title: "SECTION", background: { color: C.accent1 },
  objects: [picture(art.section, 8.9, 1.75, 4.0),
    ph("title", "title", 0.8, 2.5, 7.8, 1.3, { fontSize: 44, bold: true, color: C.background1, align: "left", valign: "bottom" }),
    ph("body", "body", 0.8, 4.0, 7.4, 1.3, { fontSize: 20, color: C.background2, align: "left", valign: "top" })],
  slideNumber: { x: 12.3, y: 6.98, w: 0.6, h: 0.3, fontSize: 11, color: C.background2, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [picture(art.corner, 12.05, 0.42, 0.85),
    { text: { text: FOOT, options: { x: 0.6, y: 6.98, w: 9, h: 0.3, fontSize: 11, color: C.accent5, margin: 0 } } },
    ph("title", "title", 0.6, 0.42, 11.4, 1.05, { fontSize: 30, bold: true, color: C.text2, align: "left", valign: "middle" })],
  slideNumber: { x: 12.1, y: 6.98, w: 0.6, h: 0.3, fontSize: 11, color: C.accent5, align: "right" },
});
};

// ---------- helpers
let section = "";
const slide = (masterName, title, notes) => {
  const s = pres.addSlide({ masterName, sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
};
const startSection = (name) => { section = name; pres.addSection({ title: name }); };
const divider = (title, text, notes) => slide("SECTION", title, notes).addText(text, { placeholder: "body" });
const text = (s, t, x, y, w, h, o = {}) => s.addText(t, { x, y, w, h, isTextBox: true, margin: 0, fontSize: 16, color: C.text1, valign: "top", ...o });
const card = (s, x, y, w, h, color = C.background2) =>
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08, fill: { color }, line: { color, width: 0 }, objectName: "Card" });
const dot = (s, label, x, y, color = C.accent1, d = 0.5) =>
  s.addText(label, { shape: pres.ShapeType.ellipse, x, y, w: d, h: d, fill: { color }, color: C.background1, bold: true, fontSize: 16, align: "center", valign: "middle", margin: 0, objectName: "Marker " + label });
const rows = (s, items, x, y, w, step, headSize = 17) => items.forEach(([head, body], i) => {
  dot(s, String(i + 1), x, y + i * step + 0.03);
  text(s, [{ text: head, options: { bold: true, fontSize: headSize, color: C.text2, breakLine: true } }, { text: body, options: { fontSize: 16 } }], x + 0.72, y + i * step, w - 0.72, step - 0.12);
});
const bulletList = (items, gap = 9) => items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: gap } }));
const nice = (l) => ({ clinic_brand: "Clinic / brand" }[l] || (l[0].toUpperCase() + l.slice(1)).replace(/_/g, " "));
const f2 = (v) => v.toFixed(2);
const pct = (v) => Math.round(v * 100) + "%";
const chartBase = () => ({
  catAxisLabelColor: C.text1, valAxisLabelColor: C.accent5, dataLabelColor: C.text1, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelFontSize: 13, valAxisLabelFontSize: 12, dataLabelFontSize: 13, legendFontSize: 13,
  legendColor: C.text1, titleColor: C.text2, titleFontSize: 15, titleBold: true, valGridLine: { color: "E9DDE4", size: 0.5 }, catGridLine: { style: "none" },
});
const bars = (s, name, labels, values, box, o = {}) => s.addChart(pres.charts.BAR, [{ name, labels, values }], {
  ...box, ...chartBase(), barDir: "bar", catAxisOrientation: "maxMin", valAxisHidden: true, valGridLine: { style: "none" }, chartColors: [HEX.accent1], barGapWidthPct: 45,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", showTitle: true, title: name, altText: name + ": " + labels.map((l, i) => `${l} ${values[i]}`).join(", "), ...o,
});
const head = (t, align = "left") => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align } });
const table = (s, data, x, y, w, colW, o = {}) => s.addTable(data, {
  x, y, w, colW, fontSize: 14, color: C.text1, valign: "middle", margin: [0.06, 0.1, 0.06, 0.1], border: { type: "solid", pt: 0.75, color: "E3D3DC" }, ...o,
});

const sc = D.scores, ct = sc.content_type, pt = sc.presenter_type, q3 = D.impact.q3;
const MODEL = { majority: "Majority class", keyword: "Keyword rules", tfidf_lr: "TF-IDF + logistic regression", encoder: "XLM-RoBERTa (fine-tuned)", llm_fewshot: "Qwen 1.5B (few-shot)", llm_lora: "Qwen 1.5B (QLoRA)" };
const ORDER = Object.keys(MODEL);

async function main() {
  defineLayouts({
    cover: await png(cellSvg(HEX.accent1, HEX.accent2, HEX.accent6, HEX.dk2, true)),
    section: await png(cellSvg(HEX.dk2, HEX.accent2, HEX.accent6, HEX.accent1, true)),
    corner: await png(cellSvg(HEX.accent6, HEX.accent2, HEX.lt1, HEX.accent1, false)),
  });
  // ================= OPENING
  startSection("Opening");
  slide("COVER", "Infertility on TikTok", "Introduce the project: an NLP and LLM pipeline that studies who speaks about infertility on TikTok, what needs the content addresses and how audiences respond. Say early that the reference labels were drafted by AI and still need a human check.")
    .addText([{ text: "Who speaks, what people need, and how audiences respond", options: { breakLine: true } }, { text: "NLP & LLM course project", options: { fontSize: 16, breakLine: true } }, { text: "Ali Tarhini, Mohammad Zaiter, Ali Khalil", options: { fontSize: 16 } }], { placeholder: "body" });

  let s = slide("CONTENT", "The fine-tuned LLM leads on both tasks, and audiences treat doctors and patients differently",
    "Summary slide. Four numbers: videos, comments, the best model on content type, and the strongest impact finding. For presenter type the same model reaches 0.57. F1 values come from a small test set. The labels used as reference were drafted by an AI model.");
  const creators = 187;
  const kpi = [[String(D.n_videos), "real TikTok videos", `English and Arabic, from ${creators} creators`], [D.n_comments.toLocaleString("en-US"), "audience comments", "collected and scored for sentiment"],
    [f2(ct.llm_lora.macro_f1), "macro-F1, content type", `fine-tuned LLM; the best simple model reaches ${f2(ct.tfidf_lr.macro_f1)}`], [q3.adjusted_doctor.coef.toFixed(2), "support gap for doctors", "versus patients, adjusted for language, needs and views"]];
  kpi.forEach(([n, a, b], i) => {
    const x = 0.6 + i * 3.08; card(s, x, 1.85, 2.88, 2.75);
    text(s, n, x + 0.2, 2.05, 2.5, 0.85, { fontSize: n.length > 6 ? 27 : 42, bold: true, color: C.accent1, fontFace: "+mj-lt", valign: "middle" });
    text(s, [{ text: a, options: { bold: true, color: C.text2, breakLine: true } }, { text: b, options: { fontSize: 16 } }], x + 0.2, 3.0, 2.5, 1.5, { fontSize: 17 });
  });
  text(s, [{ text: "What is still open: ", options: { bold: true, color: C.text2 } }, { text: "all labels were made by AI and no person has checked them. Several classes have only one or two test videos, so the scores are uncertain." }], 0.6, 5.15, 12.1, 1.1, { fontSize: 20 });

  // The dashboard: the same results, interactive, with the two commands that start it
  s = slide("CONTENT", "The results in this presentation are also in an interactive dashboard",
    "Everything shown in the following slides can be opened in the dashboard. To start it, open a terminal in the project folder and run the two commands on the slide. The first installs it once; the second starts it and opens the browser at localhost 8501. The dashboard reads the saved results, so it needs no GPU and no private data. Its Try it page runs the word-list methods and the guideline search live; the fine-tuned language models are not loaded there.");
  rows(s, [["Every result, task by task", "Scores, charts and confusion tables for Tasks 1 to 4, read from the saved results"], ["The findings and the checklist", "The impact questions with their limits, and every requirement of the brief with its status"], ["A live try-out", "Type a caption or a comment and see needs, emotions, clinical terms and claim checks"]], 0.6, 1.9, 6.02, 1.5);
  card(s, 7.2, 1.85, 5.5, 4.45);
  text(s, [{ text: "How to run it", options: { bold: true, fontSize: 20, color: C.text2, breakLine: true, paraSpaceAfter: 6 } }, { text: "In a terminal, from the project folder:" }], 7.5, 2.1, 4.9, 0.85);
  card(s, 7.5, 3.15, 4.9, 1.35, C.text2);
  text(s, [{ text: 'pip install -e ".[app]"', options: { breakLine: true, paraSpaceAfter: 6 } }, { text: "streamlit run app/dashboard.py" }], 7.72, 3.38, 4.5, 0.95, { fontFace: "Courier New", color: C.background1 });
  text(s, [{ text: "It opens in the browser at http://localhost:8501", options: { bold: true, color: C.text2, breakLine: true, paraSpaceAfter: 6 } }, { text: "No GPU and no private data are needed: it reads the saved results." }], 7.5, 4.75, 4.9, 1.3);

  s = slide("CONTENT", "Infertility affects about one in six people, and many turn to TikTok for answers",
    "The one-in-six figure is from the WHO 2023 prevalence report and is also in the project brief. The brief asks three things: who speaks, which psychosocial needs are addressed, and how reliable the information is.");
  for (let i = 0; i < 6; i++) s.addShape(pres.ShapeType.ellipse, { x: 0.7 + (i % 3) * 1.45, y: 1.95 + Math.floor(i / 3) * 1.45, w: 1.2, h: 1.2, fill: { color: i === 0 ? C.accent2 : C.accent4, transparency: i === 0 ? 0 : 35 }, line: { color: C.background1, width: 0 }, objectName: "Person " + (i + 1) });
  text(s, "1 in 6 people experience infertility", 0.7, 5.0, 4.4, 0.4, { bold: true, color: C.text2, fontSize: 18 });
  text(s, "Source: WHO, 2023", 0.7, 5.4, 4.2, 0.3, { fontSize: 12, color: C.accent5 });
  rows(s, [["Who speaks?", "Patients, doctors, coaches, clinics or others"], ["Which needs are addressed?", "The four ESHRE needs: behavioural, relational, emotional, cognitive"], ["How do audiences respond?", "Supportive or critical comments, and which needs people voice"], ["How reliable is it?", "Medical claims checked against 22 guideline statements"]], 5.7, 1.85, 7.0, 1.08);

  // ================= DATA
  startSection("Data");
  divider("The data", "What we collected, why we chose it, and how we split it", "This part covers where the videos came from, how they were labelled and how they were split.");

  s = slide("CONTENT", "We built our own dataset because the planned one was not available to us",
    "The brief describes 1,000 videos with labels by the research team. We did not receive that dataset, so we collected public videos with Apify, the tool named in the brief. Eight hashtags: infertility, ivf, ttc, pcos, endometriosis, and Arabic hashtags for test-tube babies, delayed pregnancy and ICSI. Rows: 35 + 280 = 315 collected, 270 left after removing duplicates and other languages, 246 labelled. Of the other 24, 8 were marked skip and 16 could not be labelled from text.");
  [["315", "rows collected from 8 hashtags"], ["270", "unique videos in English or Arabic"], [String(D.n_videos), "videos with labels, used in the study"]].forEach(([n, l], i) => {
    const w = 5.4 - i * 0.75, x = 0.6 + i * 0.375, y = 1.8 + i * 1.5;
    s.addText([{ text: n, options: { fontSize: 30, bold: true, fontFace: "+mj-lt", breakLine: true } }, { text: l, options: { fontSize: 14 } }], { shape: pres.ShapeType.roundRect, rectRadius: 0.08, fill: { color: [C.accent4, C.accent1, C.text2][i] }, x, y, w, h: 1.25, align: "center", valign: "middle", margin: 0, color: i ? C.background1 : C.text1, objectName: "Funnel " + n });
  });
  rows(s, [["It fits the question", "Hashtags cover infertility, IVF, trying to conceive, PCOS and endometriosis"], ["It is bilingual", `${D.language.en} English and ${D.language.ar} Arabic videos, as the brief expects Arabic content`], ["It has every field we need", "Caption, bio, hashtags, engagement, date, sound and comments"], ["It is affordable and repeatable", "Low-cost tools, and the collection script is part of the project"]], 6.6, 1.8, 6.1, 1.12);

  s = slide("CONTENT", "Two content types and two presenter types make up most of the videos",
    "This imbalance matters for every result that follows. We report macro-F1 because it counts every class equally, so a model cannot look good by only predicting the big classes.");
  bars(s, "Content type (videos)", Object.keys(D.content).map(nice), Object.values(D.content), { x: 0.5, y: 1.6, w: 6.1, h: 3.9 });
  bars(s, "Presenter type (videos)", Object.keys(D.presenter).map(nice), Object.values(D.presenter), { x: 6.8, y: 1.6, w: 6.0, h: 3.9 }, { chartColors: [HEX.accent3] });
  card(s, 0.6, 5.7, 12.1, 0.95);
  text(s, [{ text: "Why it matters: ", options: { bold: true, color: C.text2 } }, { text: "accuracy would reward a model that ignores the small classes. We therefore lead with macro-F1, which gives every class the same weight." }], 0.85, 5.7, 11.6, 0.95, { valign: "middle" });

  s = slide("CONTENT", "Labels were drafted by AI, and we say so openly",
    "This is the most important limitation. The labels came from an AI model reading caption and bio only. An AI then read 103 videos again, all test videos and all flagged ones, without seeing the first label; 86 could be compared. That shows how stable the labels are, not that they are right. No person has confirmed them yet, so scores measure agreement with that AI, not with an expert. The ethics rule in the brief is non-negotiable: presenter type is inferred from text only.");
  card(s, 0.6, 1.75, 5.9, 4.65); card(s, 6.8, 1.75, 5.9, 4.65);
  text(s, "How the labels were made", 0.9, 1.95, 5.3, 0.45, { fontSize: 20, bold: true, color: C.text2 });
  text(s, bulletList([`All ${D.n_videos} labels were drafted by an AI model`, "It read the caption and bio, not the video", "None has been confirmed by a person yet", `An AI read ${D.second_reading.content_type.all.n} videos again with the transcript: ${pct(D.second_reading.content_type.all.agreement)} kept the content type, ${pct(D.second_reading.presenter_type.all.agreement)} the presenter type`, "Scores mean agreement with AI, not with an expert"]), 0.9, 2.55, 5.3, 3.75, { fontSize: 18 });
  text(s, "How people are protected", 7.1, 1.95, 5.3, 0.45, { fontSize: 20, bold: true, color: C.text2 });
  text(s, bulletList(["Presenter type comes from text only, never from a face or appearance", "Creator and commenter names are replaced by codes", "Mentions, emails, phone numbers and links are masked", "Only the sound is kept; video pictures are deleted", "Datasets stay private"]), 7.1, 2.6, 5.3, 3.65, { fontSize: 19 });

  s = slide("CONTENT", "Splitting by creator keeps the test honest",
    "Roughly 70/15/15. The split is made once, saved, and reused by every model. Our first split was random by video, and 17 of the 37 test videos came from creators the model had already seen. A model can then recognise a bio instead of learning the task. We fixed this by grouping by creator and choosing the grouping with the best label balance.");
  const parts = [["train", "Training", "models learn here", C.accent1], ["val", "Validation", "choose settings and the best epoch", C.accent2], ["test", "Test", "only for scoring, never for choices", C.accent3]];
  let px = 0.6;
  parts.forEach(([k, n, , col]) => {
    const w = 12.1 * D.split[k] / D.n_videos - 0.08;
    s.addText(String(D.split[k]), { shape: pres.ShapeType.rect, x: px, y: 1.8, w, h: 1.05, fill: { color: col }, color: k === "val" ? C.text1 : C.background1, bold: true, fontSize: 30, fontFace: "+mj-lt", align: "center", valign: "middle", margin: 0, objectName: n + " videos" });
    text(s, [{ text: `${n}, ${pct(D.split[k] / D.n_videos)}`, options: { bold: true, color: C.text2, breakLine: true } }, { text: `${D.creators[k]} creators`, options: { fontSize: 14 } }], px, 2.95, w, 0.7);
    px += w + 0.08;
  });
  card(s, 0.6, 4.2, 5.9, 2.15); card(s, 6.8, 4.2, 5.9, 2.15);
  text(s, [{ text: "The problem we found", options: { bold: true, fontSize: 19, color: C.text2, breakLine: true, paraSpaceAfter: 6 } }, { text: "In our first split, 17 of 37 test videos came from creators also in training. The model could recognise a bio instead of learning the task.", options: { fontSize: 18 } }], 0.9, 4.4, 5.3, 1.8);
  text(s, [{ text: "What each part is for", options: { bold: true, fontSize: 19, color: C.text2, breakLine: true, paraSpaceAfter: 6 } }, ...parts.map(([, n, d], i) => ({ text: `${n}: ${d}`, options: { bullet: true, fontSize: 18, breakLine: i < 2 } }))], 7.1, 4.4, 5.3, 1.8);

  // ================= METHODS
  startSection("Methods");
  divider("What we built", "Four tasks, from raw comments and sound to impact findings", "This part explains each task and the models we compared.");

  s = slide("CONTENT", "Four tasks turn videos and comments into evidence",
    "Walk left to right. Tasks 1 and 2 create the inputs. Task 3 learns the labels. Task 4 extracts higher-level features and answers the impact questions. Everything runs from one command and every step can be repeated.");
  [["1", "Comments", "Apify comment scraper, then sentiment", "Twitter-RoBERTa (English)\nCAMeLBERT (Arabic)"], ["2", "Transcripts", "Speech detector, then speech-to-text", "Silero VAD\nWhisper large-v3"], ["3", "Classifiers", "Predict content type and presenter type", "TF-IDF, XLM-RoBERTa, Qwen 1.5B with QLoRA"], ["4", "Impact", "Needs, emotions, claims, treatment stage", "Rules, trained models, then statistics"]].forEach(([n, t, d, m], i) => {
    const x = 0.6 + i * 3.1; card(s, x, 1.85, 2.7, 3.7); dot(s, n, x + 0.2, 2.05, C.accent1, 0.6);
    text(s, t, x + 0.95, 2.05, 1.65, 0.6, { fontSize: 19, bold: true, color: C.text2, valign: "middle" });
    text(s, d, x + 0.2, 2.9, 2.3, 1.0, { fontSize: 16 });
    text(s, m, x + 0.2, 4.1, 2.3, 1.25, { fontSize: 14, color: C.accent1, bold: true });
    if (i < 3) s.addShape(pres.ShapeType.rightArrow, { x: x + 2.76, y: 3.5, w: 0.28, h: 0.3, fill: { color: C.accent4 }, line: { color: C.accent4, width: 0 }, objectName: "Arrow" });
  });
  text(s, "One command runs every stage. Settings, random seed and split are saved, and automated tests cover each task.", 0.6, 5.95, 12.1, 0.5, { fontSize: 17, color: C.text2 });

  s = slide("CONTENT", "Personal stories get the warmest comments; medical videos get more negative ones",
    "Average share per video. Two models score comments: Twitter-RoBERTa for English, CAMeLBERT for Arabic. Reading a sample of Arabic comments labelled negative, many are plain medical questions, for example about price or a normal symptom. So part of the negativity on medical videos is a model error. We checked 242 comments, labelled by an AI model and not by a person. The main model agrees on 69 percent, kappa 0.55. The most common error is a neutral question scored as negative. VADER agrees on 56 percent.");
  const order = ["personal_story", "promotion", "lifestyle_tips", "emotional_support", "medical_education", "humor_entertainment"];
  s.addChart(pres.charts.BAR, ["share_positive", "share_neutral", "share_negative"].map((k) => ({ name: nice(k.replace("share_", "")), labels: order.map(nice), values: order.map((c) => D.sentiment[c][k]) })), {
    x: 0.5, y: 1.6, w: 7.5, h: 5.1, ...chartBase(), barDir: "bar", barGrouping: "stacked", catAxisOrientation: "maxMin", valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 1,
    chartColors: [C.accent3, C.accent4, C.accent2], barGapWidthPct: 40, showValue: true, dataLabelPosition: "ctr", dataLabelFormatCode: "0%", showLegend: true, legendPos: "b", showTitle: true, title: "Average share of comments per video", altText: "Stacked bars of positive, neutral and negative comment shares by content type",
  });
  card(s, 8.3, 1.75, 4.4, 4.8);
  text(s, [{ text: "How to read it", options: { bold: true, fontSize: 19, color: C.text2, breakLine: true, paraSpaceAfter: 8 } }, ...bulletList(["Up to 12 comments per video, 230 videos. Rows below 100% include a few unclear comments", `Arabic comments score negative more often: ${pct(D.sentiment_lang.ar.negative)} versus ${pct(D.sentiment_lang.en.negative)} in English`, `On 242 comments labelled by AI, the model agrees on ${pct(D.sentiment_check.find((x) => x.language === "en").accuracy)} in English and ${pct(D.sentiment_check.find((x) => x.language === "ar").accuracy)} in Arabic`, "Main error: a plain question is scored as negative"], 7)], 8.55, 1.95, 3.9, 4.4, { fontSize: 17 });

  s = slide("CONTENT", `Whisper transcribed all ${D.gate.speech} clips that contain speech`,
    `Silero VAD checks every clip first. Clips where less than 20 percent of the sound is speech are not transcribed, because Whisper invents words from music. Whisper large-v3 then transcribed all ${D.gate.speech} remaining clips, about 46,000 words. In the first test run all clips failed because an audio library had changed; we replaced the loader. The repeat check first flagged 58 transcripts, 52 of them Arabic: it counted bytes, and Arabic letters take two. We corrected it, and ${D.transcripts.flagged} transcripts are now flagged for listening. We have not measured word error rate against a human transcript.`);
  s.addChart(pres.charts.DOUGHNUT, [{ name: "Clips", labels: ["Speech", "Music or silence"], values: [D.gate.speech, D.gate.n - D.gate.speech] }], {
    x: 0.5, y: 1.65, w: 4.9, h: 4.6, ...chartBase(), holeSize: 58, chartColors: [C.accent1, C.accent3], showLegend: true, legendPos: "b", showPercent: false, showValue: true, dataLabelFormatCode: "0", dataLabelColor: C.background1, dataLabelFontBold: true, showTitle: true, title: "Clips by speech content", altText: "Doughnut: clips with speech versus music or silence",
  });
  rows(s, [["Why a speech detector comes first", "Whisper invents words from music, so clips under 20% speech are skipped"], ["What we got", `About 46,000 words, from ${D.transcripts.ar} Arabic, ${D.transcripts.en} English and ${D.gate.speech - D.transcripts.ar - D.transcripts.en} other clips`], ["What still needs a listen", `${D.transcripts.flagged} transcripts look weak: songs, repeated words or unclear dialect`], ["A bias we found and fixed", "Our repeat check wrongly flagged normal Arabic speech, so we corrected it"]], 5.9, 1.75, 6.8, 1.15);

  s = slide("CONTENT", "We compared six models, from rules to a fine-tuned LLM",
    "Each step up has to earn its complexity. The majority class and keyword rules need no training. TF-IDF is a cheap trained baseline. Then approach A from the brief, a multilingual encoder, and approach B, a small LLM with QLoRA compared with the same model using examples in the prompt.");
  table(s, [[head("Model"), head("Trained on our labels?"), head("Why it is here")],
    ["Majority class", "No", "The floor: always answers the most common class"], ["Keyword rules", "No", "Zero-training baseline built from simple word lists"], ["TF-IDF + logistic regression", "Yes", "Cheap, strong on small data, and easy to explain"],
    ["XLM-RoBERTa base", "Yes, all weights", "Approach A: an encoder that reads English and Arabic"], ["Qwen2.5 1.5B, few-shot", "No, examples in the prompt", "The LLM baseline: what it knows without training"], ["Qwen2.5 1.5B, QLoRA", "Yes, small adapters only", "Approach B: the same LLM after fine-tuning"]],
  0.6, 1.75, 12.1, [3.7, 3.4, 5.0], { fontSize: 16, rowH: 0.6 });
  text(s, "Every model uses the same split. Settings are chosen on validation data only.", 0.6, 6.25, 12.1, 0.4, { color: C.text2, bold: true });

  s = slide("CONTENT", "We fine-tuned two models: all of XLM-RoBERTa, and small adapters on Qwen",
    "Both models read the caption, the bio and the transcript of the same 171 training videos. XLM-RoBERTa stops when validation macro-F1 stops improving: best epoch 7 for content type and 4 for presenter type. QLoRA keeps the base model frozen in 4-bit form and trains small adapter matrices, so it fits on a free GPU. The adapters are saved, about 74 MB each.");
  table(s, [[head("Setting"), head("XLM-RoBERTa (approach A)"), head("Qwen2.5 1.5B with QLoRA (approach B)")],
    ["What is trained", "All weights", "Small adapters, rank 16"], ["Base model", "Full size", "Frozen, stored in 4 bits"], ["Training videos", "171", "171"], ["Passes over the data", "Up to 12, best was 7 and 4", "3"],
    ["Learning rate", "0.00003", "0.0002"], ["When to stop", "When validation stops improving", "Fixed number of passes"], ["Text used", "Caption, bio and transcript", "Caption, bio and transcript"]], 0.6, 1.7, 12.1, [3.3, 4.3, 4.5], { fontSize: 15, rowH: 0.49 });
  text(s, [{ text: "Small classes are protected: ", options: { bold: true, color: C.text2 } }, { text: "the encoder's training loss gives rare classes more weight." }], 0.6, 6.1, 12.1, 0.45);

  // ================= RESULTS
  startSection("Results");
  divider("What we found: classifiers", "Reproducing content type and presenter type from text", "First content type, then presenter type, then the errors.");

  const results = (title, sc1, chartTitle, items, notes) => {
    const r = slide("CONTENT", title, notes);
    const models = [...ORDER].sort((a, b) => sc1[b].macro_f1 - sc1[a].macro_f1);
    bars(r, chartTitle, models.map((m) => MODEL[m]), models.map((m) => sc1[m].macro_f1), { x: 0.5, y: 1.6, w: 6.7, h: 3.0 }, { dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.8 });
    table(r, [[head("Model"), head("Accuracy", "center"), head("Kappa", "center"), head("Macro-F1, 95% range", "center"), head("Videos", "center")], ...models.slice(0, 4).map((m) => [MODEL[m], ...[f2(sc1[m].accuracy), f2(sc1[m].kappa), `${f2(sc1[m].macro_f1_lo)} to ${f2(sc1[m].macro_f1_hi)}`, String(sc1[m].n)].map((t) => ({ text: t, options: { align: "center" } }))])],
      0.6, 4.75, 6.6, [2.45, 0.95, 0.75, 1.7, 0.75], { fontSize: 12, rowH: 0.36, margin: [0.03, 0.06, 0.03, 0.06] });
    card(r, 7.6, 1.75, 5.1, 4.9);
    text(r, [{ text: "Why", options: { bold: true, fontSize: 20, color: C.text2, breakLine: true, paraSpaceAfter: 8 } }, ...bulletList(items)], 7.9, 1.95, 4.5, 4.5, { fontSize: 18 });
  };
  results("Content type: the fine-tuned LLM has the best score", ct, "Content type: macro-F1 on test videos",
    ["QLoRA is the only model that gets the humor video right and also finds lifestyle and promotion. These classes have 1 or 2 test videos, so they move macro-F1 a lot", "It beats keyword rules clearly (p\u00A0<\u00A00.001)", "Its lead over TF-IDF is not proven: 7 answers fixed, 4 broken (p\u00A0=\u00A00.55)", "Few-shot Qwen answered \u201Cpromotion\u201D for 35 of 38 videos"],
    "All models are scored on the same 38 test videos. The 95 percent range for QLoRA is wide, 0.30 to 0.81, because four of the six classes have only one or two test videos. The few-shot result is fragile: in our earlier test with one example per class and no transcripts it scored 0.29. So do not quote the full jump from 0.05 to 0.69 as the exact effect of fine-tuning.");
  results("Presenter type: fine-tuning helps here too", pt, "Presenter type: macro-F1 on test videos",
    ["Bios and speech often reveal the role, and fine-tuning teaches the LLM to use that", "QLoRA got every doctor and every patient right (31 videos)", "Against few-shot it fixes 14 answers and breaks none (p\u00A0<\u00A00.001)", "Against TF-IDF it fixes 5 and breaks none, which is close but not proven (p\u00A0=\u00A00.06)"],
    "This is the result the brief asks for: the fine-tuned model beats the zero-training baselines. Kappa is 0.73 against the AI-drafted labels. Fine-tuning did not improve macro-F1 compared with our earlier short test, 0.57 both times, but this time all 38 videos are scored. It never predicts other correctly. Coach and clinic have one test video each.");

  s = slide("CONTENT", "Errors cluster in the small and vague classes",
    "Rows are the reference label, columns the prediction. Doctor and patient are all correct. Other is a catch-all class: 4 of 5 are read as patient and 1 as doctor. For content type, QLoRA misses both emotional support videos: one is read as a personal story and one as medical education.");
  const cm = D.confusion_presenter;
  table(s, [[head("Reference label"), ...cm.labels.map((l) => head(nice(l), "center"))], ...cm.rows.map((r, i) => [{ text: nice(cm.labels[i]), options: { bold: true } }, ...r.map((v, j) =>
    ({ text: String(v), options: { align: "center", bold: v > 0, color: v > 0 && i === j ? C.background1 : C.text1, fill: { color: v === 0 ? C.background1 : i === j ? C.accent1 : C.accent6 } } }))])],
  0.6, 2.2, 7.0, [1.75, 1.15, 0.95, 1.0, 1.0, 1.15], { fontSize: 15, rowH: 0.62 });
  text(s, "Presenter type, QLoRA model: columns show the prediction", 0.6, 1.7, 7.0, 0.35, { fontSize: 15, bold: true, color: C.text2 });
  text(s, "Dark = correct, light = wrong. 38 test videos.", 0.6, 6.2, 7.0, 0.3, { fontSize: 13, color: C.accent5 });
  rows(s, [["\u201COther\u201D is often read as patient", "It is a catch-all class with no clear wording of its own"], ["Emotional support is missed", "Content type: both test videos were read as another class"], ["Rare classes cannot be judged", "Coach and clinic have one test video each"]], 8.1, 1.95, 4.6, 1.45);

  const t4 = [["eshre_needs", "ESHRE needs"], ["emotions", "Emotions"], ["journey_stage", "Treatment stage"], ["claim_credibility", "Claim quality"]];
  s = slide("CONTENT", "For Task 4, simple methods beat the language model",
    "Task 4. An AI model labelled 150 videos; no person checked them. 85 were used for training and 65 for testing, with no creator in both. Rules means word lists and the guideline search. Trained means logistic regression on words and rule counts. Claim quality: kappa rises from 0.05 to 0.49. For every feature we keep the method that wins in cross-validation on the training part. Qwen 1.5B was tested with three examples in the prompt, and after QLoRA training on the same 85 videos. QLoRA beats few-shot on needs, emotions and stage, not on claims. Its kappa for stage and claims is near zero, so there it mostly gives the most common answer. It is the best model on two single labels: grief 0.71 and emotional needs 0.68. An answer that could not be read counts as empty, and this run did not record how many there were.");
  s.addChart(pres.charts.BAR, [["rules", "Word rules"], ["supervised", "TF-IDF, trained"], ["llm_fewshot", "Qwen, few-shot"], ["llm_lora", "Qwen, QLoRA"]].map(([k, name]) => ({ name, labels: t4.map((t) => t[1]), values: t4.map((t) => D.task4[t[0]][k]) })), {
    x: 0.5, y: 1.6, w: 7.4, h: 5.0, ...chartBase(), barDir: "col", barGrouping: "clustered", chartColors: [C.accent2, C.accent1, C.accent4, C.accent3], barGapWidthPct: 40, valAxisHidden: true, valAxisMinVal: 0, valGridLine: { style: "none" }, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: true, legendPos: "b", showTitle: true, title: "Macro-F1 on 65 test videos", altText: "Task 4 macro-F1 for word rules, TF-IDF, few-shot Qwen and QLoRA Qwen",
  });
  card(s, 8.3, 1.75, 4.4, 4.85);
  text(s, [{ text: "How to read it", options: { bold: true, fontSize: 20, color: C.text2, breakLine: true, paraSpaceAfter: 8 } }, ...bulletList(["QLoRA beats few-shot on three of four targets, but not the simple methods", "85 training videos are too few for a model that must write a full answer", "QLoRA is best on two single labels: grief and emotional needs", "All 150 videos were labelled by AI, not by a person"])], 8.55, 1.95, 3.9, 4.45, { fontSize: 18 });

  // ================= IMPACT
  startSection("Impact");
  divider("What we found: impact", "How audiences respond, and what they still need", "This part answers the four impact questions as far as the data allows.");

  const adj = q3.adjusted_doctor;
  s = slide("CONTENT", "Of the four impact questions, one has a clear answer today",
    "Question 1: with the trained model, emotional videos get more support, 0.28 on a scale from -1 to 1. With word lists it is 0.15 and not significant. But patients make most of them. Once we adjust for who speaks, the effect is gone, p = 0.72. Question 2: misleading videos have more views, p = 0.04, but this fails the correction for multiple tests, p = 0.07, and disappears after adjusting for content, speaker and language, p = 0.67. The misleading label comes from a model with kappa 0.49, and the guideline statements still need a clinical check. Question 4 changed when we replaced the word lists with a trained model, so it is not settled.");
  const st = (t, col) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: col }, align: "center" } });
  table(s, [[head("Question"), head("What we see"), head("Status", "center")],
    ["1. Do emotional videos get more support than educational ones?", `Yes with the trained model (+${f2(D.impact.q1.contrast.mean_diff)}), but not once we account for who speaks`, st("Explained by Q3", C.accent1)],
    ["2. Does misleading content get more reach?", `Not shown: ${D.impact.q2.n_misleading} misleading videos have more views, but not after adjusting (p = ${f2(D.impact.q2.regression_log_views.p)})`, st("Not shown", C.accent5)],
    ["3. Are doctors and patients received differently?", "Yes: doctors receive less supportive comments, also after adjusting for language", st("Clear", C.accent3)],
    ["4. Which needs are voiced but not addressed?", "Relational needs look under-served; the size depends on the method", st("Indicative", C.accent1)]], 0.6, 1.8, 12.1, [4.6, 5.5, 2.0], { fontSize: 16, rowH: 0.82 });
  text(s, "Tests are corrected for multiple comparisons. All results are associations, not proof of cause.", 0.6, 6.2, 12.1, 0.4, { color: C.text2 });

  s = slide("CONTENT", "Doctors receive less supportive comments than patients",
    `Net support is positive minus negative comments, from -1 to 1. Overall difference ${q3.overall.mean_diff.toFixed(2)}, Cliff's delta ${q3.overall.cliffs_delta.toFixed(2)}, a large effect. Doctors are mostly Arabic and patients mostly English, so we checked each language and adjusted for it: ${adj.coef.toFixed(2)}, 95 percent range ${adj.ci_lo.toFixed(2)} to ${adj.ci_hi.toFixed(2)}, p = 0.0006. In Arabic alone it is not significant, p = 0.077, with 11 patient videos. Main alternative explanation: people ask doctors questions, and the sentiment model often calls questions negative. We tested this on labelled comments: ${D.gap_check.n_doctor} to doctors and ${D.gap_check.n_patient} to patients. The gap per comment is ${D.gap_check.model.gap.toFixed(2)} with the model and ${D.gap_check.reference.gap.toFixed(2)} with the reference labels, so model errors do not explain it. Those labels were also made by AI.`);
  const groups = [["All videos", q3.overall], ["English only", q3.by_language.en], ["Arabic only", q3.by_language.ar]];
  s.addChart(pres.charts.BAR, [{ name: "Doctors", labels: groups.map((g) => g[0]), values: groups.map((g) => g[1].mean_a) }, { name: "Patients", labels: groups.map((g) => g[0]), values: groups.map((g) => g[1].mean_b) }], {
    x: 0.5, y: 1.6, w: 7.2, h: 4.1, ...chartBase(), barDir: "col", barGrouping: "clustered", chartColors: [C.accent2, C.accent3], barGapWidthPct: 60, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: -0.4, valAxisMaxVal: 0.4, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0",
    catAxisLabelPos: "low", showLegend: true, legendPos: "b", showTitle: true, title: "Average net support of comments (-1 to 1)", altText: "Net support for doctors and patients overall and by language",
  });
  table(s, [[head(""), ...groups.map((g) => head(g[0], "center"))], ["Doctor / patient videos", ...groups.map((g) => ({ text: `${g[1].n_a} / ${g[1].n_b}`, options: { align: "center" } }))]], 0.6, 5.85, 7.1, [2.3, 1.6, 1.6, 1.6], { fontSize: 13, rowH: 0.36, margin: [0.03, 0.08, 0.03, 0.08] });
  card(s, 8.1, 1.75, 4.6, 4.85);
  text(s, [{ text: "What it means", options: { bold: true, fontSize: 20, color: C.text2, breakLine: true, paraSpaceAfter: 8 } }, ...bulletList([`The gap stays after adjusting for language, needs and views (${adj.coef.toFixed(2)}, p\u00A0<\u00A00.001)`, "It is clear in English, but uncertain in Arabic (p\u00A0=\u00A00.08)", "A likely reason: patients receive empathy, while doctors receive questions", `It is not just a sentiment error: on ${D.gap_check.n_doctor + D.gap_check.n_patient} comments labelled by AI the gap is ${D.gap_check.reference.gap.toFixed(2)}, against ${D.gap_check.model.gap.toFixed(2)} with the model`])], 8.35, 1.95, 4.1, 4.45, { fontSize: 18 });

  const need = D.impact.q4.table;
  s = slide("CONTENT", "Relational needs take a bigger share in comments than in videos",
    "Shares add to 100 percent within each side. These are shares, not counts: few comments voice any need. Relational needs, partner and family, are 24 percent of the needs in comments and 12 percent of what creators cover. Be open about this: with word lists on both sides, emotional needs led with 1.7x and relational needs had 1.4x. With the trained model on the video side, emotional needs drop to 1.05x and relational needs rise to 2.0x. Relational needs are above 1 in both versions, the emotional gap is not. Comments are still tagged with word lists that have no score.");
  s.addChart(pres.charts.BAR, [{ name: "Needs voiced in comments", labels: need.map((n) => nice(n.need)), values: need.map((n) => n.share_of_need_comments) }, { name: "Needs addressed by creators", labels: need.map((n) => nice(n.need)), values: need.map((n) => n.share_of_creator_coverage) }], {
    x: 0.5, y: 1.6, w: 7.4, h: 5.0, ...chartBase(), barDir: "col", barGrouping: "clustered", chartColors: [C.accent2, C.accent1], barGapWidthPct: 55, valAxisHidden: true, valGridLine: { style: "none" }, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%", showLegend: true, legendPos: "b", showTitle: true, title: "Share of all needs, by side", altText: "Need shares in comments and in creator videos",
  });
  const top = need.find((n) => n.need === D.impact.q4.most_under_addressed);
  card(s, 8.3, 1.75, 4.4, 4.85);
  text(s, top.relative_gap.toFixed(1) + "x", 8.6, 1.95, 3.8, 0.9, { fontSize: 48, bold: true, color: C.accent1, fontFace: "+mj-lt" });
  text(s, [{ text: "larger share of relational needs in comments than in videos", options: { bold: true, color: C.text2, breakLine: true, paraSpaceAfter: 12 } }, ...bulletList(["With word lists on both sides it was 1.4x, and emotional needs led with 1.7x", "So the relational gap holds in both versions, the emotional gap does not", "The comment side has not been scored"])], 8.6, 2.95, 3.8, 3.5, { fontSize: 18 });

  // ================= CLOSE
  startSection("Close");
  s = slide("CONTENT", "What these results cannot tell us yet",
    "Say this plainly. The brief states that a modest model with honest evaluation scores higher than a strong number that cannot be supported.");
  [["AI-made labels", "All reference labels come from AI. A person must check them."], ["Small test set", "38 videos. Four content types have only one or two test videos."], ["Transcripts unchecked", "We did not measure word errors. Arabic dialect is the main risk."], ["Sentiment is imperfect", "It agrees with AI labels on 69% of 242 comments, and on 59% in Arabic."], ["Task 4 is a small test", "85 training and 65 test videos. Some labels have fewer than 10 examples."], ["Associations only", "Engagement and comments are a snapshot. They do not prove cause."]].forEach(([h, b], i) => {
    const x = 0.6 + (i % 3) * 4.1, y = 1.8 + Math.floor(i / 3) * 2.45; card(s, x, y, 3.9, 2.2);
    text(s, h, x + 0.25, y + 0.2, 3.4, 0.45, { fontSize: 19, bold: true, color: C.accent1 }); text(s, b, x + 0.25, y + 0.75, 3.4, 1.35, { fontSize: 18 });
  });

  s = slide("CONTENT", "Three steps turn this into the final result",
    "The full computer run is done. What is left can only be done by people. After the labels are checked, the same notebook runs again with no change to the code, and comments do not need to be paid for again.");
  rows(s, [["Check the labels", "A person confirms or corrects the AI labels, starting with the 38 test videos"], ["Clinical review", "A clinician confirms the 22 guideline statements. We checked the sources online and corrected 5"], ["Run again with checked labels", "Same notebook and same split, then compare with today\u2019s numbers"]], 0.7, 1.85, 11.8, 1.15, 20);

  slide("COVER", "Fine-tuning helps, and who speaks shapes the response", "Close with two messages. First, the fine-tuned small LLM has the best score on both tasks, although its lead over TF-IDF is not yet proven. Second, audiences respond differently to patients and doctors. Then invite questions.")
    .addText([{ text: "Next: human-checked labels, then one more run", options: { breakLine: true } }, { text: "Questions?", options: { bold: true, fontSize: 24, color: C.background1 } }], { placeholder: "body" });

  await pres.writeFile({ fileName: outFile });
  await applyTheme(outFile, THEME);
  console.log("written", path.resolve(outFile));
}
main().catch((e) => { console.error(e); process.exit(1); });
