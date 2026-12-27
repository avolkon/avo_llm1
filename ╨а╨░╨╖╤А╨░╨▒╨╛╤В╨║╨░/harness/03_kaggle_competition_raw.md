Page image: https://www.kaggle.com/open-graph/images/Competitions/165435

MEPhI: LLM: NER: Product Attributes | Kaggle

# MEPhI: LLM: NER: Product Attributes

Extract canonical product attributes from Russian fashion cards (title, description, photo). Closed vocabs, MEPhI LLM course homework.

## MEPhI: LLM: NER: Product Attributes

# MEPhI: LLM: NER: Product Attributes

Homework for the MEPhI master’s LLM course. Extract canonical product attributes from a fashion card: title, description, and an optional photo URL.

## Description

Catalog text is messy. Search filters need closed-vocab slots. Train has no gold labels — build your own supervision (regex, gazetteers, prompting, a small model). Hidden eval was labeled with a vision LLM and then clipped to `vocabs.json`.

Input: `title`, `description`, `photo_url` (may be empty). Output: JSON lists in the slot columns.

## Goal

Label every row in `test.csv`. Allowed values are only those in `vocabs.json`. If the attribute is not present, predict `[]`. Do not invent classes.

Slots: `colors`, `materials`, `length`, `size`, `category`, `pattern`, `occasion`, `season`, `brand`, `heel`, `fit`.

## Evaluation

Mean per-slot set micro-F1 (all slots, order ignored). Public ≈ 30% of test, private ≈ 70%. Course grade uses private plus the notebook.

Submit CSV: `id,colors,materials,length,size,category,pattern,occasion,season,brand,heel,fit` with JSON lists, e.g. `["Белый"]` / `[]`.

## Code requirement

Clean Kaggle Notebook: baseline + real submission, rerunnable. CSV-only without the notebook does not count.

## Timeline

Deadline: 31 December 2026, 23:59 UTC.

## Prizes

None. Course credit.

## Organization

Individual only. Restricted to the course email list. Five submissions per day, two final submissions.

Start

4 months ago

4 days to go

# MEPhI: LLM: NER: Product Attributes

Homework for the MEPhI master’s LLM course. Extract canonical product attributes from a fashion card: title, description, and an optional photo URL.

Catalog text is messy. Search filters need closed-vocab slots. Train has no gold labels — build your own supervision (regex, gazetteers, prompting, a small model). Hidden eval was labeled with a vision LLM and then clipped to `vocabs.json`.

Input: `title`, `description`, `photo_url` (may be empty). Output: JSON lists in the slot columns.

## Goal

Label every row in `test.csv`. Allowed values are only those in `vocabs.json`. If the attribute is not present, predict `[]`. Do not invent classes.

Submit CSV: `id,colors,materials,length,size,category,pattern,occasion,season,brand,heel,fit` with JSON lists, e.g. `["Белый"]` / `[]`.

Clean Kaggle Notebook: baseline + real submission, rerunnable. CSV-only without the notebook does not count.

## Organization

Individual only. Restricted to the course email list. Five submissions per day, two final submissions.

### Evaluation

# Evaluation

Metric: mean per-slot set micro-F1.

For each slot, treat predicted and gold values as sets on every row, count micro TP/FP/FN, compute F1. Average the slot F1s (colors, materials, length, size, category, pattern, occasion, season, brand, heel, fit).

Empty `[]` is valid. Predicting empty everywhere scores near 0 on slots that have gold values.

## Submission

`id,colors,materials,length,size,category,pattern,occasion,season,brand,heel,fit
0079e036aa5677a0,["Серый"],["Шерсть"],[],[],["свитеры"],[],["Повседнев"],["Зима"],[],[],["Regular"]
`

- one row per `id` in `test.csv`;
- lists as JSON in the cell;
- names from `vocabs.json` only.

Public ≈ 30% (`Usage=Public`), private ≈ 70%. Grade uses private.

Code: `kaggle_metric.py`, function `score`.

### Citation

Fedor Kurushin. MEPhI: LLM: NER: Product Attributes. https://www.kaggle.com/competitions/mephi-llm-ner-product-attributes, 2026. Kaggle.

## Competition Host

Fedor Kurushin

## Prizes & Awards

Kudos

Does not award Points or Medals

## Participation

47 Entrants

36 Participants

36 Teams

140 Submissions