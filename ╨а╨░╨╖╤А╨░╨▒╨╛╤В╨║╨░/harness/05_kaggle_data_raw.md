Page image: https://www.kaggle.com/open-graph/images/Competitions/165435

MEPhI: LLM: NER: Product Attributes | Kaggle

# MEPhI: LLM: NER: Product Attributes

Extract canonical product attributes from Russian fashion cards (title, description, photo). Closed vocabs, MEPhI LLM course homework.

## MEPhI: LLM: NER: Product Attributes

# Data

Naitii fashion cards (search freeze 2026-09-02). `title` / `description` are catalog text. `photo_url` is the first product photo when present. No slot labels in train.

## Files

| file | rows | columns |
| --- | --- | --- |
| train.csv | 12000 | id, title, description, photo_url |
| test.csv | 400 | id, title, description, photo_url |
| sample_submission.csv | 400 | id, colors, materials, length, size, category, pattern, occasion, season, brand, heel, fit |
| vocabs.json | | closed lists for all slots |

`id` is a hash of normalized title+description. Split on unique text: no card is in both train and test.

License: CC BY-NC 4.0.

Hidden `solution.csv` is only for scoring.

## Files

## Size

7.82 MB

## Type

csv, json, py

## License

Unset

### kaggle_metric.py(2.62 kB)

get_app

To see this data you need to agree to the competition rules. Please sign in or register to accept the rules.

## Data Explorer

- code

kaggle_metric.py
- calendar_view_week

sample_submission.csv
- calendar_view_week

test.csv
- calendar_view_week

train.csv
- vocabs.json

## Summary