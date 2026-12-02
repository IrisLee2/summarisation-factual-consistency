# Text summarisation and factual consistency

Re-implementation (December 2026) of an independent undergraduate project first carried out in 2022–23. The original files were not retained; all code and results here are from the re-implementation.

## What it does

1. Fine-tunes `t5-small` on a 20,000-article subset of CNN/DailyMail (v3.0.0), with separate validation (1,000) and test (1,000) subsets drawn from the official splits.
2. Compares the fine-tuned model with a Lead-3 extractive baseline, and with the pretrained checkpoint before fine-tuning, using ROUGE-1/2/L F1 on the test subset.
3. Manually checks summaries for a random sample of 50 test articles against the source articles, recording unsupported statements, entity errors and attribution errors.

## Results

Automatic evaluation, 1,000-article test subset (from `results.json`):

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Lead-3 | 40.31 | 17.58 | 25.07 |
| T5-small, pretrained | 39.15 | 17.47 | 27.22 |
| T5-small, fine-tuned | 41.45 | 18.96 | 28.84 |

Fine-tuning reduced validation loss from 2.48 to 1.75. Beam search with 4 beams was selected on 200 validation articles.

Manual check, 50 test articles (from `annotation_summary.json`):

| System | Summaries checked | With any error | Unsupported statement | Entity error | Attribution error |
|---|---|---|---|---|---|
| T5-small, fine-tuned | 50 | 15 (30%) | 15 | 7 | 7 |
| Lead-3 | 50 | 0 | 0 | 0 | 0 |

Error types overlap. Any summary with an entity or attribution error was also recorded as containing an unsupported statement, so that column equals the total. Of the 15 T5 summaries with errors, 4 had an entity error only, 4 an attribution error only, 3 had both, and 4 had an unsupported statement of another kind (for example, a conditional possibility stated as fact). All 50 Lead-3 summaries were also confirmed by string matching to be verbatim extracts of their articles.

The fine-tuned model scored slightly higher than Lead-3 on all three ROUGE measures, but 15 of its 50 checked summaries contained a factual error, against none for the extractive baseline. In this sample the system with the higher overlap score was the less faithful one. Typical errors were statements or actions attached to the wrong person, and one entity substituted for another when sentences were compressed or merged.

## Limitations

- The public `t5-small` checkpoint was pretrained on a task mixture that already included CNN/DailyMail summarisation, so fine-tuning is continued task-specific training.
- One annotator, 50 articles: error rates are indicative, and no inter-annotator agreement is available.
- Single training run with one random seed, on a subset of the training data. ROUGE differences of about one point are small relative to this.
- ROUGE-L is computed over each summary as a single sequence (`rougeL` in `rouge-score`). It is lower than, and not comparable with, the sentence-split ROUGE-Lsum usually reported for this dataset.
- Lead-3 uses a rule-based sentence splitter that can split early on abbreviations.

## Files

- `t5_summarisation_factual_consistency.ipynb`: full pipeline (runs on a Colab T4 GPU).
- `results.json`: configuration and automatic-evaluation results.
- `predictions_test.csv`: test articles, references and system summaries.
- `annotation_sheet_completed.csv`: manual checks, with evidence notes (in Chinese) for every recorded error and borderline case.
- `annotation_summary.json`: counts derived from the annotation sheet.

