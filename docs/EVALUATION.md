# Evaluation

The evaluation compares five open language models on the same content-generation tasks. The results and
their discussion are in the thesis; this document describes how the data was produced and how to export it.

## Scope

- **Models:** the five models listed in the [README](../README.md#language-models), all with Q4_K_M quantization.
- **Tasks:** summary, flashcards, quiz and RAG chat.
- **Excluded:** the study planner. It is rule-based and uses no language model, so it is not part of the
  model comparison.

## Dataset

Five PDF documents from one Cloud Computing course:

| Unit | Topic | Quantitative | Qualitative |
| --- | --- | --- | --- |
| 2 | Architecture | Yes | Yes |
| 3 | Scalability and Fault Tolerance | Yes | – |
| 5 | Virtualisation | Yes | – |
| 7 | Security Architecture | Yes | – |
| 9 | Hadoop | Yes | – |

The PDFs and exported results are not included in this repository.

## Method

For each document and model, one summary, one flashcard set and one medium-difficulty quiz were generated,
and the same five questions were asked in the chat. The final export (23 December 2026) contains:

| Summaries | Flashcard sets | Flashcards | Quizzes | Quiz questions | Chat answers |
| --- | --- | --- | --- | --- | --- |
| 25 | 25 | 279 | 25 | 592 | 126 |

One chat question was asked twice (Phi-3.5 Mini, Unit 9), which gives 126 answers instead of 125.

**Quantitative evaluation (five documents).** The application records generation time, number of model calls,
output counts, requested and delivered quiz questions, and chat response time.

**Qualitative evaluation (Unit 2).** The generated content was examined in detail for one document. This
assessment was AI-assisted and is preliminary.

The evaluated version is commit `423c6a7`. The Unit 2 content and the first five chat answers
were generated on the commit before it (`d29d95c`); the summary, flashcard and quiz generation code is
identical in both.

## Export

Run from the project folder, on the machine that holds the data:

```bash
python -m backend.evaluation_export --email <account> --out exports/
```

`--document <id>` and `--model <model-id>` narrow the export and can be repeated. The command only reads the
database and calls no model. It creates a new folder, `tutorflow-evaluation-<timestamp>/`, with:

- `export.json`: the complete data, including source passages and metrics
- `export.md`: the same content in readable form
- `by-document/<document>/<model>.md`: one file per document and model

Exports contain the account's email address and chat content. Do not commit or publish them unreviewed.

`backend/evaluation_reset.py` **deletes** an account's generated content, to start a new evaluation. It is a
dry run unless `--apply` is given, and is not needed for exporting.

## Limitations

- All documents come from one course, so the results may not apply to other subjects or languages.
- Each combination was generated once, so variation between runs was not measured.
- The qualitative assessment covers one document. It is preliminary and AI-assisted, and does not replace
  a review by human experts.
- Quizzes are built partly from each model's own flashcards, and their automatic size depends on them.
  Quiz results therefore reflect both steps.
- Generated content passes through rule-based validation, so the results describe each model within this
  application, not the model alone.
- Generation times depend on the hardware and its load. The export does not record the GPU type.
