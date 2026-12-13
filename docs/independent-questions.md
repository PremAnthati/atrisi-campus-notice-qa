# Independent question set

## Prompt for participants

Imagine you just joined a campus and have a notice-search assistant. Write four or five questions you would really ask about deadlines, campus services, applications, or required documents. Use your own words. Include a question with more than one part if you would naturally ask one. Please skip names, student numbers, and other personal information. Send only the questions. You do not need to see the notice collection or check that an answer exists.

## Collection and labeling

Ask four or five people who have seen neither the fictional notices nor the existing questions. Collect 15–20 prompts before showing the corpus or running the app. Preserve the wording, including questions outside corpus coverage. Use anonymous IDs and keep contributors’ names and contact information out of the input file.

After collection, a reader compares each question with the notices and assigns a type, answer state, and every supporting passage ID. Record missing details as verbatim question spans. Give conflicting variants their own evidence IDs and exclude them from accepted answer citations. Have a second reader resolve uncertain labels against the corpus before looking at any app output.

The import file uses the same schema as the project benchmark. For example, this hypothetical row illustrates a label for an unsupported subject.

```json
[
  {
    "id": "X01",
    "type": "unanswerable",
    "state": "not in notices",
    "question": "Is a campus gym induction required on weekends?",
    "support": []
  }
]
```

Run the independent split with the existing development calibration. The evaluator validates the test size, duplicate questions, passage IDs, and state labels.

```bash
.venv/bin/python -m campus_qa.evaluation --blind /path/to/independent-labeled.json \
  --output results/evaluation-with-independent.json
```
