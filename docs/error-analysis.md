# Error analysis

The first 50-question run produced 40 exact answers. In each of the five cases below, retrieval returned the gold passage within the answer budget. The question parser rejected it before the score gate. After targeted fixes, the same set scored 45/50. This is a post-analysis retest and the 50 questions have been inspected.

| Case | Observed failure | Cause | Change and result |
| --- | --- | --- | --- |
| T06 · Sports-trial sign-ups | Withheld N09-P01 | Tokenization split the hyphenated form into an unknown word. | Normalize the hyphenated signup phrase before checking qualifiers. Now cites N09-P01. |
| T24 · Orientation time and venue | Returned N14-P01 and missed N14-P02 | The future auxiliary “will” triggered the unsupported-qualifier guard on the second clause. | Allow “will” as a generic auxiliary. Both passages are now cited. |
| T27 · Library membership card pickup | Withheld N03-P03 | The topic matcher consumed “library membership” and left “card” as a qualifier. | Recognize the longer noun phrase first. Now cites N03-P03. |
| T31 · Charge for one transcript | Withheld N18-P02 | “Charged” missed the fee intent and the singular request left “one” unmatched. | Recognize the fee verb and the one-transcript topic phrase. Now cites N18-P02. |
| T33 · Lab induction cutoff | Withheld N15-P01 | “By when” was classified as a date question. | Treat “by when” as deadline language. Now cites N15-P01. |

Five answerable questions still abstain. The parser does not safely handle “per paper” (T07), “swapping a class” (T28), the contracted and idiomatic resit request (T29), misplacing a student ID (T35), and “showcase competition” (T49). The gold evidence appears within the top five in all five cases. Unsupported qualifiers, such as spring intake and weekly passes, continue to abstain. Allowing arbitrary leftover words would erase that protection.

The conflict study has three false alarms on equivalent rewordings. Lowercasing and terminal-period normalization address formatting duplicates only. Extracting comparable values and scope, such as intake, semester, and fee unit, is the next comparison to test on independent questions.

The PDF benchmark regressed on R05. Short table and prose chunks promoted a similarly titled fee document or a different page of the revised form. The right B.Des page fell outside the top three. The nine PDF questions were authored from inspected pages and measure retrieval on this particular collection.
