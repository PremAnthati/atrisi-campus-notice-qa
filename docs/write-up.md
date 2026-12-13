# What makes a campus-notice answer trustworthy?

A student asking when registration closes needs the right intake and time zone. A student asking what to bring needs the actual document list. Campus information is often spread over separate circulars. When an archive disagrees, a convincing answer can be worse than an explicit gap.

Atrisi begins with 18 fictional notices with stable passage IDs. BM25 retrieves literal terms and MiniLM retrieves similar wording. Weighted reciprocal rank fusion combines the lists and a deterministic reranker promotes one candidate for each recognized topic and requested fact. The answer layer serves excerpts from retrieved passages. It checks a corpus-wide disagreement map before serving a fact, so a contradictory edition can block an answer even when that edition falls outside the returned hits.

## What the benchmark showed

The original 26 questions served as development data. The 50 new project-authored questions covered single facts, multi-part requests, paraphrases, contradictions, and unsupported questions. BM25 achieved 87.0% Recall@3, compared with 97.1% for MiniLM. Weighted hybrid fell to 92.4% on its own. The reranker recovered 97.1% and reached 0.981 MRR@12, compared with 0.953 for MiniLM. Retrieval and the answer policy are separate checks. All methods withheld claims on all nine abstention cases, while the final pipeline still withheld five answerable questions.

The development sweep chose 25% lexical and 75% semantic weight. Equal weighting gave 95.7% Recall@3 on development after reranking, compared with 100% at 25% lexical weight. A 0.30 minimum cosine was the strongest tested cutoff that retained all 29 development claims. The cutoff adds an evidence gate. It is a similarity score and was not calibrated to probabilities.

Inspecting the first 50-question run explained several misses. Some came from a qualifier guard rejecting ordinary wording even when the correct passage had already been found. Five narrow fixes moved exact answers from 40/50 to 45/50 on the same set. Those cases have now been seen. The supplied independent collection protocol can test transfer without letting contributors see the corpus first.

## Evidence, generation, and real PDFs

In 51 counterfactual conflict cases, the checker caught all 24 seeded contradictions. It left 24 exact or case-only duplicates alone and falsely flagged three equivalent paraphrases. A production conflict model would need structured values and effective dates, and should distinguish superseded instructions from simultaneous disagreements.

The optional Qwen mode receives only passages that the answer layer already accepted. Constrained decoding, exact citation checks, a quantity guard, and an entailment prompt prevent many bad drafts from reaching the interface. Final developer review found 31/31 supported claims in both modes. The generated mode copied 28 claims verbatim and added about half a second of median latency. In this sample, the small amount of paraphrasing gave little practical benefit for the cost in response time.

The real-data study used 65 public academic PDFs. On 201 processed pages, 69 were too sparse for reliable native extraction. OCR recovered 66, and row-level extraction preserved 454 table rows. Using page-linked text windows, tables, and date tokens raised page Recall@3 from 4/9 to 8/9 on locally labeled probes. The revised fee table still produced a ranking miss. This measures ingestion and page retrieval. The curated topic and scope rules have yet to be validated for answer generation over the public documents.

At larger scale, I would version the corpus by document checksum, index only changed pages, and retain old revisions for conflict and audit history. A fixed set of independent questions would be the release gate for both quality and latency.
