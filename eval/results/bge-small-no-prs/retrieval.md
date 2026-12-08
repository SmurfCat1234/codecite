File-level retrieval over 101 questions (Hit@k: a gold file is among the top k distinct files).

**All questions** (n=101)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 25% | 54% | 64% | 56% | 0.38 |
| hybrid | 31% | 69% | 76% | 66% | 0.47 |
| hybrid+rerank | 25% | 66% | 77% | 69% | 0.42 |

**Bug reports (issue)** (n=86)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 26% | 51% | 62% | 54% | 0.37 |
| hybrid | 33% | 65% | 72% | 62% | 0.47 |
| hybrid+rerank | 23% | 62% | 73% | 65% | 0.40 |

**Lookups** (n=15)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 20% | 73% | 80% | 65% | 0.42 |
| hybrid | 20% | 93% | 100% | 85% | 0.50 |
| hybrid+rerank | 33% | 93% | 100% | 90% | 0.59 |

