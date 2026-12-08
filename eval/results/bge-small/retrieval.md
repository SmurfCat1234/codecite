File-level retrieval over 101 questions (Hit@k: a gold file is among the top k distinct files).

**All questions** (n=101)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 25% | 54% | 64% | 56% | 0.38 |
| dense | 31% | 63% | 78% | 66% | 0.46 |
| hybrid | 31% | 68% | 74% | 65% | 0.47 |
| hybrid+rerank | 27% | 63% | 75% | 66% | 0.43 |

**Bug reports (issue)** (n=86)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 26% | 51% | 62% | 54% | 0.37 |
| dense | 31% | 60% | 74% | 63% | 0.45 |
| hybrid | 34% | 64% | 71% | 62% | 0.47 |
| hybrid+rerank | 26% | 59% | 72% | 64% | 0.40 |

**Lookups** (n=15)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 20% | 73% | 80% | 65% | 0.42 |
| dense | 27% | 80% | 100% | 85% | 0.53 |
| hybrid | 13% | 93% | 93% | 78% | 0.46 |
| hybrid+rerank | 33% | 87% | 93% | 82% | 0.57 |

