File-level retrieval over 101 questions (Hit@k: a gold file is among the top k distinct files).

**All questions** (n=101)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 25% | 54% | 64% | 56% | 0.38 |
| dense | 30% | 61% | 71% | 59% | 0.42 |
| hybrid | 33% | 64% | 71% | 62% | 0.45 |
| hybrid+rerank | 28% | 60% | 73% | 63% | 0.43 |

**Bug reports (issue)** (n=86)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 26% | 51% | 62% | 54% | 0.37 |
| dense | 27% | 55% | 66% | 55% | 0.38 |
| hybrid | 31% | 59% | 67% | 58% | 0.42 |
| hybrid+rerank | 26% | 56% | 69% | 59% | 0.39 |

**Lookups** (n=15)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 20% | 73% | 80% | 65% | 0.42 |
| dense | 47% | 100% | 100% | 82% | 0.65 |
| hybrid | 40% | 93% | 93% | 82% | 0.57 |
| hybrid+rerank | 40% | 87% | 100% | 88% | 0.61 |

