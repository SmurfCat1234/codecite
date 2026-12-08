File-level retrieval over 101 questions (Hit@k: a gold file is among the top k distinct files).

**All questions** (n=101)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 26% | 54% | 64% | 56% | 0.38 |
| dense | 33% | 64% | 78% | 66% | 0.46 |
| hybrid | 28% | 63% | 75% | 63% | 0.43 |
| hybrid+rerank | 29% | 61% | 77% | 67% | 0.44 |

**Bug reports (issue)** (n=86)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 28% | 50% | 60% | 52% | 0.39 |
| dense | 34% | 62% | 74% | 62% | 0.46 |
| hybrid | 30% | 58% | 72% | 59% | 0.43 |
| hybrid+rerank | 28% | 57% | 74% | 64% | 0.41 |

**Lookups** (n=15)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 13% | 80% | 87% | 78% | 0.35 |
| dense | 27% | 80% | 100% | 88% | 0.51 |
| hybrid | 13% | 93% | 93% | 83% | 0.44 |
| hybrid+rerank | 33% | 87% | 93% | 85% | 0.57 |

