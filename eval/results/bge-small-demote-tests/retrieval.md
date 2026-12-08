File-level retrieval over 101 questions (Hit@k: a gold file is among the top k distinct files).

**All questions** (n=101)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 25% | 56% | 66% | 59% | 0.39 |
| dense | 34% | 67% | 78% | 67% | 0.49 |
| hybrid | 35% | 70% | 75% | 66% | 0.51 |
| hybrid+rerank | 28% | 66% | 79% | 69% | 0.44 |

**Bug reports (issue)** (n=86)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 26% | 53% | 64% | 57% | 0.38 |
| dense | 34% | 64% | 74% | 63% | 0.48 |
| hybrid | 36% | 66% | 72% | 64% | 0.50 |
| hybrid+rerank | 26% | 63% | 77% | 67% | 0.41 |

**Lookups** (n=15)

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | 20% | 73% | 80% | 68% | 0.44 |
| dense | 33% | 87% | 100% | 85% | 0.58 |
| hybrid | 27% | 93% | 93% | 78% | 0.54 |
| hybrid+rerank | 40% | 87% | 93% | 82% | 0.62 |

