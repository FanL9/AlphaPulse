# RAG evaluation

## Retrieval (top 5 passages of the question's channel)

Document level: a passage from a gold document. Evidence level: the passages contain the answer evidence.

| mode          |   doc_hit@3 |   doc_hit@5 |   doc_mrr@5 |   evidence_hit@5 |   evidence_mrr@5 |   questions |   leaks |
|:--------------|------------:|------------:|------------:|-----------------:|-----------------:|------------:|--------:|
| vector        |       0.944 |       0.944 |       0.815 |            0.944 |            0.657 |          18 |       0 |
| bm25          |       0.944 |       0.944 |       0.917 |            0.944 |            0.828 |          18 |       0 |
| hybrid        |       1     |       1     |       1     |            1     |            0.875 |          18 |       0 |
| hybrid_rerank |       1     |       1     |       0.972 |            1     |            0.849 |          18 |       0 |

Averaged per question group first:

| mode          |   doc_mrr@5 |   evidence_hit@5 |   evidence_mrr@5 |   groups |
|:--------------|------------:|-----------------:|-----------------:|---------:|
| vector        |       0.817 |            0.933 |            0.628 |       15 |
| bm25          |       0.933 |            0.967 |            0.827 |       15 |
| hybrid        |       1     |            1     |            0.85  |       15 |
| hybrid_rerank |       0.967 |            1     |            0.819 |       15 |

Evidence MRR@5 by channel:

| mode          |   filing |   news |
|:--------------|---------:|-------:|
| vector        |    0.719 |  0.167 |
| bm25          |    0.806 |  1     |
| hybrid        |    0.859 |  1     |
| hybrid_rerank |    0.83  |  1     |

## Generation (hybrid retrieval, 4 filing + 2 news passages)

|                           |   value |
|:--------------------------|--------:|
| answerable questions      |  18     |
| faithfulness              |   1     |
| citation_precision        |   1     |
| completeness              |   0.938 |
| completeness (per group)  |   0.926 |
| citations_valid           |   1     |
| point_in_time             |   1     |
| wrongly refused           |   0     |
| control questions         |   1     |
| control questions refused |   1     |
