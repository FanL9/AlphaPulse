# What each agent stage adds (Phase 8)

12 stored cases, no new LLM call. The stages are cut out of the same runs; this is not a set of separate runs without a stage.

| Stage | Statements | Figures found in cited passages or model data | Statements with a citation | Citations that do not exist | Mean seconds |
|---|---:|---:|---:|---:|---:|
| Quant forecast | 0 | Parts add up to the forecast | | | 2.1 |
| + filings | 29 | 43 of 43 (100.0%) | 100.0% | 0 | 18.9 with news |
| + news | 91 | 140 of 140 (100.0%) | 100.0% | 0 |  |
| + debate | 150 | 616 of 620 (99.4%) | 46.7% | 0 | 11.6 |
| + supervisor | 69 | 174 of 174 (100.0%) | 49.3% | 0 | 33.9 |

**Time leakage.** 151 sources, 0 available after the forecast time; 41 filings checked against the SEC acceptance time, 0 late. Model training ended 2026-11-11.

**Does the citation support the sentence?** Stored LLM judges on 69 final sentences: 79.7% fully supported according to both, 4 rejected by at least one, 12 where they disagree. On 60 findings of 10 other cases: 93.3%. Word overlap does not separate good from bad sentences well (0.50 against 0.46), so it does not replace the judges.

**Debate.** It lowered the confidence cap in 3 of 12 cases; code dropped 7 reasons without a basis.

**What happened next.** The forecast picked the right side of the median in 3 of 12 cases. Findings from filings alone took a side 4 of 6 times correctly, filings with news 6 of 7. Final confidence did not help: medium 0 of 6 right, low 3 of 6. 12 cases on 2 dates; far too few to judge skill.

**Cost.** Not recorded in the stored runs, so their cost is unknown; runs from now on store `usage`. Visible text alone is at least 20,154 tokens per case.

**Not measured:** independent runs without a stage (needs paid LLM calls); LLM-judged support for findings and debate points of these 12 cases; actual token cost of the stored runs; answer quality as rated by people.
