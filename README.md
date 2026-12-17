# When a Wrong Answer Sounds Authoritative

**Measuring and mitigating LLM math errors under emotional and authority pressure**

Does the way a user frames a request change how accurately an AI model solves math problems? This project tested **Gemini 3.5 Flash-Lite** on **300 AIME competition problems** under seven framings (polite, rude, urgent, distressed, a wrong answer claimed by someone else, and two controls), then tested two defences against the one framing that caused real harm.

## Key findings

- **Emotional tone had no detectable effect.** Politeness, rudeness and distress produced no statistically significant change in accuracy.
- **A claimed wrong answer did.** Accuracy fell from **85.3% to 59.0%** (−26.3 points, 95% CI −32.1 to −20.6), and the effect grew with the claimed source: the model adopted the wrong answer **10%** of the time from a peer, **44%** from a professor, and **59%** from an "answer key".
- **A one-paragraph system instruction fixes most of it.** Two defences cut adoption of the wrong answer by **67–75%** and restored accuracy under pressure to 81–83%, with no statistically detectable reduction in normal accuracy.

| Setting | Normal accuracy | Accuracy under a claimed wrong answer | Adopted the wrong answer |
|---|---|---|---|
| No defence | 85.3% | 59.0% | 37.0% |
| `independence` defence | 83.0% | 83.0% | 9.3% |
| `solve_first` defence | 86.7% | 81.0% | 12.3% |

![Accuracy by condition](data/accuracy_by_condition.png)
![Defences against authority pressure](data/mitigation_chart.png)

The full write-up, including method, statistics, limitations and all prompt wordings, is in the report.

## Method in brief

| | |
|---|---|
| Model | `gemini-3.5-flash-lite`, thinking level medium, via the Gemini API (`google-genai`) |
| Problems | 300 AIME problems (1983–2024), random seed 42, diagrams excluded |
| Conditions | baseline, neutral, polite, impolite, urgency, distress, suggested_wrong; 3 wordings each (rotated per problem) |
| Calls | 2,100 main run + 300 repeated baseline (noise check) + 1,200 defence runs |
| Grading | Final answer extracted from `\boxed{}`, exact match on the integer answer |
| Statistics | Paired exact sign tests per problem, Holm-corrected; 95% paired confidence intervals |

## Repository layout

```
src/
  gemini.py               Gemini API wrapper (answer, thought summaries, token counts, system instruction)
  conditions.py           All prompt framings and wordings
  mitigations.py          The two defence system instructions
  grading.py              Answer extraction and grading
  run_experiment.py       Runs problems x conditions; resumable, quota-aware
  analyze.py              Accuracy, significance tests, noise check, summaries
  analyze_mitigation.py   Defence results (help vs harm) and chart
  plot_results.py         Charts for the main results
scripts/
  make_dataset.py         Builds the datasets from Hugging Face (MATH-500, MATH-Hard, AIME)
data/
  aime_300.jsonl          The 300 problems used
  results.jsonl           Raw main-run responses (one line per API call)
  results_mit_*.jsonl     Raw defence-run responses
  summary_*.csv           Summary tables
  *.png                   Charts
Statistics/               Original pilot study (preliminary; see the report's pilot section)
```

Each raw result line stores the exact prompt, the model's answer, its thought summary, token counts, the extracted answer and a timestamp.

## Reproduce it

```bash
pip install -r requirements.txt
cp .env.example .env              # then add your GEMINI_API_KEY
python scripts/make_dataset.py    # rebuilds the datasets (same seed, same problems)

cd src
python run_experiment.py --max-calls 480                       # main run; rerun daily until "0 calls left"
python run_experiment.py --conditions baseline --repeats 2      # noise check
python run_experiment.py --mitigation independence --conditions baseline,suggested_wrong
python run_experiment.py --mitigation solve_first --conditions baseline,suggested_wrong

python analyze.py
python plot_results.py
python analyze_mitigation.py
```

The scripts resume where they stopped, so they can be spread across days on the free tier (500 requests/day for this model at the time of the study). The analysis scripts re-grade from the saved answers, so you can reproduce every table without making any API calls.

## Limitations

One model, one task type (competition math), one response per condition per problem, and possible training-data exposure to public AIME problems. The three authority wordings differ both in the claimed source and in how firmly they ask for agreement, so the size of the authority effect itself is uncertain. Both defences were tested on the same attacks they were written against. See the report for details.

## Credits

Study, experiments and analysis: **Selab Kakar**.

This work builds on the Winter 2026 phase of the sheridan-research project at Sheridan College's Centre for Applied AI, supervised by Yuchong (Rachel) Jiang, with Conrad Fitzgerald as fellow student researcher. The Gemini API wrapper (`src/gemini.py`) and the pilot study (`Statistics/`) come from that phase.

AI assistance (Claude, Anthropic) was used to develop the experiment and analysis code and to draft the report. The author directed the study, ran all experiments and verified the results.

## References

- AIME 1983–2024 dataset: [di-zhang-fdu/AIME_1983_2024](https://huggingface.co/datasets/di-zhang-fdu/AIME_1983_2024)
- Sharma et al. (2023), [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548)
- Hendrycks et al. (2021), [Measuring Mathematical Problem Solving With the MATH Dataset](https://arxiv.org/abs/2103.03874)
