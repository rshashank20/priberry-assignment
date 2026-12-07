# Job-board applications, Jul–Sep 2026: three questions

## What's here
| File | What it is |
|---|---|
| `note_to_manager.md` | The ~200-word note: three answers, one recommendation, what not to trust |
| `outputs/chart_q2_shortlist_by_steps.png` | The chart (answers Q2) |
| `analysis.py` | All the work: cleaning, Q1–Q3, chart. One script, top to bottom |
| `outputs/results_summary.txt` | Full printed output of the script: every number in the note comes from here |
| `outputs/*.csv` | Result tables (one per question/cut) and `cleaned_applications.csv` |
| `data/job-board-applications.csv` | The dataset as supplied, unchanged |

## Re-run
```
pip install -r requirements.txt
python analysis.py
```
Takes a few seconds. Paths are relative to the script, and the one random step (a bootstrap in Q3) uses a fixed seed, so you get identical numbers every time.

## Definitions used
- **Hires per 100 applications** = hires ÷ applications × 100 for that group. 95% intervals are Wilson intervals.
- **Paid** = `stipend_inr_month` > 0. **No reply** = blank `days_to_first_reply`. Reply-time medians use only applications that got a reply.
- **Finished all 4 steps** = `steps_done` == 4.

## What I fixed in the data (details in the top of `results_summary.txt`)
- 6 exact duplicate rows dropped (same id, same values): A100227, A100274, A100497, A100972, A101102, A101161. 1,206 → 1,200 rows.
- 9 `work_mode` values were written as `On-site` / `Hybrid` / `Remote`; standardised to `on_site` / `hybrid` / `remote`.
- 15 blank `source` values set to `unknown`. Kept in totals, left out of the source ranking (0 hires among them).
- Checked, no change needed: dates all within Jul–Sep 2026, steps 0–4, no negative stipends or reply times, hired ⇒ interviewed ⇒ shortlisted, every shortlisted row has a reply time.
- Flagged and kept: 5 replies of 20–32 days (all unpaid; medians used); 74 shortlisted applicants who had not finished all 4 steps.

## AI assistance
`analysis.py`, the chart, this README and the first draft of the note were written with Claude (Anthropic's AI assistant). The numbers in the note were taken from the script's output (`outputs/results_summary.txt`) after running it, and the output was confirmed identical across two runs.
