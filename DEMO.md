# Lossy Universe course demo

For the follow-up ZIP, use the reader guide for the exact JPEG 95 hit sets, cohort comparison and additional replay command. [Follow-up guide](FOLLOWUP_REVIEW.md)

Extract the course archive and open [the atlas](atlas/index.html) in a browser. The [course report](COURSE_REPORT.md) gives the study design, full results and limitations. The figure source tables are available as CSVs below each chart.

1. Start with [per-seed review yield](evidence/revision/figures/review_yield.png). The pooled detector averaged 4.67 withheld hits in 50 original-image reviews on Galaxy10, compared with 2.49 for uniform review. Only one of three fitted seeds exceeded the frozen chance range. JPEG 15 reduced GZD-8 recall from 5.75% to 1.15% and saved 97.47% of PNG payload.
2. Open the [replayed JPEG 15 case](atlas/index.html#jpeg-15-replayed-case). The same withheld galaxy fell from rank 47 to 360 in seed 17, crossing the review cutoff at rank 50. The [case receipt](evidence/jpeg_quality_15_replay.json) verifies the encoded payload, scores and ranks.
3. Show the exploratory four-way replay. Seed 43 found three withheld galaxies both before and after compression, and all three were replaced. The familiar-only substitution yielded zero hits and the withheld-only substitution yielded nine. These group substitutions use known labels to diagnose why the ranking moved. [Replay results](evidence/queue-replay/queue_replay.json) · [Queue membership](evidence/queue-replay/queue_membership.csv)
4. Open the [prospective original-image verdict](evidence/completion/prospective/prospective_utility.json) and [JPEG 95 comparison](evidence/completion/policy/prospective_policy.json). On the 400 fresh GZD-5 objects, JPEG 95 matched all three original top-50 hit counts and saved 64.42% of PNG image bytes.
5. Finish with the [paired TCP traces](evidence/completion/transport/transport_traces.json) and [exact-search assessment](evidence/completion/search/exact_search_assessment.json). The 256-cutout loopback runs verify online refetch membership and byte counts. Latency varied enough to leave the faster policy unresolved at 100 Mbps. The exact-search replay reproduced all 36,855 frozen rows.

## Verify and inspect the archive

Keep the final ZIP and its `.zip.sha256` sidecar together. From the checkout, verify the outer digest and every indexed member.

~~~powershell
& ./.venv/Scripts/python.exe ./scripts/verify_course_evidence.py --archive artifacts/course-handoff/Lossy_Universe_Final_Submission.zip
~~~

After extraction, the [evidence index](evidence/index.json) lists the source revision, study IDs, paths and SHA-256 digests. Use the Galaxy10 primary queue selector in that index to trace a report row to the ranks and metrics tables. The [recall and payload CSV](evidence/figures/recall_vs_bytes.csv) is linked from the first atlas caption. The [run timeline](evidence/historical/timeline.json) distinguishes the frozen execution and handoff revisions and identifies the exact dependencies and ordering of fitting, freezing and scoring.

| Revised evidence | Source data |
| --- | --- |
| [Per-seed review yield](evidence/revision/figures/review_yield.png) | [Queue audit](evidence/revision/queue-audit/queues.parquet) |
| [Withheld membership changes](evidence/revision/figures/withheld_turnover.png) | [Retained, lost and gained objects](evidence/revision/queue-audit/members.parquet) |
| [Cohort size and rate–loss comparisons](evidence/revision/figures/cohort_rate.png) | [Cohort ledger](evidence/revision/cohort/cohort_ledger.parquet) · [Paired contrasts](evidence/revision/queue-audit/queue_audit.json) · [Preview policies](evidence/preview-policy/preview_policy.json) |
| [Paired transport runs](evidence/revision/figures/transport_variability.png) | [All streamed and serial repeats](evidence/preview-policy/streamed_preview.json) |
| [Bank and alarm calibration](evidence/calibration/bank_calibration_audit.json) | [Familiar validation scores](evidence/calibration/validation_scores.parquet) · [Alarm counts and ranking digests](evidence/calibration/alarm_matrix.parquet) · [Fixed query scores](evidence/matched-bank/paired_scores.parquet) |
| [Development detector utility](evidence/proxy-utility/proxy_utility.json) | [Review metrics](evidence/proxy-utility/proxy_queue_metrics.parquet) · [Scoring and pool rows](evidence/proxy-utility/proxy_query_scores.parquet) · [Pool memberships](evidence/proxy-utility/proxy_pool_membership.parquet) |
| [Prospective original-image decision](evidence/completion/prospective/prospective_utility.json) | [Locked plan](evidence/completion/plan/pool_plan.json) · [Qualification ledger](evidence/completion/prospective/qualification_decisions.parquet) · [Frozen ranked scores](evidence/completion/prospective/review_ranks.parquet) · [JPEG 95 policy decision](evidence/completion/policy/prospective_policy.json) |
| [Exact-search hardening and memory](evidence/completion/search/exact_search_assessment.json) | [Independent oracle tests](tests/test_exact_search.py) |
| [Paired 100 Mbps online requests](evidence/completion/transport/transport_traces.json) | [Request replay and timing checks](scripts/verify_research_completion.py) |

From the extracted directory, use the installed locked CPU environment to run a clean synthetic smoke.

~~~powershell
& ./.venv/Scripts/python.exe -m lossy_universe smoke --config configs/smoke.yaml --output-root artifacts/clean-smoke
~~~

## Replay the queue from the course archive

From the extracted directory in PowerShell, install the CPU environment once with `uv sync --locked --extra cpu --python 3.11`. The following command uses the packaged Parquet ranks and atlas summary. It runs offline with the installed dependencies and needs no Galaxy10 download or checkpoint.

~~~powershell
$pythonExe = Join-Path $PWD '.venv/Scripts/python.exe'
& $pythonExe ./scripts/replay_queue.py --ranks evidence/evaluation/ranks.parquet --summary atlas/summary.json --output artifacts/demo-replay
~~~

The new result matches the bundled replay JSON and queue membership CSV when run with the locked dependency versions. Check the two file digests against the receipt and [evidence index](evidence/index.json). Full real-image inference uses the original workstation’s frozen artifact tree and release. [Original-study instructions](README.md#inspect-the-completed-study)

Use the same extracted CPU environment for the final independent recount. It needs only the tables in the archive.

~~~powershell
& $pythonExe ./scripts/verify_research_completion.py
~~~
