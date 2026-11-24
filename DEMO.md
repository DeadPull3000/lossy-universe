# Lossy Universe course demo

Extract the course archive and open [the atlas](atlas/index.html) in a browser. The [course report](COURSE_REPORT.md) gives the study design, full results and limitations. The figure source tables are available as CSVs below each chart.

1. Start with **Recall versus payload**. The experiment applied JPEG to Galaxy10 display cutouts and reused the same fitted detector for all encodings. JPEG 15 reduced bytes by 97.2% relative to PNG. Mean Recall@50 went from 4.02% to 2.87%. The original detector exceeded the random-review threshold in one of three seeds, which limits the preservation claim.
2. Open the [replayed JPEG 15 case](atlas/index.html#jpeg-15-replayed-case). The same withheld galaxy fell from rank 47 to 360 in seed 17, crossing the review cutoff at rank 50. The [case receipt](evidence/jpeg_quality_15_replay.json) verifies the encoded payload, scores and ranks.
3. Show the exploratory four-way replay. Seed 43 found three withheld galaxies both before and after compression, and all three were replaced. The familiar-only substitution yielded zero hits and the withheld-only substitution yielded nine. These group substitutions use known labels to diagnose why the ranking moved. [Replay results](evidence/queue-replay/queue_replay.json) · [Queue membership](evidence/queue-replay/queue_membership.csv)
4. Finish with the transfer figure. The workstation timings use the same 256 candidates at each rate. The bandwidth axis models serial transfer by adding payload transmission time to measured local time.

## Replay the queue from the course archive

From the extracted directory in PowerShell, install the CPU environment once with `uv sync --locked --extra cpu --python 3.11`. The following command uses the packaged Parquet ranks and atlas summary. It runs offline with the installed dependencies and needs no Galaxy10 download or checkpoint.

~~~powershell
$pythonExe = Join-Path $PWD '.venv/Scripts/python.exe'
& $pythonExe ./scripts/replay_queue.py --ranks evidence/evaluation/ranks.parquet --summary atlas/summary.json --output artifacts/demo-replay
~~~

The new result matches the bundled replay JSON and queue membership CSV when run with the locked dependency versions. Full real-image inference uses the original workstation’s frozen artifact tree and release. [Original-study instructions](README.md#inspect-the-completed-study)
