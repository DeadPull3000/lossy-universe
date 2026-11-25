# Lossy Universe

Compare the recall of withheld Galaxy10 DECaLS morphologies in a fixed review queue across paired RGB encodings, then measure the payload and local compute costs. The [implementation plan](Lossy_Universe_Implementation_Plan.md) gives the study design and acceptance gates.

The [course report](COURSE_REPORT.md) presents the completed frozen experiment and its limitations.

The [follow-up submission guide](FOLLOWUP_REVIEW.md) starts with the exact GZD-5 JPEG 95 membership result and connects it to the cohort, search and transport evidence. The shareable follow-up ZIP, checksum and verification receipt are in `artifacts/course-handoff`.

## Environment and offline smoke test

From the repository root in PowerShell:

~~~powershell
uv sync --locked --extra cpu --python 3.11
$pythonExe = Join-Path $PWD '.venv\Scripts\python.exe'
& $pythonExe -m pytest -q
& $pythonExe -m lossy_universe smoke --config configs/smoke.yaml
~~~

Once installed, both commands work offline. Smoke generates a deterministic HDF5 fixture and prints the committed report directory. Open `index.html` in that directory. The expected fixture has 136 canonical objects, one duplicate view and 20 candidates in the smoke pool. PNG pixels, logits, ranks and alarms are checked against original. The independently specified six-object test verifies the expected queue metrics.

Use `--output-root artifacts/smoke-check` for a fresh smoke run. The default output root reuses verified stage receipts. Receipts record the code, dependency and native codec versions and the hashes of inputs and outputs.

## Galaxy10 development pilot

~~~powershell
$release = & .\scripts\fetch_data.ps1
$study = 'artifacts/development'
& $pythonExe -m lossy_universe audit --config configs/core.yaml --data $release --study $study
& $pythonExe -m lossy_universe split --config configs/core.yaml --study $study
& $pythonExe -m lossy_universe pilot-codec --config configs/development.yaml --study $study
& $pythonExe -m lossy_universe benchmark --config configs/development.yaml --study $study --profile codec
& $pythonExe -m lossy_universe train --config configs/core.yaml --study $study --seed 17 --preflight-only
~~~

The [pinned release](https://zenodo.org/records/10845026) is `Galaxy10_DECals_NoDuplicated.h5`. Acquisition verifies the published MD5. Audit records SHA-256 and reads the actual schema. Identical arrays form groups. Coordinate candidates within 1 arcsecond are held out of the eligible set until a recorded identity disposition. The optional `audit --decisions` input is a JSON array of objects with `first_id`, `second_id`, `disposition` and `reason`. Supported dispositions are `merge`, `distinct` and `quarantine`. Re-run the split and codec pilot after changing accepted dispositions.

The verified release stores gzip chunks that span 553 images. Audit reads these blocks sequentially and writes a byte-preserving memory-mapped RGB cache of about 3.5 GB. This avoids repeatedly inflating the same large blocks for shuffled training reads. The cache carries a receipt, and the benchmark records the source storage it measures. Budget disk for both the HDF5 file and its cache.

Review the counts, per-class splits, `familiar_contact.png` and JPEG size sweep before fitting all seeds. The optional proxy run is `python -m lossy_universe rehearse --config configs/development.yaml --study artifacts/development`. Preflight times one sampled epoch with up to 16 objects per class and split. Its checkpoint is ineligible for freeze and its wall-time projections are approximate.

The workstation CPU profile is `configs/core-cpu.yaml`. It uses eight threads and channels-last tensor storage for the convolution path. The profile pins the layout across fitting, scoring, and timing. Use `train --preflight-only` with the chosen profile to estimate fitting and validation separately on the target machine. [PyTorch channels-last format](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html)

The optional `configs/core-xpu.yaml` profile runs on a supported Intel GPU. Keep its PyTorch wheel isolated from the CPU environment and run the validation sweep and training from the same locked build. The runtime verifies device availability and uses deterministic algorithms. [PyTorch Intel GPU support](https://docs.pytorch.org/docs/2.15/notes/get_start_xpu.html)

~~~powershell
$env:UV_PROJECT_ENVIRONMENT = 'artifacts/xpu-probe/venv'
uv sync --locked --extra xpu --python 3.11
$pythonExe = Join-Path $PWD 'artifacts/xpu-probe/venv/Scripts/python.exe'
& $pythonExe -m lossy_universe pilot-codec --config configs/core-xpu.yaml --study $study
& $pythonExe -m lossy_universe train --config configs/core-xpu.yaml --study $study --seed 17 --preflight-only
~~~

## Frozen run

Train the intended seeds after the development gate. Set `$trainingConfig` to the profile used for preflight and use it for both fitting and freeze.

Training saves a recovery checkpoint after each validated epoch. Repeat the same command after interruption to restore its optimizer, best weights, and random states. Recovery checkpoints are bound to the split, fitting code, seed, resolved profile, and environment. The model is eligible for freeze once the training stage publishes its completed receipt.

Use `train --through-epoch N` to run up to a validated epoch boundary with the original fitting schedule. It prints a paused receipt and the checkpoint digest when additional epochs remain. Repeat with a larger N or omit the flag to finish the same seed and publish its fitted model.

~~~powershell
$trainingConfig = 'configs/core.yaml'
foreach ($seed in 17,43,101) {
    & $pythonExe -m lossy_universe train --config $trainingConfig --study $study --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
}
$protocol = & $pythonExe -m lossy_universe freeze --config $trainingConfig --study $study
if ($LASTEXITCODE -ne 0) { throw "Protocol freeze failed" }
$conditions = 'original','png','jpeg_mild','jpeg_medium','jpeg_strong'
foreach ($condition in $conditions) {
    & $pythonExe -m lossy_universe encode --protocol $protocol --condition $condition --resume
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $condition" }
}
foreach ($seed in 17,43,101) {
    foreach ($condition in $conditions) {
        & $pythonExe -m lossy_universe score --protocol $protocol --condition $condition --seed $seed --resume
        if ($LASTEXITCODE -ne 0) { throw "Scoring failed for $condition, seed $seed" }
    }
}
& $pythonExe -m lossy_universe evaluate --protocol $protocol --check-only
& $pythonExe -m lossy_universe evaluate --protocol $protocol
& $pythonExe -m lossy_universe benchmark --protocol $protocol
& $pythonExe -m lossy_universe report --protocol $protocol
& $pythonExe -m lossy_universe report --protocol $protocol --verify-case 0
~~~

Freeze requires a majority-beating familiar checkpoint per core seed and a compatible validation-only rate sweep. The scorer receives an ordered object union and an image-only lookup. The evaluator reads pool membership and labels after the complete score matrix and controls pass. Keep the audited source at its recorded path for this workstation run. Each analysis table and atlas card can be found through its committed manifest and study digest.

The case replay verifies the encoded payload, scores, and displayed ranks. It also recounts the selected contrast's primary review queue across the frozen seeds and checks the reported recall loss.

## Inspect the completed study

Run these commands from the original study workspace with its locked XPU environment and artifact tree. Case 0 covers JPEG 55, and case 21 covers the JPEG 15 hypothesis comparison.

~~~powershell
$study = 'artifacts/development'
$studyId = '78c3b67c1071f29f81bb114fa66f14a854eda3f31475f261461a78ce231852d0'
$freeze = Get-Content -LiteralPath "$study/index/freeze.json" -Raw | ConvertFrom-Json
$report = Get-Content -LiteralPath "$study/index/report-$studyId.json" -Raw | ConvertFrom-Json
$protocol = Join-Path (Join-Path $study $freeze.directory) 'protocol.json'
$atlas = Join-Path (Join-Path $study $report.directory) 'index.html'
Get-Item -LiteralPath $atlas
$pythonExe = Join-Path $PWD 'artifacts/xpu-probe/venv/Scripts/python.exe'
& $pythonExe -m lossy_universe report --protocol $protocol --verify-case 21
~~~

Open the printed atlas path in a browser. The atlas directory includes the machine-readable summary and case files. The evaluation and benchmark indexes in `artifacts/development/index` reference the corresponding per-object Parquet tables and timing receipt.

To reproduce both full score partitions for one seed, use the same locked XPU environment and an output directory outside the frozen study.

~~~powershell
& $pythonExe ./scripts/verify_full_pair.py --protocol $protocol --output artifacts/full-pair-verification --seed 17
~~~

This runs the original scorer on verified source arrays and stored JPEG 15 payloads. The receipt checks full-union neighbour identities, ranks, alarms and predictions and recounts the primary top-50 queues against the published tables. It also records numeric tolerances and byte-exact matches. The seed 17 run reproduced both Parquet and NumPy outputs byte for byte over 2,457 objects per encoding.

## Intel AI Boost inference pilot

Use the same frozen protocol path and locked XPU environment from the preceding section. The pilot installs a pinned copy of OpenVINO in an ignored folder and explicitly requests NPU execution. It uses 16 familiar validation cutouts per class and the seed 17 checkpoint, normalization and training bank from the frozen protocol. Separate static graphs at batch sizes 1 and 32 support the Meteor Lake NPU and match the Arc workload at both sizes. [OpenVINO NPU device support](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html)

~~~powershell
uv pip install --target artifacts/npu-pilot/runtime --no-deps --python $pythonExe openvino==2026.4.0 openvino-telemetry==2025.2.0
if ($LASTEXITCODE -ne 0) { throw 'OpenVINO installation failed' }
$env:PYTHONPATH = Join-Path $PWD 'artifacts/npu-pilot/runtime'
& $pythonExe ./scripts/benchmark_npu.py --protocol $protocol --output artifacts/npu-pilot/benchmark.json
~~~

One warmup precedes five measured passes per device, with the device order alternating. Whole-pass time starts at cached RGB reads and ends with both CPU-ranked queues. The receipt separates CNN time, including input and output transfer, from preprocessing and exact CPU scoring. NPU conversion and compilation are recorded separately. Logit and embedding error, prediction flips, top-50 overlap and alarm flips show whether the two inference paths lead to the same decisions on this sample. The pilot uses original RGB inputs and makes no claim about withheld-class recall or encoder costs.

On the Core Ultra 5 125H workstation with OpenVINO 2026.4.0, the medians for all 128 cutouts were as follows.

| Batch size | Arc CNN (s) | NPU CNN (s) | Arc whole pass (s) | NPU whole pass (s) | NPU conversion and compile (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.82 | 0.78 | 6.14 | 5.84 | 2.26 |
| 32 | 0.25 | 0.18 | 1.27 | 1.23 | 11.34 |

The NPU reduced whole-pass medians by about 5% and 3%, with overlapping observed pass times at both batch sizes. The CPU scoring step dominated the NPU pass. Both scoring methods matched all 50 review candidates and every alarm flag across all measured passes at both batch sizes. One of 128 familiar-class predictions changed, and the largest absolute kNN score difference was about 0.00063. The receipt records the raw timings and decision comparisons for each pass.

## Exact nearest-neighbour search pilot

The original search sorts each full candidate tile. The pilot prepares the normalized reference bank once, selects the closest candidates in each tile and sorts only the candidates retained for merging. It evaluates the same float64 distances for every bank vector. At a tied selection boundary it retains the lowest reference IDs, preserving the frozen tie rule.

~~~powershell
& $pythonExe ./scripts/benchmark_exact_search.py --protocol $protocol --output artifacts/exact-search/benchmark.json
~~~

The verification matched every distance, neighbour identity, rank and alarm on all 15 frozen score partitions. Timing used the 256 frozen benchmark cutouts, the seed 17 Arc model, 10,318 references, four OpenBLAS threads, one warmup and five measured passes per method. Both timed paths read native RGB through queue construction. The one-time optimized bank preparation took 13.4 ms.

| Batch size | Original CPU scoring (s) | Optimized CPU scoring (s) | Original whole pass (s) | Optimized whole pass (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.21 | 0.82 | 10.45 | 5.15 |
| 32 | 1.42 | 0.73 | 2.75 | 2.11 |

CPU scoring includes feature normalization, exact search and score assembly. Whole-pass medians improved by 2.03× and 1.30× on this workstation. The pilot uses a separate entry point and binds its receipt to the frozen study ID.

The hardening run checks the frozen score tables again and times both methods on identical saved embeddings, then repeats the whole-pass measurement. It measures peak Python and registered NumPy allocations in separate runs and reports resident prepared-bank arrays separately. The global-sort oracle in the test suite computes distances directly. Run with the locked XPU interpreter because the whole-pass portion uses the frozen Arc model.

~~~powershell
& $pythonExe ./scripts/assess_exact_search.py --baseline $protocol --output artifacts/revision
~~~

## Exploratory JPEG 15 queue replay

The replay uses the frozen primary-pool rank table and atlas summary. It validates the two observed endpoints, swaps scores by candidate group and then reranks at the same budget. Each run saves the four top-50 queues for every seed and a JSON receipt with paired intervals. Run it on CPU from either the extracted course archive or the repository by substituting the corresponding committed artifact paths.

~~~powershell
& $pythonExe ./scripts/replay_queue.py --ranks evidence/evaluation/ranks.parquet --summary atlas/summary.json --output artifacts/demo-replay
~~~

## Follow-up holdout feasibility

The frozen union used every familiar test object in the Galaxy10 split. It left 958 disturbed and 1,730 merging galaxies unscored. The other familiar objects belonged to training or validation. A follow-up with the same two withheld classes and fresh negatives therefore needs a newly qualified pool.

The GZD-8 volunteer core catalogue is a candidate source. The audit uses the pinned 6.4 MB file and screens catalogue positions against all 17,675 audited Galaxy10 coordinates. It removes every candidate within one arcsecond of a Galaxy10 row or another catalogue object. [Galaxy Zoo DESI GZD-8 catalogue](https://zenodo.org/records/8360385)

~~~powershell
$catalog = 'artifacts/holdout-followup/gz_desi_gzd8_volunteer_core_catalog.parquet'
& ./.venv/Scripts/python.exe ./scripts/audit_followup_holdout.py --study artifacts/development --external-catalog $catalog --output artifacts/holdout-followup/inventory.json
~~~

Of 54,716 catalogue objects, 20 matched a Galaxy10 position. Requiring at least 20 responses to the merger question and at least 80% agreement yielded 153 merger candidates, three major-disturbance candidates and 27,928 candidates whose consensus answer was neither a merger nor a disturbance. That last count measures agreement on one question. Familiar negatives also need an audited mapping to the eight trained morphologies.

The original pool had 58 withheld examples per class. This screen supplies enough merger candidates but falls short for major disturbance. Before an independent two-class comparison, qualify additional disturbed examples and familiar controls with consistent cutouts and volunteer label rules. Then freeze the new pool and compare original-image retrieval with random review before interpreting any JPEG preservation result.

### Map volunteer labels to Galaxy10

The Galaxy10 compiler’s GZD-5 rules accept either a majority major-disturbance vote or a stronger minor-disturbance vote with little merger support. Familiar classes each have their own vote requirements. Applying these published predicates gives a closer match to the frozen study’s classes than the single-question, 80% agreement screen above. The catalogue audit removes sky matches within one arcsecond of any Galaxy10 object or another object in the same catalogue. It also removes ambiguous assignments and applies each release’s size or artefact warning. These are metadata screens. The original compiler also checked cutout size and bad pixels. [Galaxy10 compilation notebook](https://github.com/henrysky/Galaxy10/blob/master/Compile-Galaxy10-DES.ipynb) · [GZD-5 volunteer release](https://zenodo.org/records/4573248) · [GZD-8 volunteer release](https://zenodo.org/records/8360385)

| Catalogue | Galaxy10 positional matches excluded | Disturbed candidates | Merging candidates | Familiar candidates | Vote label matches on unambiguous overlaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| GZD-5 | 4,105 | 58 | 96 | 702 | 4,099 of 4,099 |
| GZD-8 | 20 | 237 | 424 | 5,115 | 9 of 9 |

All ten vote masks also matched a separate interpretation of the authors’ notebook across the 253,286 GZD-5 rows. GZD-8 offers the larger reserve and covers all eight familiar morphologies in one campaign. Tight and loose unbarred spirals are the two familiar strata below the original quotas.

### Plan a GZD-8 external comparison

The DR8 image pilot retrieved two cutouts per class. All 20 decoded as 512 × 512 RGB JPEGs with nonuniform 256 × 256 center crops. It checked the fetch and image format. The full image quality pass must account for field coverage, foreground or sensor artefacts and the Galaxy10 compiler’s crop or resize treatment for large galaxies. All pilot objects are excluded from the proposed evaluation. [DR8 cutout documentation](https://www.legacysurvey.org/dr8/description/#obtaining-images-and-raw-data)

The acquisition plan keeps the original total of 2,327 candidates, including 58 disturbed and 58 merging galaxies, and the review budget of 50. It starts with the original familiar quotas and caps each at 90% of available candidates. It redistributes shortfalls according to the original class proportions, subject to those caps. Within each class, a fixed seed determines the acquisition and replacement order. The proposed tight and loose unbarred spiral counts are 136 and 57. The resulting class mix and survey campaign define a separate external comparison.

~~~powershell
$followup = 'artifacts/holdout-followup'
$cpuPython = './.venv/Scripts/python.exe'
& $cpuPython ./scripts/audit_volunteer_pool.py --study artifacts/development --catalog "$followup/gz_desi_gzd8_volunteer_core_catalog.parquet" --output "$followup/gzd8-rules"
& $cpuPython ./scripts/pilot_volunteer_cutouts.py --audit "$followup/gzd8-rules/catalog_audit.json" --output "$followup/gzd8-cutout-pilot" --per-class 2
& $cpuPython ./scripts/plan_volunteer_holdout.py --audit "$followup/gzd8-rules/catalog_audit.json" --pilot "$followup/gzd8-cutout-pilot/cutout_pilot.json" --output "$followup/gzd8-pool-plan"
~~~

The plan and ordered candidate table are ready for image qualification. Record all acceptances and exclusions before freezing membership. Define any candidate detector using Galaxy10 training and validation only, then score the external pool without labels. Compare original-image retrieval with the frozen detector and random review before measuring each method’s JPEG sensitivity.

### Qualify and freeze external images

The Galaxy10 notebooks estimate source size from a smoothed intensity mask, center-crop smaller previews and resize larger ones. They reject previews with strong vertical Sobel responses and require a minimum size. A reimplementation of those checks accepted only three of the 20 format-valid pilot cutouts. For the external transfer experiment, retain the crop or resize decision and the CCD-edge rejection rule, accept nonuniform smaller objects, and record whether each object would have passed the historical size cutoff. This expands the evaluated size range and changes the population being compared with the original study. [Galaxy10 size estimation](https://github.com/henrysky/Galaxy10/blob/master/Size-Estimate.ipynb) · [Galaxy10 artefact screen](https://github.com/henrysky/Galaxy10/blob/master/CCD-Artifacts.ipynb)

~~~powershell
& $cpuPython ./scripts/acquire_volunteer_pool.py --study artifacts/development --plan "$followup/gzd8-pool-plan/pool_plan.json" --output "$followup/gzd8-transfer"
~~~

The downloader checkpoints each qualified or rejected preview. Rerunning the command resumes the same acquisition and retries unresolved transport failures before using later candidates in that class. Exact pixel duplicates are excluded. If a familiar quota runs short, the planner redistributes that shortfall by the stated quota rule. Each withheld class keeps its planned count. The completed stage prints the external protocol path and binds the label-free inference and custody tables to the qualified image digests.

### Compare two unfamiliarity scores

The external design uses the same three fitted CNNs and original training embeddings for both methods. The candidate divides each class-specific tenth-neighbour distance by that class’s 95th-percentile distance on familiar validation, then takes the smallest ratio. This tests whether accounting for different familiar class densities improves retrieval. Scales are fitted with Galaxy10 train and validation roles before any external scores are computed.

The primary comparison is the candidate’s original-image Recall@50 gain over pooled kNN. The declared improvement gate requires a positive lower endpoint of the paired 95% interval and a majority of candidate seeds above the random-review threshold. The secondary comparisons measure JPEG 15 recall loss for each method. A fresh class-stratified paired bootstrap keeps the same candidates across methods, encodings and seeds. An independent PNG encode and decode verifies the original pixels for every external image.

Use the locked XPU interpreter and baseline protocol from the completed study. Omit `--external` to prepare the familiar calibration stages while acquisition is running.

~~~powershell
& $pythonExe ./scripts/evaluate_volunteer_transfer.py --baseline $protocol --external $externalProtocol --output "$followup/gzd8-evaluation"
~~~

The scorer reads the external inference manifest and verifies each source JPEG and its model-input pixel digest. It writes both score partitions for each seed, then opens the custody labels to build queues and calculate metrics.

The completed external comparison found insufficient evidence of a class-normalization improvement. JPEG 15 reduced the two detectors’ mean recalls by 4.60 and 5.17 percentage points. The archived protocol, results and independent recount are in `evidence/external-transfer/`. [External transfer results](COURSE_REPORT.md#independent-gzd-8-transfer-study)

### Match the reference bank to JPEG 15

Re-encode the same 10,318 familiar Galaxy10 training cutouts at the frozen JPEG 15 setting and embed them with each frozen CNN. Hold the query images fixed while swapping reference banks so the change in top-50 retrieval can be attributed to the bank within this comparison. Separately use the 2,212 familiar Galaxy10 validation cutouts, encoded the same way, to set a cutoff for each bank under the original 5% validation alarm rule. This measures how much recalibration changes familiar and withheld alarms for each bank.

~~~powershell
& $pythonExe ./scripts/score_matched_bank.py --baseline $protocol --external-results $externalResults --output "$followup/jpeg15-matched-bank"
& $cpuPython ./scripts/analyze_matched_bank.py --baseline $protocol --external $externalProtocol --external-results $externalResults --matched $matchedIndex --output "$followup/jpeg15-matched-assessment"
~~~

Set `$externalResults` to the JSON printed by the external evaluator and `$matchedIndex` to the JSON printed by the matched-bank scorer. Scoring requires the locked XPU interpreter. The assessment uses the CPU interpreter and opens frozen evaluation labels only after scoring, then verifies the historical pooled-kNN scores and queues. The stratified bootstrap pairs the three rankings and all seeds within each pool. These comparisons use already evaluated pools and are exploratory. [Matched reference bank results](COURSE_REPORT.md#exploratory-jpeg-matched-reference-banks)

### Audit all four bank and threshold fits

Score the same 2,212 familiar validation objects under original RGB and JPEG 15, using each seed's original and JPEG 15 banks. The fit uses the locked XPU interpreter and only familiar validation data. The CPU audit then applies each cutoff to the previously saved JPEG 15 query scores and recounts all alarms. Use the JSON printed by the earlier matched-bank analysis for `$matchedAssessment`, and the JSON printed by the new fit for `$calibrationFits`.

~~~powershell
& $pythonExe ./scripts/fit_bank_calibration.py --baseline $protocol --matched $matchedIndex --output artifacts/revision
& $cpuPython ./scripts/audit_bank_calibration.py --baseline $protocol --matched $matchedIndex --fits $calibrationFits --assessment $matchedAssessment --output artifacts/revision
~~~

The archive stores the validation scores, the per-seed cutoffs, and the per-cell counts and ranking digests. To audit a cutoff from the table, sort the validation scores by seed, encoding and bank and take the value at zero-based index `n - floor(n / 20) - 1`. Count scores strictly above it. The shared-cutoff diagnostic applies the original-bank number to JPEG-bank scores. The four matrix cells each use validation scores from their own bank. [Alarm calibration results](COURSE_REPORT.md#complete-alarm-calibration-matrix)

### Test JPEG rates and a lossless refetch policy

This exploratory extension adds the frozen JPEG 95 and JPEG 55 recipes to the same GZD-8 pool. It reuses the original and JPEG 15 scores. The two-pass replay scores all JPEG previews, fetches PNGs at shortlist sizes of 100, 200 and 400, and reranks only the fetched objects by their original-image scores. The worked policy is pooled kNN with JPEG 55 previews and 200 fetches. This moderate-rate example and shortlist grid were recorded before scoring the two additional rates.

Byte accounting includes all JPEG previews and the exact PNG sizes for fetched objects. A random-fetch control uses the same PNG byte cap and reranks the fetched random prefix with the same original-image scorer. Paired bootstrap draws repeat both the preview selection and final ranking. The replay measures payload and retrieval on the fixed pool. The timing run measures local processing on a separate fixed workload.

~~~powershell
& $pythonExe ./scripts/score_volunteer_rates.py --baseline $protocol --external $externalProtocol --transfer $externalResults --output "$followup/gzd8-rate-sweep"
& $cpuPython ./scripts/analyze_volunteer_previews.py --baseline $protocol --external $externalProtocol --transfer $externalResults --rates $rateIndex --output "$followup/gzd8-preview-policy"
& $pythonExe ./scripts/benchmark_volunteer_preview.py --baseline $protocol --transfer $externalResults --policy $previewPolicy --output "$followup/gzd8-preview-timing"
~~~

Set `$externalResults` to the JSON path printed by the external evaluator. Set `$rateIndex` and `$previewPolicy` to the JSON paths printed by the first and second commands, respectively. The second command exports the chart, plot data and per-seed results for both detectors. The third command measures native RGB reads through codec work, Arc inference and CPU ranking. It uses seed 17 and 256 sampled cutouts, with six review slots and 22 lossless fetches to match the full-pool fractions. It records five measured passes per profile after one warmup and excludes network transfer.

The JPEG 55 plus 200 PNG policy used 16.56% of the full PNG payload and achieved 5.46% mean Recall@50, against 5.75% for PNG and 4.02% for JPEG 55 alone. Its gain over JPEG 55 remained uncertain. JPEG 95 preserved every withheld hit in the pooled-kNN original queues. [Rate and refetch results](COURSE_REPORT.md#exploratory-rate-and-lossless-refetch-results)

### Measure preview policies over a controlled TCP link

The transport benchmark follows the same 256 cutouts, seed, six review slots and 22 refetches as the local timing run. It uses one temporary IPv4 loopback TCP connection per pass. On each request, the sender encodes the complete group, transmits length-prefixed image payloads, and the receiver decodes and ranks the group after receiving it. The refetch policy adds a second request carrying the selected IDs and a second inference pass. The workload matches payload bytes and final queue identities against the local receipt.

The link profile applies symmetric application-byte pacing and half the configured RTT in each direction. Rates of 25, 100 and 1,000 Mbps share a 30 ms RTT, and the fourth scenario raises the 1,000 Mbps RTT to 150 ms. Those settings isolate bandwidth and propagation effects. Each profile has one warmup and three measured passes. Measured bytes include request headers, object IDs, response lengths and image data. TCP/IP overhead, connection setup and real WAN variation are outside the experiment.

~~~powershell
& $pythonExe ./scripts/benchmark_preview_transport.py --baseline $protocol --transfer $externalResults --local-timing $previewTiming --output "$followup/gzd8-preview-transport"
~~~

Set `$previewTiming` to the JSON path printed by the local timing command. The output includes all measured passes and the additive prediction from local time, paced application bytes and the configured RTT.

Refetch was faster than JPEG 95 at 25 and 100 Mbps, and slower at 1,000 Mbps. Across the four links and four policies, the observed medians exceeded the additive prediction by 0.51 to 1.78 s. The matched receipt verifies all 48 measured queues and their request, framing and encoded-image byte counts. [Measured transfer results](COURSE_REPORT.md#controlled-tcp-transfer)

### Stream the two shortlisted transport policies

Compare JPEG 95 and JPEG 55 with PNG refetch in both whole-response and streaming modes. The matched run uses the previous TCP receipt’s sample, link profiles, connection scope and repeat counts. Serial and streamed passes rotate through the same timing slots. Streaming overlaps encoding of the next batch with paced transmission and reads the next batch during receiver inference. Each worker looks ahead by at most one batch of 32 cutouts. A response pays its configured RTT once, and refetch still waits for preview ranking before sending its second request.

~~~powershell
& $pythonExe ./scripts/benchmark_streamed_preview.py --baseline $protocol --transfer $externalResults --local-timing $previewTiming --transport $previewTransport --output "$followup/gzd8-streamed-preview"
~~~

Set `$previewTransport` to the JSON path printed by the original TCP run. Both modes must match the historical final queue, request count, image payload and framing bytes. Time the complete pass for the comparison because individual stage intervals overlap in streaming mode.

JPEG 95 had lower streamed latency than the refetch policy at 100 and 1,000 Mbps, while refetch remained faster at 25 Mbps. The gigabit refetch timing varied more than the median streaming gain. The receipt retains all measured passes. [Matched streaming timings](COURSE_REPORT.md#matched-streaming-follow-up)

The follow-up runs eight paired passes at 100 Mbps and 30 ms RTT, with recorded first-pass scores, actual request IDs, ranking barriers and bytes. Use the matched streaming JSON for `$streaming`. Both policies run online. The verifier reconstructs and checks the requests offline. Startup passes remain separate and the OS file cache is unmanaged.

~~~powershell
& $pythonExe ./scripts/trace_preview_transport.py --baseline $protocol --transfer $externalResults --historical $streaming --output artifacts/revision
~~~

## Course handoff package

From the source repository, package the committed study after generating the queue replay and independent recount. The archive includes the [demo walkthrough](DEMO.md) and source tables for all five atlas charts. The packaging command verifies the frozen stage digests and the atlas links.

~~~powershell
& ./.venv/Scripts/python.exe ./scripts/package_course_handoff.py --study artifacts/development --queue-replay artifacts/course-handoff/queue-replay --recount artifacts/course-handoff/independent_queue_recount.json --full-pair artifacts/full-pair-verification/full_pair_verification.json --output artifacts/course-handoff/Lossy_Universe_Course_Submission.zip
~~~

Pass `--volunteer-transfer` followed by the external protocol, results and independent recount JSON paths to include the separate external study evidence.

Pass `--preview-policy` and optionally `--preview-timing` with their JSON paths to include the exploratory preview chart, per-seed tables and measured timing receipt.

Pass `--preview-transport` with the TCP timing JSON alongside its matching `--preview-timing` receipt to include the controlled link measurements.

Pass `--streamed-preview` with the matched serial and streaming JSON to include the comparison with its `--preview-transport` evidence.

Pass `--matched-bank-assessment` with the JPEG-matched bank assessment JSON alongside `--volunteer-transfer` to include the ranking and alarm results, their paired object scores and the assessment receipt.

Pass `--bank-calibration-audit` with the JSON printed by the CPU calibration audit to include the four fitted cells, shared-cutoff diagnostic and source validation scores alongside the exact matched-bank assessment.

Pass `--proxy-utility` with the development assessment JSON to include its rankings, memberships and metrics. The evidence index identifies this comparison as development-only.

Pass `--completion-evidence SEARCH TRACE PLAN COHORT VERDICT POLICY` with the six JSON receipts from the exact-search hardening, trace, fresh cohort planning, acquisition, verdict and conditional policy stages.

### Rehearse original-image detector utility

The development proxy withholds Galaxy10 class 7, loose unbarred spirals, from fitting. The cutouts are drawn from the frozen familiar train and validation split. The historical rehearsal's validation halves define model stopping and candidate roles, while the extension caps fitting effort and uses three bounded Arc fits. Every detector sees the same query IDs and learns any reference scaling from the same seven-class training subset. Exact PNG pixel checks cover each query. The analysis uses the full development mix and a deterministic approximately 5% proxy pool that retains every familiar query.

~~~powershell
& $pythonExe ./scripts/score_proxy_utility.py --baseline $protocol --output artifacts/revision
& $cpuPython ./scripts/analyze_proxy_utility.py --baseline $protocol --scores $proxyScoreIndex --output artifacts/revision
~~~

Use the locked XPU interpreter for scoring and set `$proxyScoreIndex` to the JSON it prints. The CNN fits can resume at committed epoch checkpoints. The CPU assessor opens the proxy query labels, compares the three fitted seeds and calculates paired object intervals relative to the shape baseline. The shape baseline ranks by the tenth-neighbour distance in standardized concentration and 180° asymmetry. The size-only control uses the standardized log foreground-pixel area. Both are display-domain measurements. [Development results](COURSE_REPORT.md#original-image-development-rehearsal)

Add `--cohort $cohortStage` to the CPU command to count available GZD-8 candidates separately from the proxy comparison. Use the verified cohort stage directory from the revised evidence workflow below.

### Run the fresh GZD-5 original-image test

Use the prior GZD-8 cohort stage directory for `$cohortStage` and the pinned GZD-5 volunteer release on disk. The initial plan checks positions against the original Galaxy10 release and previously inspected GZD-8 objects. Its image qualification stopped when the round-smooth quota became infeasible. Retain that plan as `$initialPlan` and its SQLite ledger as `$initialQualification`. The image-only amendment takes both as inputs, preserves the earlier terminal decisions, and uses a new output root. Use its printed plan and protocol JSON paths for `$freshPlan` and `$freshProtocol`. Scoring uses the locked XPU interpreter and the label-free inference file. Evaluation opens the custody table after the three score receipts verify.

~~~powershell
& $cpuPython ./scripts/plan_prospective_utility.py --study $study --catalog "$followup/gz_decals_volunteers_5.parquet" --cohort $cohortStage --design configs/extensions/r5-prospective-gzd5-amended.yaml --output artifacts/revision/amendment --image-only-amendment $initialPlan $initialQualification
& $cpuPython ./scripts/acquire_prospective_utility.py --study $study --plan $freshPlan --cohort $cohortStage --output artifacts/prospective-gzd5-amended --reuse-qualification $initialQualification --workers 6
& $pythonExe ./scripts/score_prospective_utility.py --baseline $protocol --plan $freshPlan --cohort $freshProtocol --output artifacts/revision
& $cpuPython ./scripts/evaluate_prospective_utility.py --plan $freshPlan --cohort $freshProtocol --scores $freshScoreIndex --output artifacts/revision
& $pythonExe ./scripts/run_prospective_policy.py --baseline $protocol --plan $freshPlan --cohort $freshProtocol --scores $freshScoreIndex --verdict $freshVerdict --output artifacts/revision
~~~

Set `$freshScoreIndex` and `$freshVerdict` to the paths printed by scoring and evaluation. The final command records the preregistered stop when the original gate misses and runs the locked JPEG 95 comparison if it passes. Use the amended YAML for the final mixture rule and unchanged original-image and JPEG 95 criteria. [Image-only amendment](configs/extensions/r5-prospective-gzd5-amended.yaml)

### Reproduce the revised evidence

Use the CPU environment and the original workspace receipts for the cohort, queue and figure stages. The cohort stage rechecks the pinned vote catalogue, recorded image decisions and frozen pixel digests. It publishes terminal decisions and the selected prefix at the final per-class quotas. Display brightness uses the frozen cohort's image-only median. Both the size and brightness strata are fixed independently of the scores.

~~~powershell
$pixelStage = (Get-ChildItem "$followup/gzd8-evaluation/pixels" -Recurse -Filter run_manifest.json).Directory.FullName
& $cpuPython ./scripts/audit_transfer_cohort.py --study $study --catalog "$followup/gz_desi_gzd8_volunteer_core_catalog.parquet" --audit "$followup/gzd8-rules/catalog_audit.json" --pilot "$followup/gzd8-cutout-pilot/cutout_pilot.json" --plan "$followup/gzd8-pool-plan/pool_plan.json" --protocol $externalProtocol --pixels $pixelStage --output artifacts/revision
& $cpuPython ./scripts/audit_saved_queues.py --study $study --external-results $externalResults --cohort $cohortStage --output artifacts/revision
& $cpuPython ./scripts/plot_revision_evidence.py --queue-audit $queueAuditStage --cohort $cohortStage --streaming $streaming --previews $previewPolicy --output artifacts/revision
~~~

Set `$cohortStage` and `$queueAuditStage` to the directories containing the JSON paths printed by the first and second commands. Use the streamed-preview JSON for `$streaming`. The saved-score audit checks the full Galaxy10 ranks and flags against the frozen artifacts, replays the original pooled-kNN intervals, and verifies external top-50 memberships and loss intervals. It exports paired draws, morphology and image-proxy strata, and near-cutoff deletion diagnostics.

Use `--revision-evidence COHORT QUEUES FIGURES` to pass the three verified stage directories to the packager together with the frozen transfer, preview and streaming receipts. Pass `--systems-pilots artifacts/exact-search/benchmark.json artifacts/npu-pilot/benchmark.json` to include the comparison runs. The earlier revision snapshot is `artifacts/course-handoff/Lossy_Universe_Revised_Submission.zip`. [Archive verification and replay](DEMO.md#verify-and-inspect-the-archive)

### Verify the final research evidence

Run the exact-search assessment and the matched 100 Mbps trace on the frozen environment when repeating the systems measurements. Use the verified external evaluation results JSON for `$externalResults` and the earlier matched streaming JSON for `$streaming`.

~~~powershell
& $pythonExe ./scripts/assess_exact_search.py --baseline $protocol --output artifacts/revision
& $pythonExe ./scripts/trace_preview_transport.py --baseline $protocol --transfer $externalResults --historical $streaming --output artifacts/revision
~~~

The final handoff is `artifacts/course-handoff/Lossy_Universe_Final_Submission.zip`. Keep it with its digest sidecar. From the extracted archive, run `scripts/verify_research_completion.py` in the locked CPU environment to recount the GZD-5 queues and paired bounds, replay the trace requests, and verify the exact-search receipts. The packaged score evidence supports this offline check. Repeating image acquisition or checkpoint inference uses the full workspace inputs. [Archive verification and replay](DEMO.md#verify-and-inspect-the-archive)

### Rebuild the follow-up submission

Run from the original workstation checkout. Use the `evidence` directory from a verified extraction of the prior final archive for `$baseEvidence`. The collection command reads the original committed study artifacts, and the audit and plotting commands run with their packaged equivalents after extraction.

```powershell
$cpuPython = Join-Path $PWD '.venv/Scripts/python.exe'
$base = 'artifacts/course-handoff/Lossy_Universe_Final_Submission.zip'
$followupReview = 'artifacts/followup-review'
& $cpuPython ./scripts/collect_followup_inputs.py --output "$followupReview/inputs"
& $cpuPython ./scripts/audit_followup_review.py --evidence $baseEvidence --inputs "$followupReview/inputs" --output "$followupReview/tables"
& $cpuPython ./scripts/plot_followup_review.py --summary "$followupReview/tables/followup_review.json" --output "$followupReview/figures"
& $cpuPython ./scripts/package_followup_review.py --base $base --evidence $followupReview --output artifacts/course-handoff/Lossy_Universe_Followup_Submission.zip
```

The follow-up packager uses a committed source revision and the verified prior archive, with each historical evidence member copied byte for byte. Follow the recipient checks from the extracted follow-up ZIP. [Replay instructions](FOLLOWUP_REVIEW.md#reproduce-the-release)

### Run the matched GZD-5 MSP transport comparison

Use the frozen XPU environment, `$protocol` from the Galaxy10 freeze and the receipt paths from the prospective GZD-5 run. Set `$freshPolicy` to the committed passing JPEG 95 policy JSON. The benchmark opens a private IPv4 loopback connection for each pass. It reads the same 400 qualified objects through both encoders and runs the three frozen models at batch size 32. [Locked conditions and decision rule](configs/extensions/gzd5-msp-transport.yaml)

```powershell
& $pythonExe ./scripts/benchmark_gzd5_msp_transport.py --baseline $protocol --cohort $freshProtocol --scores $freshScoreIndex --verdict $freshVerdict --policy $freshPolicy --output artifacts/msp-systems
```

Set `$mspTiming` to the printed timing JSON and use the locked CPU environment to replay the recorded scores, queues, byte counts and paired timing decision. This check reads the verified follow-up archive as its source.

```powershell
$followupArchive = 'artifacts/course-handoff/Lossy_Universe_Followup_Submission.zip'
& $cpuPython ./scripts/verify_gzd5_msp_transport.py --timing $mspTiming --archive $followupArchive --output artifacts/msp-systems/verification.json
& $cpuPython ./scripts/package_gzd5_msp_systems.py --timing $mspTiming --proof artifacts/msp-systems/verification.json --output artifacts/course-handoff/Lossy_Universe_MSP_Systems_Supplement.zip
```

The independent replay checks staged timing, measured application bytes, saved prospective scores and exact top-50 membership and order. A full measurement rerun requires the frozen model and pixel artifacts. [MSP systems report](MSP_SYSTEMS_REPORT.md)

### Run the fresh GZD-8 replication

Use the locked CPU environment and the pinned GZD-8 core and extended volunteer files. The earlier GZD-8 cohort receipt directory, amended GZD-5 plan, GZD-5 verdict and terminal SQLite journal bind the prior-use exclusions. The fresh allocation uses these records before opening any new model scores. The replication uses a separate output root. [Direct volunteer release](https://zenodo.org/records/8360385) · [Locked protocol](configs/extensions/gzd8-fresh-replication.yaml)

```powershell
$replication = 'artifacts/replication'
& $cpuPython ./scripts/plan_gzd8_replication.py --study artifacts/development --core $gzd8Core --extended $gzd8Extended --prior-cohort $priorGzd8Cohort --prior-gzd5-plan $priorGzd5Plan --prior-gzd5-verdict $priorGzd5Verdict --prior-gzd5-journal $priorGzd5Journal --output "$replication/evaluation"
& $cpuPython ./scripts/acquire_prospective_utility.py --study artifacts/development --plan $replicationPlan --cohort $priorGzd8Cohort --exclude-qualification $priorGzd5Journal --output "$replication/acquisition" --workers 6 --max-attempts 950
```

Set `$replicationPlan` and `$replicationCohort` to the paths printed by the two commands. If qualification pauses on a transient request, rerun with the same plan and journal arguments. Scoring uses the locked XPU environment. The final command records the closed branch when the original gate misses.

```powershell
& $pythonExe ./scripts/score_prospective_utility.py --baseline $protocol --plan $replicationPlan --cohort $replicationCohort --output "$replication/evaluation"
& $cpuPython ./scripts/evaluate_prospective_utility.py --plan $replicationPlan --cohort $replicationCohort --scores $replicationScores --output "$replication/evaluation"
& $pythonExe ./scripts/run_prospective_policy.py --baseline $protocol --plan $replicationPlan --cohort $replicationCohort --scores $replicationScores --verdict $replicationVerdict --output "$replication/evaluation"
```

The score and verdict stages print the paths for `$replicationScores` and `$replicationVerdict`. Package the committed report and source after all three stages complete.

```powershell
& $cpuPython ./scripts/package_gzd8_replication.py --runs "$replication/evaluation" --frozen (Split-Path $replicationCohort) --journal "$replication/acquisition/progress.sqlite" --output artifacts/course-handoff/Lossy_Universe_GZD8_Replication.zip
```

The archive includes the receipts, candidate-level evidence, and offline verification script. [Replication report](GZD8_REPLICATION_REPORT.md)

## Preview the research exhibit

The static exhibit replays the measured rank change, compares the archived GZD-5 review queues and times, and shows where the fresh GZD-8 JPEG test stopped. Run these commands from the repository root with the project Python environment. The export uses the four verified course-handoff ZIPs and the frozen Galaxy10 codec payload already produced by the research workflow.

```powershell
python scripts/export_site.py
python scripts/check_site.py --package artifacts/course-handoff/Lossy_Universe_Website.zip
python -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open [the local exhibit](http://127.0.0.1:8000/) or its [evidence index](http://127.0.0.1:8000/evidence/). The portable ZIP includes the exhibit, reports, research archives and instructions for launching a copy. The pixel scene can be regenerated with `python scripts/draw_observatory.py`.
