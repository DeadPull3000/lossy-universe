# Lossy Universe project handoff

**Final project handoff · 25 November 2026**

Lossy Universe is a machine learning systems benchmark for ranking galaxy cutouts for human review after image compression. It measures how many withheld morphologies reach a fixed review queue, what those images cost to store and transfer, and which parts of the scoring system dominate runtime. The research runs from the frozen Galaxy10 benchmark through the prospective GZD-5 comparison and matched online transport trace. The architecture brief and critical review informed the implementation and revision phases. [Implementation plan](Lossy_Universe_Implementation_Plan.md) · [Course report](COURSE_REPORT.md) · [Final submission archive](artifacts/course-handoff/Lossy_Universe_Final_Submission.zip)

## What the system identifies

The CNN learned eight familiar Galaxy10 morphology classes. Disturbed and merging galaxies were withheld from fitting and used as the two unfamiliar classes during evaluation. The primary detector ranks each candidate by the Euclidean distance from its normalized embedding to the tenth nearest embedding in a familiar training bank. Higher scores get earlier review. Maximum-softmax unfamiliarity is a secondary comparator in the core benchmark.

A top-50 queue spends exactly 50 review slots. Recall@50 is the fraction of all withheld objects that the queue retrieves. Fixed-threshold alarms use a separate familiar-validation cutoff and can flag more or fewer than 50 objects. The evaluator retains the catalogue labels until scoring is committed. Unfamiliarity scores prioritize candidates for human review. Claims of astronomical discovery require independent scientific evidence. [Detector and data design](COURSE_REPORT.md#data-and-controlled-comparison)

## Implementation completed

| Phase | Built and verified |
| --- | --- |
| 1. Offline pipeline | A Python 3.11 CLI, locked dependencies, typed YAML profiles, deterministic synthetic HDF5 fixtures, an end-to-end CPU smoke run, and known-answer ranking tests. |
| 2. Data and codecs | Download and checksum verification, identity and positional-overlap audit, canonical cutouts, deterministic familiar splits, a byte-preserving RGB memory map, and a familiar-validation JPEG rate sweep. |
| 3. Training and scoring | A familiar-class CNN, normalized embedding banks, exact kNN and softmax scoring, familiar-validation alarm calibration, CPU and Intel XPU profiles, preflight timing, and resumable epoch checkpoints. |
| 4. Protocol freeze | A hash-pinned snapshot of models, codec recipes, object identities, benchmark sample, source, and runtime. Candidate scoring receives an image-only view of the pool. |
| 5. Paired execution | Independent encoding and scoring for each condition and seed, restartable stage receipts, lossless PNG controls, embedding movement checks, and local timing and memory measurements. |
| 6. Evaluation | Fixed-budget retrieval metrics, familiar-class macro F1, random-review references, paired bootstrap intervals, rank movement diagnostics, and a visual atlas with source tables. |
| 7. Reproduction | A course report, demo walkthrough, independent queue recounts, byte-exact replay of a full score pair, and a validated submission ZIP. |

Using the same cutouts, checkpoints, and queue size across conditions isolates the effect of the additional encoding in the core comparison. Selecting JPEG rates and alarm cutoffs on familiar validation avoids using candidate labels for tuning. Hash-checked receipts and atomic publication make it possible to resume and verify individual stages. [Implementation rationale](Lossy_Universe_Implementation_Plan.md) · [Run instructions](README.md)

## Frozen Galaxy10 results

The audited Galaxy10 DECaLS release contained **17,675** canonical 256 × 256 RGB cutouts and no unresolved positional pairs within the configured one-arcsecond review radius. Three CNNs were trained on Intel Arc using PyTorch XPU with seeds **17, 43, and 101**. Their familiar-validation macro F1 scores were **79.79%, 74.03%, and 78.97%**, respectively. The primary queue drew 50 reviews from **2,327 candidates**, including **116 withheld** objects. The broader evaluation union contained **2,457** candidates.

| Encoding | Mean payload per cutout | Savings vs. PNG | Withheld hits by seed | Mean Recall@50 |
| --- | ---: | ---: | --- | ---: |
| Original RGB | 196.6 kB | — | 3, 3, 8 | 4.02% |
| PNG | 143.9 kB | — | 3, 3, 8 | 4.02% |
| JPEG 95 | 56.2 kB | 61.0% | 3, 3, 8 | 4.02% |
| JPEG 55 | 13.6 kB | 90.6% | 3, 3, 4 | 2.87% |
| JPEG 15 | 4.0 kB | 97.2% | 5, 3, 2 | 2.87% |

JPEG 15 reduced mean Recall@50 by **1.15 percentage points**, with a paired 95% interval of **−2.01 to 4.02 points**. The upper bound was below the prespecified five-point tolerance on this pool. Original RGB exceeded the frozen zero-to-six-hit random-review range in one of three seeds, which limits the preservation claim. At JPEG 15, the familiar-class macro F1 drop was **12.26 points**, larger than the absolute change in retrieval recall. All **15** score partitions and **12** embedding movement checks passed, and PNG matched original pixels, queue ranks, and alarm flags across seeds. [Core results and hypotheses](COURSE_REPORT.md#retrieval-and-classification)

The four-way JPEG 15 replay substituted scores for familiar and withheld candidates independently to diagnose competition for review slots. Familiar-only substitution lowered recall by **2.87 points** on average. Withheld-only substitution raised it by **2.59 points**, and the interaction was **−0.86 points**. In seed 43, the original and JPEG queues each found three withheld objects and all three identities changed. The replay uses known labels for diagnosis after scoring. [Queue replay](COURSE_REPORT.md#exploratory-jpeg-15-queue-replay)

## Independent GZD-8 transfer

Galaxy10's familiar test partition was already used by the frozen scoring union, so the follow-up qualified fresh candidates using Galaxy Zoo DESI volunteer labels and Legacy Surveys DR8 cutouts. The process audited catalogue label rules, screened positional matches against Galaxy10, excluded pilot objects, and froze image-qualified membership. The final pool contained **2,327 galaxies**, including **58 disturbed and 58 merging** galaxies. Only **524** cutouts met the historical Galaxy10 size threshold. This is a separate transfer population with a different source-size distribution. [External preparation](README.md#qualify-and-freeze-external-images)

| Detector | Original Recall@50 | JPEG 15 Recall@50 | JPEG loss with paired 95% interval |
| --- | ---: | ---: | ---: |
| Pooled kNN | 5.75% | 1.15% | 4.60 points (1.44 to 7.76) |
| Class-normalized kNN | 6.03% | 0.86% | 5.17 points (2.30 to 8.33) |

Class normalization scaled each familiar class's tenth-neighbour distance using its familiar-validation 95th percentile. Its original-image gain was **0.29 points**, with a paired interval of **−1.44 to 2.30**. It missed the prespecified improvement gate. Both detectors cleared the chance threshold in two of three original-image seeds. All six JPEG 15 queues fell below that threshold. JPEG 15 saved **97.47%** of bytes relative to PNG, and the independent PNG control passed for every external object. [External transfer results](COURSE_REPORT.md#independent-gzd-8-transfer-study)

### JPEG-matched reference bank and recalibration

The follow-up re-embedded the same **10,318 familiar training objects** at JPEG 15 with the frozen CNNs. Holding the compressed queries and model weights fixed tests the effect of swapping the bank. The alarm experiment separately recalibrated the cutoff for each bank on **2,212 familiar JPEG 15 validation images**.

| Pool | JPEG 15 with original bank | JPEG 15 with matched bank | Recall gain with paired 95% interval |
| --- | ---: | ---: | ---: |
| Galaxy10 | 2.87% | 4.31% | +1.44 points (−0.86 to +4.31) |
| GZD-8 | 1.15% | 2.59% | +1.44 points (−0.86 to +3.45) |

The gain intervals include zero. The matched GZD-8 queues retrieved **1, 4, and 4** withheld objects, all below the six-hit chance threshold. On that pool, matching and recalibration together reduced familiar alarms from **59.58% to 27.17%** and reduced withheld alarms from **59.77% to 35.63%**. The familiar alarm rate remained above the 5% validation target. The study is exploratory because it reuses evaluated pools. [Matched-bank results](COURSE_REPORT.md#exploratory-jpeg-matched-reference-banks)

## Prospective GZD-5 comparison

Image qualification made the original 520-object design infeasible. Before scoring, the project registered a 400-object cohort with 20 withheld galaxies and kept the 50-review budget and operating gates. Original-image MSP found **11, 11 and 9** withheld galaxies against **4 per seed** for the shape baseline, with a one-sided lower gain bound of **2.33 hits**. JPEG 95 matched all three hit counts and used **64.42%** fewer image bytes than PNG. Its one-sided upper bound of **0.33 lost hits** cleared the one-hit limit. These results apply to review of 12.5% of an image-qualified GZD-5 pool. [Original-image result](COURSE_REPORT.md#prospective-gzd-5-original-image-utility) · [Compression result](COURSE_REPORT.md#prospective-jpeg-95-policy)

## Systems experiments

### Compute and search

- **Local codec benchmark.** On the same 256 cutouts and seed 17 Arc model, batched queue construction took **2.67 s** for raw RGB, **9.24 s** for PNG, **2.98 s** for JPEG 55, and **3.05 s** for JPEG 15. Measured peak tensor allocation was about **9.6 MB** for serial scoring and **294.1 MB** for batched scoring. The original transfer model adds payload bits divided by an assumed link rate to measured local time. [Local processing benchmark](COURSE_REPORT.md#local-processing-and-modelled-transfer)
- **Intel AI Boost NPU pilot.** The NPU ran inference on 128 familiar validation cutouts via OpenVINO. The completed training runs used Arc. NPU CNN time fell from **2.82 s to 0.78 s** at batch size 1 versus Arc, while whole-pass time went from **6.14 s to 5.84 s**. At batch size 32 the whole pass went from **1.27 s to 1.23 s**. CPU scoring limited the overall gain, measured pass times overlapped, and conversion and compile took **2.26 s** and **11.34 s** for the two batch sizes. Both methods preserved the top-50 queues and alarm flags in this workload. [NPU pilot](README.md#intel-ai-boost-inference-pilot)
- **Exact CPU search pilot.** Preparing the reference bank once and partially selecting neighbours within each tile preserved distances, neighbour IDs, ranks and alarms across all **36,855** frozen score rows. On the matched 256-cutout Arc workload, whole-pass median time went from **10.45 s to 5.15 s** at batch size 1 and **2.75 s to 2.11 s** at batch size 32. [Exact-search pilot](README.md#exact-nearest-neighbour-search-pilot)

### Preview and lossless refetch

The two-pass workflow ranks JPEG previews and fetches lossless PNG copies for a shortlist. It can rerank only the candidates that reached that shortlist. The byte-matched random-fetch control averaged **3.74% Recall@50** on GZD-8.

| Pooled-kNN policy on GZD-8 | Recall@50 | Share of PNG-for-all payload |
| --- | ---: | ---: |
| PNG for all | 5.75% | 100.00% |
| JPEG 95 for all | 5.75% | 34.99% |
| JPEG 55 for all | 4.02% | 8.19% |
| JPEG 55, then fetch 200 PNGs | 5.46% | 16.56% |
| JPEG 15 for all | 1.15% | 2.53% |

JPEG 95 retained every original pooled-kNN withheld hit in every seed. JPEG 55 with refetch gained **1.44 points** over JPEG 55 alone, with a paired interval of **−0.86 to 4.02**. These are exploratory results from the previously evaluated GZD-8 pool. [Rate and refetch tests](COURSE_REPORT.md#exploratory-rate-and-lossless-refetch-results)

### Measured transport and streaming

The transport experiment used paced loopback TCP and controlled round-trip delays on one host. The matched streaming experiment overlapped batch encoding, transfer, and inference. It used the same **256 cutouts**, **22 refetches**, model, link settings, and verified application bytes as the serial comparison. All **48** measured passes preserved the historical final queue and request count.

| Link setting | JPEG 95 serial | JPEG 95 streamed | JPEG 55 with refetch serial | JPEG 55 with refetch streamed |
| --- | ---: | ---: | ---: | ---: |
| 25 Mbps, 30 ms RTT | 6.60 s | 4.46 s | 4.89 s | 3.90 s |
| 100 Mbps, 30 ms RTT | 3.61 s | 2.51 s | 3.43 s | 3.17 s |
| 1,000 Mbps, 30 ms RTT | 2.67 s | 2.37 s | 2.95 s | 2.88 s |
| 1,000 Mbps, 150 ms RTT | 2.83 s | 2.55 s | 3.17 s | 3.13 s |

Streaming reduced JPEG 95 median latency by **10% to 32%** and reversed the ordering of the two policies at 100 Mbps. Streamed refetch remained faster at 25 Mbps. Gigabit refetch gains were small relative to timing variation. The measured results cover a single-host workload and exclude connection setup and TCP/IP headers. [TCP measurements](COURSE_REPORT.md#controlled-tcp-transfer) · [Matched streaming measurements](COURSE_REPORT.md#matched-streaming-follow-up)

The eight-pair follow-up at 100 Mbps verified every online PNG shortlist, request barrier and final queue. In both execution modes, timing pairs favoured each policy on different repeats. The latency ordering remains unresolved. The exact-search hardening replay independently verified **36,855** scored rows, and matched batch-1 whole-pass latency fell from **11.10 s to 5.11 s**. [Paired request traces](COURSE_REPORT.md#paired-online-request-traces-at-100-mbps) · [Exact-search assessment](COURSE_REPORT.md#exact-search-hardening)

## Verification and handoff

| Deliverable | Contents and checks |
| --- | --- |
| [Course report](COURSE_REPORT.md) | Full methods, results, uncertainty, limitations, and experimental boundaries. |
| [README](README.md) | Commands for the smoke test, frozen study, and follow-up experiments. |
| [Demo walkthrough](DEMO.md) | Atlas tour, image case replay, and commands for an offline queue replay from packaged scores. Open it after extracting the archive to use its atlas links. |
| [Final submission archive](artifacts/course-handoff/Lossy_Universe_Final_Submission.zip) | Committed source, atlas and figure data, historical and prospective score receipts, calibration audit, and independently replayable online request traces. |

Independent recounts matched all 15 primary Galaxy10 queues and all 12 external transfer queues. A separate recount from the matched-bank object scores reproduced all 18 queue hit counts, alarm totals, and paired intervals. Atlas case 21 reproduced a withheld object's fall from rank **47 to 360**. A full seed 17 replay regenerated both the original and JPEG 15 score tables and embedding arrays byte for byte over **2,457** objects per encoding. The final archive contains the inputs for recounting the prospective gates and replaying all 36 request traces. [Reproduction evidence](COURSE_REPORT.md#reproduction)

- **Frozen Galaxy10 study** `78c3b67c1071f29f81bb114fa66f14a854eda3f31475f261461a78ce231852d0` · reported core run revision `5914c19`
- **External GZD-8 study** `68fadc61ec0325e691941a77657f0b94aaf0ecc68524d7e97ef13dcee36d4d5d`
- **Prospective GZD-5 study** `963a21033bf1a752864ccec14a9505ad5ae98c20b9be3ed2cbb73faa8872aebf`

Conventional Commit milestones include the frozen handoff (`79a3d1a`), NPU pilot (`2e36f40`), external transfer (`de56b4b`), matched-bank results (`a655eb8`), independent exact-search verification (`c1bb4b0`), online request trace (`9ea852b`), and prospective compression policy (`1de1840`). Use `git log --oneline` for the full sequence.

## Boundaries of the completed work

The source images are display RGB cutouts. Original RGB means the supplied decoded pixels before the study's additional compression. The results cover visible morphology, a constructed 5% withheld prevalence, and three fitted seeds. JPEG effects vary by pool and by seed, and external JPEG 15 retrieval remains weak after matching. The scope and entry criteria for calibrated FITS, other codecs, compression-aware training and production transport are recorded in the plan. [Deferred extensions](Lossy_Universe_Implementation_Plan.md#deferred-extensions)
