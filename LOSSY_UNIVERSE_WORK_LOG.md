# Lossy Universe research and implementation record

**26 November 2026 · Machine Learning Systems final project · Completed research through `6c655e9`**

I turned the supplied architecture brief into a seven-phase implementation plan, built and ran the benchmark, and used the critical reviews to drive eight revision phases, a submission replay, a matched MSP systems experiment and a fresh-object replication. The records preserve the positive, negative and inconclusive outcomes with the commands and evidence needed to audit them. [Implementation plan](Lossy_Universe_Implementation_Plan.md) · [Course report](COURSE_REPORT.md)

| Completed experiment | Finding |
| --- | --- |
| Frozen Galaxy10 benchmark | Original pooled kNN exceeded the locked random range in one of three seeds. At JPEG 15, seed 101 fell from eight withheld hits to two. |
| Independent GZD-8 transfer | JPEG 15 reduced pooled kNN Recall@50 from 5.75% to 1.15%. |
| Prospective GZD-5 utility and JPEG 95 | MSP passed the utility gate. JPEG 95 retained all 31 withheld hit occurrences across the three 50-slot queues and saved 64.42% of PNG payload. |
| Exact search and GZD-8 refetch | Prepared kNN preserved all 36,855 scored rows and accelerated the measured pipeline. The faster preview policy at 100 Mbps remained unresolved. |
| Matched GZD-5 MSP delivery | JPEG 95 reached the ranked queue 11.32 s sooner at the median on the tested serial, encode-on-request loopback workload. |
| Fresh GZD-8 replication | MSP found 6, 7 and 7 withheld objects, missing the eight-hit floor. The preregistered stop closed JPEG 95 scoring on this pool. |

## Research question and what the model identifies

The benchmark asks how additional compression changes which galaxies reach a fixed human-review queue and what it costs to store, process, and transfer the images. The CNN learns eight familiar morphology classes. Disturbed and merging galaxies are held out of training and later supply known examples of unfamiliarity. A high score gives a cutout earlier review. Astronomical discovery requires separate evidence, and the labels are volunteer morphology classifications.

The core pooled k-nearest-neighbour score is the Euclidean distance to the **tenth** nearest familiar training embedding after normalization. Maximum-softmax unfamiliarity (MSP) ranks by lower maximum familiar-class probability. The external class-normalized score takes the minimum class-specific tenth-neighbour distance after scaling by that class's familiar-validation 95th percentile. The shape baseline ranks by distance in standardized concentration and 180° asymmetry. The core uses pooled kNN as its primary score, while the prospective GZD-5 comparison uses MSP.

At budget `K`, recall divides the withheld hits by all withheld objects and precision divides the same hits by `K`. A separate familiar-validation threshold generates a variable number of alarms. Under uniform sampling without replacement, the count of withheld hits is hypergeometric. The original Galaxy10 rule required exceeding the central random range of 0–6 hits, which means at least seven. The exact one-sided 5% threshold is six hits. The two criteria are recorded separately. [Definitions and chance reference](COURSE_REPORT.md#retrieval-and-classification)

## Original implementation

| Phase | What I built and checked | Why the decision mattered |
| --- | --- | --- |
| 1. Offline smoke | Created the Python package and CLI, locked CPU and XPU dependencies, added YAML profiles, and ran the complete pipeline on a deterministic HDF5 fixture. The smoke run covers 136 canonical objects, a duplicate view and a 20-candidate pool. A separate hand-worked six-object fixture checks ranking and metrics. | A complete synthetic run made data, scoring and artifact failures diagnosable before downloading the real release or fitting models. |
| 2. Galaxy10 acquisition and codec pilot | Verified the pinned release MD5 and recorded SHA-256, audited the schema and canonical object IDs, grouped exact duplicate arrays, checked positions within one arcsecond, split at the object level, and wrote a byte-preserving RGB memory map. Swept JPEG quality on familiar validation only. | One object gets one review slot. The memory map avoids repeatedly decompressing HDF5 chunks that span 553 images. Validation-only selection keeps test scores outside codec choice. |
| 3. Training and detector pilot | Implemented the compact CNN, familiar validation checks, normalized training banks, exact kNN and MSP, and familiar-validation alarm calibration. Added a CPU profile, Intel XPU deterministic support, sampled training forecasts, epoch-boundary pause and resume, and atomic recovery checkpoints. | Training duration and Windows interruptions were practical risks. Checkpoints restore optimizer and random state, and completed receipts distinguish freeze-eligible fits from preflight or paused runs. |
| 4. Protocol freeze | Froze the source fingerprint, runtime, recipes, roles, candidate pools, benchmark sample, fitted models and reference banks. Used an image-only scoring view and evaluator custody for labels. | Pairing the same image and fit across conditions isolates the additional encoding. Opening labels after scoring protects the evaluation from accidental tuning. |
| 5. Paired execution and benchmarking | Encoded each condition once and scored the same object union for every seed. Checked partition coverage, PNG parity, embedding movement, timing boundaries, and per-pass accelerator memory. Added digest-based reuse and a retry for transient Windows publication locks. | Completeness and lossless parity are validity tests for a compression comparison. Separating local work from modeled transfer keeps each measurement interpretable. |
| 6. Evaluation and atlas | Generated fixed-budget and alarm metrics, per-class and per-seed views, random-review references, paired bootstrap intervals, turnover and rank diagnostics, figures, and paired original/reconstruction/residual examples. | A stable mean or hit count can conceal individual losses, and a fixed threshold answers a different question from a fixed review queue. |
| 7. Reproduction and handoff | Wrote the report, instructions and demo. Replayed an individual atlas card, recounted queues independently, reran a full score pair, and built the first submission archive. | Exact counts and file-backed checks make the claims auditable from the evidence. |

The core uses a 128-dimensional embedding, batch size 32 and CNN widths 16/32/64/128. The three completed fits used Intel Arc through PyTorch XPU, seed order **17, 43, 101**, and selected epochs **39, 29, 32**. Their checkpoint-selection familiar macro F1 values were **79.79%, 74.03%, 78.97%**. The standard CLI covers audit, split, codec pilot, train, freeze, encode, score, evaluate, benchmark and report. Hash-addressed stage receipts record inputs and outputs and allow verified recovery. [Runtime configuration](configs/core-xpu.yaml) · [Core configuration](configs/core.yaml) · [Run instructions](README.md)

## Frozen Galaxy10 results

The audit kept 17,675 canonical 256 × 256 RGB cutouts and recorded zero unresolved positional pairs. The scoring union had 2,457 objects. The primary pool had 2,327 candidates with 116 withheld objects and 50 review slots. The 1%, 5% and 10% prevalence pools and 25-, 50- and 100-slot budgets supported secondary comparisons. The five conditions were supplied RGB, exact PNG, and JPEG 95, 55 and 15 using 4:4:4 chroma sampling. All 15 scoring partitions and 12 embedding movement checks passed. PNG matched original pixels, full ranks and alarm flags. [Frozen data and recipes](COURSE_REPORT.md#data-and-controlled-comparison) · [Study configuration](configs/core.yaml)

| Pooled kNN condition | Withheld hits by seed | Mean precision | Mean Recall@50 | Mean payload per cutout | PNG payload saved |
| --- | --- | ---: | ---: | ---: | ---: |
| Uniform review, expectation | 2.49 expected per queue | 4.98% | 2.15% | — | — |
| Original RGB | 3, 3, 8 | 9.33% | 4.02% | 196.6 kB | — |
| PNG | 3, 3, 8 | 9.33% | 4.02% | 143.9 kB | — |
| JPEG 95 | 3, 3, 8 | 9.33% | 4.02% | 56.2 kB | 61.0% |
| JPEG 55 | 3, 3, 4 | 6.67% | 2.87% | 13.6 kB | 90.6% |
| JPEG 15 | 5, 3, 2 | 6.67% | 2.87% | 4.0 kB | 97.2% |

- **Original-image utility.** The original detector averaged 4.67 hits and exceeded the frozen chance range in one of three seeds. The 50-slot budget capped attainable recall at 43.10%. A compression-preservation claim therefore needed a stronger original-image operating point.
- **Historical H1.** JPEG 15 mean recall loss was 1.15 percentage points, with a paired 95% interval from −2.01 to 4.02 points. The upper endpoint fell below the locked five-point margin. That margin corresponds to 5.8 hits, enough to absorb the observed original mean of 4.67 hits. Seed 101 fell from eight hits to two, while seed 17 gained two. Omitting seed 101 shifts the average loss to −0.86 points, illustrating sensitivity. The published estimate retains all seeds.
- **Historical H2.** Familiar macro F1 was 74.59% on original inputs and 62.33% at JPEG 15. The pooled-kNN statistic, absolute recall change minus absolute macro F1 change, was −11.11 points with a paired interval of −13.31 to −7.76. The JPEG 95 and 55 pointwise intervals span zero. The revision shows the complete rate-by-scorer table for pooled kNN and MSP.
- **Queue movement.** The four-way JPEG 15 replay switched familiar and withheld scores independently and rebuilt each queue. Familiar-only substitution changed mean recall by −2.87 points, withheld-only by +2.59 points, and their interaction by −0.86 points. In seed 43, original and JPEG 15 each found three withheld galaxies, with disjoint withheld memberships and only five total objects shared. This is a score-competition diagnostic on a previously opened pool.
- **Uncertainty.** The historical contrasts use 2,000 paired, class-stratified object draws with a fresh queue cutoff per draw. They condition on the fitted models and cohort composition. The revision exported the draw-level contrasts and checked near-cutoff deletions and seed sensitivity. [Core results and replay](COURSE_REPORT.md#retrieval-and-classification)

## Independent GZD-8 transfer and exploratory follow-ups

The Galaxy10 familiar test objects had already been scored. I audited a separate Galaxy Zoo DECaLS volunteer catalogue and defined vote-fraction and vote-count label rules. I checked positions against Galaxy10 and neighbouring catalogue objects, excluded 20 pilot objects, acquired the DR8 `grz` JPEG cutouts, and locked qualified membership. The ledger recorded 2,558 terminal decisions, including 230 strong CCD-edge rejections. The final 2,327 objects included 58 disturbed and 58 merging galaxies. Only 524 cutouts (22.5%) met the historical size flag. All 2,327 PNG pixel controls passed. [GZD-8 provenance and image qualification](COURSE_REPORT.md#independent-gzd-8-transfer-study)

| Detector | Original hits | JPEG 15 hits | Original Recall@50 | JPEG 15 Recall@50 | Recall loss with paired 95% interval |
| --- | --- | --- | ---: | ---: | --- |
| Pooled kNN | 7, 5, 8 | 0, 2, 2 | 5.75% | 1.15% | 4.60 pp (1.44 to 7.76) |
| Class-normalized kNN | 7, 5, 9 | 0, 2, 1 | 6.03% | 0.86% | 5.17 pp (2.30 to 8.33) |

The candidate detector's original-image gain over pooled kNN was +0.29 points with an interval from −1.44 to 2.30, so it missed its improvement gate. JPEG 15 saved 97.47% of PNG bytes, and all six compressed queues fell below the external chance threshold. Their withheld hits were all merging galaxies. An independent recount matched the 12 top-50 queues. Survey provenance, source size, labeling and image qualification limit the scope of this transfer comparison. [Transfer evaluation](README.md#compare-two-unfamiliarity-scores)

### JPEG rate and two-pass refetch

I replayed direct rates and a two-pass policy with measured payloads. The latter sends JPEG previews, ranks them, fetches shortlist PNGs and reranks those candidates. I compared it with random refetch under the same byte caps. The shortlist places a hard ceiling on which objects the second pass can retrieve.

| GZD-8 pooled kNN policy | Recall@50 | Share of PNG payload |
| --- | ---: | ---: |
| PNG for all | 5.75% | 100.00% |
| JPEG 95 for all | 5.75% | 34.99% |
| JPEG 55 for all | 4.02% | 8.19% |
| JPEG 55, then fetch 200 PNGs | 5.46% | 16.56% |
| JPEG 15 for all | 1.15% | 2.53% |

JPEG 95 retained every original withheld hit on this pool. Refetch gained 1.44 points over JPEG 55 alone, with an interval from −0.86 to 4.02. The byte-matched random control averaged 3.74% recall. JPEG 15 plus 400 PNG fetches reached only 2.30% recall. These opened-pool comparisons motivated the later locked JPEG 95 choice. They remain exploratory. [Rate and refetch methods and results](COURSE_REPORT.md#exploratory-rate-and-lossless-refetch-results)

### Matched reference bank and alarm calibration

I re-embedded the same 10,318 familiar training images at JPEG 15 with the frozen CNNs and rescored the same compressed queries. The matched bank raised recall from 2.87% to 4.31% on Galaxy10 and from 1.15% to 2.59% on GZD-8. Both gains were 1.44 points, and both paired intervals included zero. GZD-8 matched queues found 1, 4 and 4 withheld objects. A separate recount reproduced all 18 queue counts and the paired intervals.

To isolate threshold effects, I fitted both banks on the same 2,212 familiar validation objects under both input encodings. Each of the 12 seed-specific fits flagged 110 validation objects (4.97%). The comparison kept JPEG 15 queries fixed and also kept a shared numeric-cutoff score-shift diagnostic.

| GZD-8 JPEG 15 query bank | Validation pixels for cutoff | Familiar alarm rate | Withheld alarm rate | Mean alerts per seed |
| --- | --- | ---: | ---: | ---: |
| Original | Original RGB | 59.58% | 59.77% | 1,386.67 |
| Original | JPEG 15 | 48.98% | 49.43% | 1,140.33 |
| JPEG 15 | Original RGB | 2.64% | 2.01% | 60.67 |
| JPEG 15 | JPEG 15 | 27.17% | 35.63% | 642.00 |

The smallest mean alarm volume still exceeded 50 and recovered only 2.33 of 116 withheld objects on average. The JPEG bank with JPEG validation recovered 41.33 withheld objects and produced 600.67 familiar alarms per seed. The lower alert rate and the fixed-budget retrieval result measure different operating decisions. The final audit independently reconstructed all cutoffs and checked 30 alarm/rank cells. [Matched-bank evidence](COURSE_REPORT.md#exploratory-jpeg-matched-reference-banks) · [Calibration matrix](COURSE_REPORT.md#complete-alarm-calibration-matrix)

## Systems work

### Local processing, training hardware and NPU

The local codec benchmark used 256 fixed candidates, one frozen seed-17 model, four CPU threads and five measured repeats after warmup. It distinguished immediate encoding, stored replay and batching. Batched totals were **2.67 s** for raw RGB, **9.24 s** for PNG, **2.98 s** for JPEG 55 and **3.05 s** for JPEG 15. Measured peak tensor allocation was about 9.6 MB in serial and 294.1 MB in batched scoring, including the resident model. The separate process RSS peak was 1.56 GB. The serial link model adds the time to transmit the actual encoded payload to measured local time. [Local processing results](COURSE_REPORT.md#local-processing-and-modelled-transfer)

The Intel AI Boost test moved frozen CNN inference to an OpenVINO NPU graph and kept the CPU reference search. It used 128 familiar validation cutouts, with separately compiled static graphs at batch sizes 1 and 32. Relative to Arc, batch-1 CNN time went from 2.82 s to 0.78 s, while whole-pass time went from 6.14 s to 5.84 s. Batch-32 whole-pass time went from 1.27 s to 1.23 s. Conversion and compile took 2.26 s and 11.34 s, respectively. Top-50 queues and alarm flags matched on that workload. Whole-pass measurements overlapped between devices, and CPU scoring limited the gain. Training and the main study used Arc. [NPU pilot](README.md#intel-ai-boost-inference-pilot)

### Exact CPU search

I prepared the bank once and selected neighbours within bounded tiles, with deterministic lower-ID tie resolution. The first pilot reduced whole-pass medians from 10.45 s to 5.15 s at batch 1 and 2.75 s to 2.11 s at batch 32. The revision added an independent direct-distance global-sort oracle for boundary ties, near ties, duplicate vectors, uneven and short tiles, and ownership of the prepared snapshot. All 36,855 frozen score rows across 15 partitions matched saved distances, neighbour IDs, ranks and alarms. [Exact-search source](scripts/exact_search.py) · [Independent fixtures](tests/test_exact_search.py)

| Batch | Full sort on saved embeddings | Prepared search on saved embeddings | Full-sort whole pass | Prepared-search whole pass |
| --- | ---: | ---: | ---: | ---: |
| 1 | 14.68 s | 2.43 s | 11.10 s | 5.11 s |
| 32 | 1.39 s | 0.46 s | 3.83 s | 2.56 s |

The table uses five paired repeats. Preparation took 32.26 ms and retained 10.73 MB of arrays. At batch 32, traced allocation was 14.47 MB for the full sort and 2.77 MB of additional allocations for prepared search. Adding the resident arrays gives about 13.50 MB for the prepared path under the measured scope. The trace excludes native BLAS workspace. The embedding-only and whole-pass columns use separate timed runs. [Exact-search assessment](COURSE_REPORT.md#exact-search-hardening)

### Local preview, paced TCP and streaming

The preview timing workload fixed 256 GZD-8 cutouts, seed 17, 22 refetches and six review slots. Local medians were 1.39 s for JPEG 55, 1.55 s for JPEG 95, 1.76 s for JPEG 55 plus PNG refetch and 4.49 s for PNG. I then implemented paced IPv4 loopback TCP with controlled RTT, measured bytes and actual request counts, and added a matched streaming mode with one-batch read-ahead and overlapping stage work. The earlier matched experiment reconciled all 48 measured passes to the saved queues and byte counts. It found a 10% to 32% reduction in JPEG 95 median latency from streaming and an apparent ordering change at 100 Mbps. [TCP experiment](COURSE_REPORT.md#controlled-tcp-transfer) · [Matched streaming](COURSE_REPORT.md#matched-streaming-follow-up)

For the revision, I rotated the order across eight pairs at 100 Mbps and 30 ms RTT, and recorded the actual request IDs, scores, timing barriers, stage times, payload and framing. Replaying the first-pass scores reconstructed each requested PNG ID and verified that the PNG request started after shortlist ranking. All 32 measured passes and four startup passes matched the archived queues and byte accounting. JPEG 95 sent 12,771,475 application bytes in one request. Refetch sent 6,103,923 in two.

| Execution | JPEG 95 median | Refetch median | Median paired JPEG 95 minus refetch | Paired range |
| --- | ---: | ---: | ---: | ---: |
| Serial | 7.05 s | 6.82 s | +0.35 s | −1.50 to +3.99 s |
| Streamed | 7.05 s | 6.74 s | −0.15 s | −4.10 to +2.00 s |

Five serial pairs and four streamed pairs favoured refetch. The paired median signs follow the earlier apparent crossover, while the separate streamed medians favour refetch. The faster policy remains unresolved. This experiment used one workstation with an unmanaged OS file cache, with connection setup and TCP/IP headers outside the timing scope. [Online trace evidence](COURSE_REPORT.md#paired-online-request-traces-at-100-mbps)

## Critical review and eight revision phases

I used the supplied review to separate detector utility from compression preservation, make retrospective choices explicit, and make the evidence accessible for independent checking. The historical protocols and their outcomes remained available under their original study IDs. [Revision plan and exit evidence](Lossy_Universe_Implementation_Plan.md)

| Phase | Review question | Work completed and decision |
| --- | --- | --- |
| R1. Claims and evidence | Could the preservation claim hide weak original retrieval? | Revised the report to lead with original-image yield and external JPEG 15 degradation. Added the evidence index, provenance timeline, source-linked atlas figures and auditable archive. |
| R2. Cohort provenance | Which GZD-8 candidates were eligible, attempted, rejected or selected? | Rebuilt the ledger from catalogue rules, pilot exclusions, cutout decisions, quotas and frozen hashes. Added size and brightness strata and linked them to the same saved review queues. |
| R3. Queue and uncertainty audit | Could low counts, cutoff effects or seed variation change the interpretation? | Rebuilt 306 queue rows, paired intervals, exact random tails, cutoff sensitivities and turnover membership. Added across-rate H2 results, common-scale image examples and machine-readable figure sources. |
| R4. Bank and threshold | How much recovery came from changing the bank, and what happened to alert volume? | Completed the bank-by-validation-encoding matrix and independently reconstructed the fit thresholds, alarm counts and ranking comparisons. |
| R5. Original-image utility | Could a practical review queue beat a simple baseline on fresh images? | Ran a held-out development proxy, audited GZD-8 reserve capacity, registered the GZD-5 design and image-only amendment, and evaluated the locked gate after scoring. |
| R6. Exact search | Did the strongest systems optimization retain rankings at edge cases and under matched execution? | Added an independent oracle, replayed the entire frozen score matrix and measured the setup, search, whole pass and traced memory. |
| R7. Prospective compression | Could one preselected rate retain useful yield within an interpretable loss budget? | Ran JPEG 95 after the original-image gate passed, checked the PNG control, recorded individual payload evidence and independently replayed the two policy criteria. |
| R8. Online transport | Could the earlier 100 Mbps latency ordering be reproduced? | Measured paired requests with online shortlists and verified every trace. The measured variation leaves the latency ordering unresolved. |

### Development rehearsal and choice of fresh cohort

I withheld loose unbarred spirals in a separate seven-class development fit, with three seeds, 1,120 fit images and 625 checkpoint-selection images per seed, capped at six epochs. I used common data for pooled CNN kNN, MSP, a shape score and a size-only control. The shape features used display-domain concentration and 180° asymmetry with fixed apertures and background subtraction. All 1,302 query PNG controls passed. At 5% proxy prevalence and 50 slots, mean hits were 4.33 for pooled kNN, 4.67 for MSP, 1.00 for shape and zero for size. No seed exceeded the central random upper endpoint of six hits. The paired gain intervals for both CNN methods included zero. The higher MSP point estimate supported preselection for the fresh test, with pooled kNN and shape retained as comparators.

The GZD-8 reserve audit found 3,198 eligible catalogue rows outside recorded use, with zero remaining in four familiar strata. I moved to the separate GZD-5 vote catalogue, screened positions against Galaxy10 and recorded GZD-8 objects, and screened source and model-pixel hashes against prior use. The intent was a genuinely fresh candidate pool with representation in all eight familiar strata and both withheld morphologies. [Rehearsal and reserve audit](COURSE_REPORT.md#original-image-development-rehearsal) · [Initial GZD-5 plan](configs/extensions/r5-prospective-gzd5.yaml)

### What changed before opening the prospective scores

The initial GZD-5 design targeted 520 images, including 26 withheld. An acquisition worker initialization error was corrected before image acquisition. After 180 terminal image decisions, 83 round-smooth cutouts qualified and only 23 unattempted candidates remained against a quota of 108. The CCD-edge screen had rejected 38 in that stratum, so the maximum possible yield was 106. I stopped the initial run, kept its evidence, and registered an image-only amendment before scoring any candidate.

The amendment fixed 400 objects with 380 familiar, ten disturbed and ten merging galaxies. It permitted deterministic familiar-quota reallocation only on exhaustion, with a minimum of four per familiar class. Existing dispositions were reused only after checking source hashes. The final ledger recorded 732 terminal decisions, 326 CCD-edge rejections, 406 qualified objects and 400 selected. Eighteen selected objects met the historical size flag. All 400 PNG controls reproduced the source pixels. This kept 5% withheld prevalence, a 50-slot budget and the same gates, while increasing the reviewed fraction to 12.5%, versus 2.15% on the earlier full pools. [Image-only amendment](configs/extensions/r5-prospective-gzd5-amended.yaml) · [Qualification results](COURSE_REPORT.md#prospective-gzd-5-original-image-utility)

### Locked GZD-5 decisions

The first gate required at least eight withheld hits in at least two seeds and a one-sided 95% lower bound above zero on the seed-mean gain over shape. Scores were committed without query labels and evaluated after the cohort freeze. The paired calculation used 4,000 class-stratified object draws.

| Original-image score | Hits in seeds 17, 43 and 101 | Mean hits per 50 | Mean precision |
| --- | --- | ---: | ---: |
| Uniform review, expectation | 2.50 expected per queue | 2.50 | 5.00% |
| Shape kNN | 4, 4, 4 | 4.00 | 8.00% |
| Pooled CNN kNN | 9, 11, 7 | 9.00 | 18.00% |
| MSP | 11, 11, 9 | 10.33 | 20.67% |

MSP advanced to the compression test with a mean gain over shape of 6.33 hits and a one-sided 95% lower bound of 2.33. The sole locked rate was JPEG 95. Its gate required the same eight-hit floor in two seeds and a one-sided 95% upper bound of at most one lost hit.

JPEG 95 gave **11, 11 and 9** hits and shared **49, 48 and 49** of the 50 queue members with original scoring. Mean loss was zero and the upper bound was **0.33 hits**. The JPEG payload totaled **20,507,618 bytes** versus **57,632,430 bytes** for PNG, a **64.42% reduction**. This comparison supports JPEG 95 on the qualified GZD-5 workload, where one hit represents five recall percentage points. The candidate mix, review fraction and primary score changed relative to earlier cohorts, so the source of the stronger yield remains unresolved. [Original-image verdict](COURSE_REPORT.md#prospective-gzd-5-original-image-utility) · [JPEG 95 verdict](COURSE_REPORT.md#prospective-jpeg-95-policy)

## Reproduction and delivered evidence

| Deliverable | What it contains |
| --- | --- |
| [Implementation plan](Lossy_Universe_Implementation_Plan.md) | Original seven-phase build, decisions, fallback criteria, and the eight revision phases. |
| [Course report](COURSE_REPORT.md) | Experimental methods, exact counts, paired intervals, conditions and interpretation. |
| [README](README.md) and [demo](DEMO.md) | Environment setup, real-data and smoke commands, archive replay instructions, atlas walkthrough and claim-to-file evidence links. |
| [Historical course archive](artifacts/course-handoff/Lossy_Universe_Course_Submission.zip) | The earlier handoff at source snapshot `a655eb8`, with core, transfer, systems and matched-bank evidence. |
| [Revised archive](artifacts/course-handoff/Lossy_Universe_Revised_Submission.zip) | Intermediate source snapshot `4d0a9e7`, with 480 indexed members and evidence through the development proxy and calibration audit. |
| [Final submission archive](artifacts/course-handoff/Lossy_Universe_Final_Submission.zip) | Verified source snapshot `2183bda`, including the atlas, evidence index and prospective, search and traced transport artifacts. |
| [SHA-256 sidecar](artifacts/course-handoff/Lossy_Universe_Final_Submission.zip.sha256) and [verification receipt](artifacts/course-handoff/Lossy_Universe_Final_Submission.zip.verification.json) | Digest, verification scope, locked CPU runtime and independent replay counts. |

**What was independently checked**

- The individual atlas replay reproduced the payload digest and verified a seed-17 JPEG 15 case moving from rank 47 to 360. A full original and JPEG 15 replay from the same frozen checkpoint regenerated both score tables and embedding arrays byte for byte over 2,457 objects per encoding. This result applies to the recorded runtime.
- A separate sort matched every rank in all 15 primary Galaxy10 queues, the 12 external top-50 queues, and the 18 matched-bank queue counts and uncertainty intervals. The calibration and proxy audits independently reconstructed 12 cutoff fits, 30 alarm/rank cells, 72 development metrics and 24 development ranked queues.
- The final extraction verified 512 indexed archive members and 347 local atlas links, ran synthetic smoke, regenerated both offline queue replay files byte for byte, recounted nine prospective queues and 4,000 paired draws, reproduced the JPEG 95 decision from saved scores and bytes, and replayed 36 online traces. It checked the exact-search receipts for 36,855 frozen rows. The final workspace test suite passed all 47 tests. [Verification receipt](artifacts/course-handoff/Lossy_Universe_Final_Submission.zip.verification.json) · [Independent verification script](scripts/verify_research_completion.py)

| Study or archive | Identifier |
| --- | --- |
| Frozen Galaxy10 | `78c3b67c1071f29f81bb114fa66f14a854eda3f31475f261461a78ce231852d0` |
| Independent GZD-8 | `68fadc61ec0325e691941a77657f0b94aaf0ecc68524d7e97ef13dcee36d4d5d` |
| Prospective GZD-5 | `963a21033bf1a752864ccec14a9505ad5ae98c20b9be3ed2cbb73faa8872aebf` |
| Final archive SHA-256 | `313a6a076598bfa8311a754c4584aa9e179ffc6acbd48a697c97a643d5b8f228` |

To verify the ZIP from the repository root with the CPU environment installed, use the following command.

```powershell
& ./.venv/Scripts/python.exe ./scripts/verify_course_evidence.py --archive artifacts/course-handoff/Lossy_Universe_Final_Submission.zip
```

From the extracted directory, the locked CPU environment can run the following checks on the included evidence.

```powershell
uv sync --locked --extra cpu --python 3.11
$pythonExe = Join-Path $PWD '.venv/Scripts/python.exe'
& $pythonExe -m lossy_universe smoke --config configs/smoke.yaml --output-root artifacts/clean-smoke
& $pythonExe ./scripts/replay_queue.py --ranks evidence/evaluation/ranks.parquet --summary atlas/summary.json --output artifacts/offline-replay
& $pythonExe ./scripts/verify_research_completion.py
```

After environment setup, these checks run offline. Full real-image regeneration uses the original release, checkpoints, banks and frozen artifact tree from the research workspace. [Reproduction guide](DEMO.md)

## Scope of the completed research

The project measures additional compression of display RGB cutouts and controlled review queues. The paired bounds condition on the constructed morphology strata and the three fitted seeds. One host supplied the controlled transport data. A production throughput or tail-latency comparison would require separate endpoints and the intended concurrency. Calibrated FITS photometry, more codecs, faint-feature injection and compression-aware retraining are documented extensions with their own entry criteria. [Research closeout and extension scope](Lossy_Universe_Implementation_Plan.md#research-closeout)

## Research completed after the original archive

### Follow-up review and evidence replay

The follow-up review raised an object-level question left open by equal hit counts. I rebuilt the full-precision, ID-paired original and JPEG 95 MSP queues. All **31 withheld hit occurrences** survived across the three fitted queues. The 14 disturbed and 17 merging occurrences count repeated objects across seeds. The three full-queue overlaps were **49, 48 and 49 of 50**, with four familiar replacements in total. The package includes 2,400 paired score rows, 400 payload records per codec, and per-morphology kept, lost and gained IDs. The encoded totals were 57,632,430 PNG bytes and 20,507,618 JPEG bytes.

I tied the image-only amendment and label-free score commits to the evaluation using both qualification journals, plan and cohort digests, original seed receipts and the JPEG verdict. The replay verifies 13 committed events. SQLite recorded terminal dispositions and run IDs, with acquisition bounded by the adjacent recorded stages. I added a combined GZD-8/GZD-5 provenance and attrition view covering direct volunteer votes, the DR8 image recipe, branch vote support, prior-use screening, per-class dispositions, and display-feature quantiles.

I replayed 36 same-score budget rows, including **9 of 400** and **291 of 2,327**, to match the two historical review fractions approximately in both directions. At 50 GZD-5 reviews MSP led pooled kNN by **1.33 hits**, with a paired central 95% interval of **−1.67 to +4.00**. At nine reviews, pooled kNN found **3, 4, 3** and MSP **4, 3, 2**. The GZD-8 external archive contains pooled and class-normalized kNN scores for this comparison. The replay labels the missing MSP combinations. The report also separates aggregate and mean-seed alarm precision and provides independent figures for membership, exact search and the unresolved transport ordering.

I fixed a Windows ZIP member-path issue and normalized CRLF/LF configuration fingerprints after clean-extraction checks. The new follow-up archive preserved **424 historical evidence members byte for byte**. A clean Windows extraction verified **558 indexed members** and reproduced **13 follow-up tables and three figures** byte for byte. All **52 tests** passed at this milestone. [Follow-up report](FOLLOWUP_REVIEW.md) · [Verified follow-up archive](artifacts/course-handoff/Lossy_Universe_Followup_Submission.zip) · [Follow-up verification receipt](artifacts/course-handoff/Lossy_Universe_Followup_Submission.zip.verification.json)

### Matched GZD-5 MSP delivery benchmark

The historical systems tests used kNN, so I locked another comparison for the actual MSP path. I used the same 400 GZD-5 cutouts, three Intel Arc fits, 32-image batches, and one request per pass over 100 Mbps and 30 ms RTT paced loopback. Both codecs encoded on request and delivered a full serial response. The receiver ranked logits by MSP. The primary clock ran from request start to the ranked queue. Connection setup, model setup and audit-only payload hashing had their own scope. I recorded one startup pair and four balanced measured pairs per seed. The locked practical rule required a median paired gain of at least 0.50 s and a JPEG win in at least nine of 12 measured pairs.

| Measured median or resource | PNG | JPEG 95 |
| --- | ---: | ---: |
| Whole request through ranking | 16.853 s | 5.577 s |
| Sender read, encode and frame assembly | 8.170 s | 0.815 s |
| Paced writes | 4.614 s | 1.642 s |
| Receiver decode | 1.942 s | 0.991 s |
| Preprocessing, inference and logits transfer | 2.115 s | 2.112 s |
| Application bytes, including request and framing | 57,646,833 | 20,522,021 |
| Peak allocated XPU tensor memory | 294.09 MB | 294.09 MB |

JPEG 95 was faster in **12 of 12** pairs, with a median gain of **11.32 s** and observed range of **11.08–11.63 s**. Sender read and encode was the largest measured contrast. Stage timings overlap and their medians should be read individually. The paced wire simulation and lifetime process RSS of 1.61 GB describe this workstation. The earlier GZD-8 refetch comparison answers a different delivery question.

The run rechecked PNG pixel parity on 400 objects. The independent verifier matched all **12,000 MSP scores and 30 ordered queues**, including six startup passes, and checked JPEG digests against the prior prospective archive. I packaged the report, configuration, raw timing and proof in a compact supplement. A clean extraction reproduced the proof byte for byte, and all **54 tests** passed at this milestone. [MSP systems report](MSP_SYSTEMS_REPORT.md) · [Verified systems supplement](artifacts/course-handoff/Lossy_Universe_MSP_Systems_Supplement.zip)

### Fresh GZD-8 replication

I audited whether another 400-object pool was possible. GZD-5 had only **124 untouched eligible objects**. The **3,198 unused GZD-8 core candidates** lacked four familiar strata. I checked the public Cosmic Dawn vote schema and catalogue as a fallback. It used different imaging and produced only two uniquely mapped, low-problem loose unbarred spirals under the transferred vote rules. The closer source was the companion GZD-8 extended volunteer file. Its 50,438 rows included **920 unflagged** rows and **138** that uniquely matched the existing vote masks. This recovered candidate supply in all four depleted familiar strata. [GZD-8 volunteer release](https://zenodo.org/records/8360385) · [Cosmic Dawn release paper](https://arxiv.org/abs/2509.22311) · [Replication protocol](configs/extensions/gzd8-fresh-replication.yaml)

I screened the new candidates at one arcsecond against 17,675 Galaxy10 objects, 2,578 prior GZD-8 records, 732 amended GZD-5 decisions and the prior DR8 probe. Qualification also checked prior source and pixel hashes. I retained the DR8 recipe, ten objects in each withheld class, 50 review slots and the same detector and decision gates. The predeclared one-object familiar minimum accommodated sparse metadata. Reallocation was limited to qualification exhaustion. Of **441 terminal decisions**, 41 strong CCD-edge rejections left **400 selected objects** across all ten morphologies, including three in the smallest familiar stratum. The frozen sample contained 364 core and 36 extended records. All 400 PNG pixel controls passed.

| Original-image score at 50 slots | Hits in seeds 17, 43 and 101 | Mean precision | Mean Recall@50 |
| --- | --- | ---: | ---: |
| Uniform review expectation | 2.50 expected per queue | 5.00% | 12.50% |
| Shape kNN | 1, 1, 1 | 2.00% | 5.00% |
| Pooled CNN kNN | 7, 9, 9 | 16.67% | 41.67% |
| MSP | 6, 7, 7 | 13.33% | 33.33% |

MSP gained **5.67 hits** over shape with a one-sided 95% lower bound of **3.00 hits**. Its disturbed hits were **3, 3, 3** and its merging hits were **3, 4, 4**. None of its seeds reached the eight-hit floor, so the locked JPEG branch produced **zero compressed score partitions**. Pooled kNN was a comparator. Its observed yield supplies a descriptive comparison. The fresh cohort had a different familiar mix and **65** images with the historical size flag versus 18 on GZD-5. The comparison leaves the contributions of those differences unresolved.

I packaged the image journal, frozen custody, score commits, original verdict and closed-policy receipt. A clean extraction verified **133 indexed members** and reproduced **nine original queues, 4,000 paired draws, 441 terminal decisions**, and the branch decision. The final test suite passed **55 tests**. [Replication report](GZD8_REPLICATION_REPORT.md) · [Verified replication archive](artifacts/course-handoff/Lossy_Universe_GZD8_Replication.zip)

## Final files and fingerprints

| Verified package | Source revision | SHA-256 sidecar |
| --- | --- | --- |
| [Original final submission](artifacts/course-handoff/Lossy_Universe_Final_Submission.zip) | `2183bda` | [Checksum](artifacts/course-handoff/Lossy_Universe_Final_Submission.zip.sha256) |
| [Follow-up submission](artifacts/course-handoff/Lossy_Universe_Followup_Submission.zip) | `8ed7dd8` | [Checksum](artifacts/course-handoff/Lossy_Universe_Followup_Submission.zip.sha256) |
| [MSP systems supplement](artifacts/course-handoff/Lossy_Universe_MSP_Systems_Supplement.zip) | `b54e2a2` | [Checksum](artifacts/course-handoff/Lossy_Universe_MSP_Systems_Supplement.zip.sha256) |
| [Fresh GZD-8 replication](artifacts/course-handoff/Lossy_Universe_GZD8_Replication.zip) | `6c655e9` | [Checksum](artifacts/course-handoff/Lossy_Universe_GZD8_Replication.zip.sha256) |

The ZIPs are separately indexed snapshots. Each results report describes what clean extraction can verify from saved files and what a full run uses from the original workspace. The matched MSP proof verifies against the follow-up submission, and the replication archive includes its own score replay. [Execution and replay instructions](README.md)

## Complete Conventional Commit history

The 72 commits below cover the implementation, research and submission work through `6c655e9`. The final consolidation of this Markdown follows that snapshot.

```text
eb21703 docs: record the Lossy Universe implementation plan
b01d055 feat: implement the paired Galaxy10 compression benchmark
bb4afa7 feat(training): resume from atomic epoch checkpoints
c4e3d37 fix(artifacts): retry transient Windows publish locks
72751ca perf(training): add a tuned CPU profile and improve forecasts
5f62e84 feat(runtime): support deterministic Intel XPU training
f44641c feat(training): support bounded epoch runs
b6457af feat(evaluation): validate paired embedding movement
781ccc9 feat(benchmark): record per-pass accelerator memory
5914c19 feat(report): replay frozen primary recall contrasts
79a3d1a docs: publish frozen benchmark handoff
011cb8c docs: correct the tenth-neighbour scoring definition
2e36f40 feat(benchmark): compare Intel AI Boost and Arc inference
28b99b9 feat(analysis): replay JPEG score changes by candidate group
1dc1958 feat(report): link atlas figures to packaged source tables
d541ee4 fix(replay): normalize script provenance across line endings
5fcc504 feat(repro): verify complete frozen score pairs
13f56e1 perf(search): benchmark exact partial neighbour selection
cee7cc6 feat(data): audit fresh holdout candidates
5b09473 feat(data): prepare an external volunteer-labelled holdout
fee8983 feat(data): acquire and qualify external DR8 cutouts
121dcf6 feat(eval): predeclare independent detector transfer comparison
878ded4 test(eval): verify external recall contrasts and success gate
de56b4b feat(report): publish independent GZD-8 transfer evidence
5fc6dd2 feat(eval): declare external JPEG rates and preview policies
371b025 feat(eval): replay byte-matched lossless refetch policies
3e84a2e feat(benchmark): measure and archive preview refetch costs
4e0d894 feat(benchmark): measure preview policies over paced TCP
2f7ad8b feat(report): archive controlled TCP preview measurements
fae431d feat(benchmark): compare batched streaming and serial preview transfer
e1606e4 feat(report): archive matched streaming preview evidence
3860b4e feat(eval): build JPEG-matched familiar reference banks
7ccedfb feat(eval): measure JPEG bank recovery and alarm calibration
a655eb8 feat(report): archive JPEG-matched reference bank results
fad4111 docs: summarize completed Lossy Universe work
2024187 docs: revise Lossy Universe plan after critical review
438d055 feat(data): audit frozen GZD-8 cohort provenance
d44df6a feat(eval): rebuild frozen queues and paired uncertainty
3d7862b feat(report): publish source-indexed revised course evidence
16d0537 fix(report): serialize course evidence metadata
210c2e8 feat(eval): complete the bank calibration matrix
04fe217 feat(report): archive complete alarm calibration evidence
dc57e97 feat(eval): set up a held-out detector utility rehearsal
4b64e4e feat(eval): compare proxy detector utility and cohort capacity
4d0a9e7 feat(report): archive detector utility rehearsal results
c1bb4b0 test(search): verify exact search with an independent oracle
1f699e7 feat(eval): preregister a fresh GZD-5 utility test
9e6b153 feat(eval): score and enforce the locked prospective utility gate
9ea852b feat(benchmark): capture auditable online refetch traces
9204384 fix(data): initialize prospective acquisition workers correctly
f27f528 feat(repro): archive and independently recount final study evidence
693a6ec fix(eval): amend cohort capacity before prospective scoring
e0f79b8 test(data): reject changed cutouts during qualification reuse
00e6800 docs: record the image-only amendment and search measurements
1de1840 feat(eval): resolve the preregistered JPEG policy branch
16a6074 docs: record the passing prospective original-image gate
ddec3b7 feat(repro): retain payload and score evidence for JPEG 95
2183bda docs: close the research with prospective and timing results
e942f77 docs: compile the complete Lossy Universe work log
265b2a9 feat(repro): replay and package the follow-up evidence
96df8bb docs: address the follow-up review and scope the submission claims
59fa41d fix(repro): use portable follow-up archive member paths
8ed7dd8 fix(repro): normalize follow-up configuration fingerprints
6a16411 docs(plan): lock the GZD-5 MSP transport comparison
cceb410 feat(benchmark): measure the frozen MSP delivery workflow
4f35a81 feat(repro): independently verify and package MSP timing evidence
b54e2a2 docs: report the matched GZD-5 MSP delivery results
391e5a3 docs(plan): lock a fresh GZD-8 replication protocol
25effd2 feat(eval): screen and qualify a fresh GZD-8 replication cohort
269a2ac fix(repro): resolve the replication study root before receipt checks
a3e6da9 feat(repro): audit and package the independent replication decision
6c655e9 docs: close the GZD-8 replication at the locked utility gate
```
