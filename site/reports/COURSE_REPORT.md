# Galaxy10 image compression and review queue performance

On the prospective GZD-5 workload of 400 candidates, 20 withheld and 50 reviews, JPEG 95 retained all 31 withheld hit occurrences across the three MSP queues and saved 64.42% of PNG payload. The follow-up reader guide traces those identities and distinguishes this experiment from the historical Galaxy10, GZD-8, kNN and loopback workloads below. [Follow-up submission guide](FOLLOWUP_REVIEW.md)

The final extensions tested the same GZD-5 workflow on a paced workstation link and tested original-image MSP utility on fresh GZD-8 objects. JPEG 95 led PNG by 11.32 s at the median within pair on the GZD-5 timing workload. The fresh GZD-8 MSP queues found 6, 7 and 7 of 20 withheld galaxies, versus an eight-hit operating floor. The preregistered stop closed JPEG scoring on that cohort. [Matched MSP systems report](MSP_SYSTEMS_REPORT.md) · [Fresh GZD-8 replication](GZD8_REPLICATION_REPORT.md)

On Galaxy10, the original pooled detector averaged **4.67 withheld galaxies per 50 reviews**, versus **2.49** expected from uniform review. Only one of three fitted seeds exceeded the frozen random reference range. On the separately assembled GZD-8 cohort, JPEG 15 reduced mean Recall@50 from **5.75% to 1.15%** while saving **97.47%** of PNG payload. On a prospective 400-object GZD-5 cohort, maximum-softmax unfamiliarity passed the original-image utility gate and JPEG 95 passed the paired preservation gate with **64.42%** fewer image bytes than PNG. Prepared exact search more than halved the batch-1 whole-pass median with identical frozen results. The paired 100 Mbps transport run left the faster policy unresolved.

## Data and controlled comparison

The pinned Galaxy10 DECaLS release contains 17,675 audited, canonical 256 × 256 RGB cutouts. The audit found zero unresolved positional pairs within the configured 1 arcsecond review radius. The downloaded file matched the published MD5 `a920094d5e470e3705f4691c0d6dff54`. Its audited SHA-256 is `a75906f8e3eae0150e3c9de48c7dd74faae3a823130e0030d27d6866a8ffbed4`. These results apply to the release’s display RGB cutouts and morphology labels. [Galaxy10 DECaLS release](https://zenodo.org/records/10845026)

The CNN learned the eight familiar classes on original images. Disturbed and merging galaxies served as withheld classes. Each model ranked candidates by the Euclidean distance from their normalized embedding to the tenth nearest normalized embedding in its fixed familiar training bank. The three fits used seeds 17, 43 and 101 on Intel Arc through PyTorch XPU. The selected epochs were 39, 29 and 32, with familiar validation macro F1 of 79.79%, 74.03% and 78.97%, respectively. Holding each fitted model and bank fixed made the encoding the only input change within each seed and object.

The validation-only size sweep selected three JPEG qualities, 95, 55 and 15, with fixed 4:4:4 chroma sampling. The experiment scored the same 2,457-object union for each encoding and seed. Original RGB supplied the scientific baseline, while independently encoded and decoded PNG provided a lossless control. All 15 score partitions and 12 embedding movement checks passed. The PNG control matched pixels, queue ranks and alarm flags for all three seeds before withheld labels were used for evaluation.

## Retrieval and classification

The frozen primary pool contained 2,327 candidates, including 116 withheld objects, with a budget of 50 reviews. Recall divides the hits by 116, and precision divides them by 50. The exact hypergeometric central 95% random reference is **0 to 6** hits. The frozen screen requires exceeding that range, meaning at least seven hits here. A one-sided 5% test instead requires at least six hits. The exact tail probabilities are 0.0356 at six and 0.0107 at seven. The fixed budget caps recall at 43.10%.

| Pooled kNN condition | Mean payload (kB) | Savings vs. PNG | Hits for seeds 17, 43, 101 | Mean hits | Mean precision | Mean recall | Recall loss and paired 95% interval (pp) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Uniform review expectation | — | — | — | 2.49 | 4.98% | 2.15% | — |
| Original RGB | 196.6 | — | 3, 3, 8 | 4.67 | 9.33% | 4.02% | — |
| PNG | 143.9 | — | 3, 3, 8 | 4.67 | 9.33% | 4.02% | 0.00 |
| JPEG 95 | 56.2 | 61.0% | 3, 3, 8 | 4.67 | 9.33% | 4.02% | 0.00 (−0.86 to 0.57) |
| JPEG 55 | 13.6 | 90.6% | 3, 3, 4 | 3.33 | 6.67% | 2.87% | 1.15 (−0.57 to 2.87) |
| JPEG 15 | 4.0 | 97.2% | 5, 3, 2 | 3.33 | 6.67% | 2.87% | 1.15 (−2.01 to 4.02) |

Positive loss means original recall exceeded encoded recall. Each interval uses 2,000 paired, class-stratified object resamples and a fresh top-50 cutoff in each draw. They are pointwise intervals conditional on these objects, class counts and fitted seeds. Payload size uses decimal kB and actual encoded bytes, with raw RGB counted as three bytes per pixel.

H1 specified a loss of at least five percentage points at JPEG 15. The estimated loss was 1.15 points and the interval’s upper endpoint was 4.02 points, below the historical margin. Five points represent 5.8 withheld objects, more than the baseline averaged in one queue. Losing every baseline hit would be a 4.02-point loss at the point-estimate level. The original queue averaged 45.33 familiar slots and missed its usefulness screen. At JPEG 15 seed 101 went from eight hits to two, while seed 17 gained two. Omitting seed 101 in a sensitivity check changes the mean loss to −0.86 points. The primary estimate retains all three seeds.

H2 asks whether the absolute seed-mean recall change exceeds the absolute seed-mean familiar macro F1 change at any tested setting. Original familiar macro F1 was **74.59%**. It was **74.55%**, **73.03%** and **62.33%** for JPEG 95, 55 and 15. Both scorers use the same CNN predictions for macro F1. Pooled kNN and maximum-softmax probability (MSP) original recall were 4.02% and 6.03%, respectively.

| Scorer | Encoding | Recall loss and paired 95% interval (pp) | Macro F1 loss (pp) | H2 statistic and paired 95% interval (pp) |
| --- | --- | ---: | ---: | ---: |
| Pooled kNN | JPEG 95 | 0.00 (−0.86 to 0.57) | 0.05 | −0.05 (−0.40 to 0.77) |
| Pooled kNN | JPEG 55 | 1.15 (−0.57 to 2.87) | 1.56 | −0.41 (−2.02 to 1.51) |
| Pooled kNN | JPEG 15 | 1.15 (−2.01 to 4.02) | 12.26 | −11.11 (−13.31 to −7.76) |
| MSP | JPEG 95 | −0.29 (−1.15 to 0.57) | 0.05 | 0.24 (−0.34 to 1.06) |
| MSP | JPEG 55 | −0.57 (−3.45 to 2.30) | 1.56 | −0.99 (−2.09 to 2.28) |
| MSP | JPEG 15 | 1.72 (−1.72 to 5.75) | 12.26 | −10.54 (−13.05 to −6.09) |

The pointwise kNN intervals at JPEG 95 and 55 include zero. The JPEG 15 interval is negative, reflecting a larger macro F1 change at that rate. The across-rate evidence is descriptive, and the MSP intervals extend the saved-score audit. The export includes all 306 study, pool, scorer, condition and budget queue rows, exact tails and population counts, turnover IDs, and the draw-level contrasts and cutoff sensitivities. [Evidence and replay guide](DEMO.md)

### Exploratory JPEG 15 queue replay

On the same primary pool, four queues used original scores, JPEG 15 scores for familiar candidates only, JPEG 15 scores for withheld candidates only, or JPEG 15 scores for both. Each queue ranked all 2,327 objects again at the same budget of 50.

| Fitting seed | Original | Familiar JPEG scores | Withheld JPEG scores | Both JPEG scores |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 3 | 3 | 5 | 5 |
| 43 | 3 | 0 | 9 | 3 |
| 101 | 8 | 1 | 9 | 2 |

The familiar-score substitution lowered mean recall by 2.87 percentage points, with a paired 95% interval from −4.89 to −0.86. The withheld-score substitution raised it by 2.59 points, with an interval from −0.57 to 5.17. The interaction was −0.86 points, with an interval from −2.87 to 1.72. Together the three terms give a change of −1.15 points, matching the frozen result with the sign expressed as gain. Seed 43 kept the same withheld hit count even though all three original withheld hits were replaced and only five of the 50 candidates stayed in its queue.

These substitutions use evaluation labels to diagnose rank competition on an already inspected pool. Each interval uses the same 2,000 paired class-stratified draws as the frozen comparison. The result describes how scores competed on these queues and cannot give a deployed detector access to candidate labels.

## Independent GZD-8 transfer study

The external study used a separately frozen pool of 2,327 GZD-8 galaxies, including 58 disturbed and 58 merging objects. The label rules used vote fractions and counts from the pinned GZD-8 volunteer core catalogue (Zenodo record 8360385). The one-arcsecond metadata screen excluded positions matching the Galaxy10 release and neighbouring catalogue objects. The 20 pilot objects were excluded by identity. The reconciled ledger identifies the fields, label rules, image dispositions and per-class counts. [External study methods](README.md#qualify-and-freeze-external-images)

The input was a DR8 `grz` JPEG preview sampled at 0.262 arcsec per pixel. Qualification kept nonuniform small sources and used center crop or bicubic resize to produce 256 × 256 model inputs. The historical size flag measures more than 3,000 foreground pixels on a smoothed, thresholded native display image. Only 524 of the final cutouts (22.5%) met it. Size and display brightness diagnostics use the existing full queues and retain subgroup denominators. Label selection, source-size mix and image sampling can all affect transfer, and the two populations share related survey provenance.

| Class group | Eligible before pilot exclusion | Initially planned | Recorded image decisions | Qualified | Frozen | Above historical size in frozen pool |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 5,115 | 2,211 | 2,435 | 2,212 | 2,211 | 495 |
| Disturbed | 237 | 58 | 59 | 58 | 58 | 17 |
| Merging | 424 | 58 | 64 | 58 | 58 | 12 |

The ledger records 2,558 terminal image decisions and 230 rejections, all for strong CCD edges. The acquisition database tracks completed dispositions and omits transient retries. One qualified familiar image remained outside the frozen quotas. The archive includes the ten-class ledger with the selected and reserve IDs and JPEG and pixel digests. [Course archive evidence guide](DEMO.md#verify-and-inspect-the-archive)

Both scorers used the same three Galaxy10 CNNs. The candidate used the smallest class-specific tenth-neighbour distance after scaling each class’s distance by its 95th percentile on familiar Galaxy10 validation. An independent recount verified every top-50 identity and hit count in the 12 external queues.

| Detector | Original hits by seed | JPEG 15 hits by seed | Original Recall@50 | JPEG 15 Recall@50 | JPEG loss in percentage points | Paired 95% interval for loss |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Pooled kNN | 7, 5, 8 | 0, 2, 2 | 5.75% | 1.15% | 4.60 | 1.44 to 7.76 |
| Class-normalized kNN | 7, 5, 9 | 0, 2, 1 | 6.03% | 0.86% | 5.17 | 2.30 to 8.33 |

On original images, the class-normalized candidate gained 0.29 percentage points over pooled kNN, with a paired 95% interval from −1.44 to 2.30. Both methods exceeded the chance threshold of six hits in two of three original-image seeds. The candidate failed the prespecified improvement gate because the gain interval spanned zero.

JPEG 15 reduced payload bytes by 97.47% versus PNG and reduced recall for both methods. Both loss intervals span five points. All six compressed queues fell below the chance threshold and retrieved only merging objects among their withheld hits. At the original familiar-validation thresholds, the pooled familiar alarm rate rose from 20.59% to 59.58% on the external pool. All 2,327 PNG pixel controls passed.

### Exploratory JPEG-matched reference banks

To measure how much reference-bank mismatch contributed to JPEG 15 retrieval loss, we re-embedded the same 10,318 familiar training objects after applying the same JPEG 15 recipe as the queries. The original CNN weights, reference IDs, pooled tenth-neighbour score, compressed queries and 50-review budget stayed fixed. The original-RGB queries with the original bank provide a reference for any remaining loss. We also recalibrated each bank on the same 2,212 JPEG 15 familiar validation objects to separate changes in alarms from changes in queue ranking.

| Pool | RGB with original bank | JPEG 15 with original bank | JPEG 15 with matched bank | Matching gain with paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| Galaxy10 primary | 4.02% | 2.87% | 4.31% | +1.44 (−0.86 to +4.31) |
| GZD-8 external | 5.75% | 1.15% | 2.59% | +1.44 (−0.86 to +3.45) |

The matched Galaxy10 queues retrieved 2, 6 and 7 withheld objects in seed order, and the matched GZD-8 queues retrieved 1, 4 and 4. The matched external queues contained 0, 1 and 2 disturbed hits in seed order. Their unmatched JPEG counterparts contained none. No matched external queue exceeded the six-hit random-review threshold. The external point estimate still trailed the RGB result by 3.16 points, with a paired 95% interval from 0.00 to 6.61 points. Both matching-gain intervals include zero. The 2,000 class-stratified draws pair the comparisons within each pool and condition on the three seeds and previously evaluated objects.

An independent recount reproduced all 18 queue hit counts and the paired intervals from the archived object scores. [Matched-bank reproduction](README.md#match-the-reference-bank-to-jpeg-15)

#### Complete alarm calibration matrix

We fit both banks on the same 2,212 familiar validation objects under both encodings, then applied the four cutoffs to the fixed JPEG 15 query scores. Each of the 12 seed-specific cutoffs flagged 110 validation objects (4.97%) using the strict greater-than rule. The archive contains each cutoff and its validation scores, plus the per-seed alarm counts for both pools.

| Reference bank | Validation encoding | Galaxy10 familiar alarm rate | Galaxy10 withheld alarm rate | GZD-8 familiar alarm rate | GZD-8 withheld alarm rate | GZD-8 alerts per seed | GZD-8 alert precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Original RGB | 9.94% | 15.23% | 59.58% | 59.77% | 1,386.67 | 5.03% |
| Original | JPEG 15 | 5.01% | 6.03% | 48.98% | 49.43% | 1,140.33 | 5.06% |
| JPEG 15 | Original RGB | 0.17% | 0.00% | 2.64% | 2.01% | 60.67 | 2.96% |
| JPEG 15 | JPEG 15 | 6.11% | 16.67% | 27.17% | 35.63% | 642.00 | 6.37% |

Rates, alert counts and precision are means across the fitted seeds. With the JPEG bank, fitting on original RGB gave the lowest alert volume and recovered only 2.33 of 116 GZD-8 withheld objects on average. The JPEG validation fit raised detection to 41.33 withheld objects and produced 600.67 familiar alerts. Even the lowest mean external volume exceeded the 50-slot review budget. These results are retrospective, and changing a cutoff leaves the fixed-budget ranking unchanged.

Applying the same numerical cutoff from the original bank and original validation directly to the JPEG bank was an additional score-shift diagnostic. It gave 385.67 mean GZD-8 alerts, including 24.67 withheld objects. The cross-bank diagnostic and each of the three previously fitted cells reproduced all 24 archived pool-by-seed alarm comparisons. [Calibration reproduction](README.md#audit-all-four-bank-and-threshold-fits)

### Exploratory rate and lossless-refetch results

The same pool was scored at JPEG 95 and 55 after the JPEG 15 comparison. JPEG 95 retained every withheld object in the original pooled-kNN top-50 queues for all three seeds, using 34.99% of the PNG payload. JPEG 55 alone used 8.19% of the PNG payload. Its pooled-kNN loss interval stayed below five points, and none of the three JPEG 55 queues cleared the six-hit chance threshold.

| Pooled-kNN policy | Recall@50 | Payload fraction of PNG for all | Recall loss with paired 95% interval (pp) |
| --- | ---: | ---: | ---: |
| PNG for all | 5.75% | 100.00% | Reference |
| JPEG 95 for all | 5.75% | 34.99% | 0.00 (−0.29 to 1.15) |
| JPEG 55 for all | 4.02% | 8.19% | 1.72 (−0.57 to 4.31) |
| JPEG 55, then fetch 200 PNGs | 5.46% | 16.56% | 0.29 (−1.44 to 1.72) |
| JPEG 15 for all | 1.15% | 2.53% | 4.60 (1.44 to 7.76) |

The worked two-pass policy restored a majority of seeds above the chance threshold. It gained 1.44 points over JPEG 55 alone, with a paired interval from −0.86 to 4.02. Random selection at the same PNG byte caps averaged 3.74% recall. With JPEG 15 previews and 400 fetches, pooled-kNN recall reached only 2.30%, since the second pass can rerank only objects that entered the shortlist. The archive includes the exploratory chart and per-seed source tables.

On a separate 256-cutout timing sample, the seed 17 Arc pipeline took a median 1.39 s with JPEG 55 alone, 1.55 s with JPEG 95, 1.76 s with JPEG 55 followed by 22 PNG fetches, and 4.49 s with PNG for all. Each total includes source reads, actual encoding and decoding, inference and ranking. The 22 fetches and six review slots approximate the full-pool fractions. Network transfer and request latency are outside these measurements.

### Controlled TCP transfer

The same sample also ran over a persistent IPv4 loopback TCP connection with paced application bytes and a configured RTT. Each pass encodes and sends a complete response before the receiver decodes and scores it. A refetch issues a second request after preview ranking. The median times are from three measured passes per link and policy, after one warmup.

| Link setting | PNG for all | JPEG 95 | JPEG 55 | JPEG 55 + PNG refetch |
| --- | ---: | ---: | ---: | ---: |
| 25 Mbps, 30 ms RTT | 17.81 s | 6.29 s | 2.96 s | 4.46 s |
| 100 Mbps, 30 ms RTT | 9.19 s | 3.20 s | 2.16 s | 2.95 s |
| 1,000 Mbps, 30 ms RTT | 6.48 s | 2.24 s | 1.99 s | 2.51 s |
| 1,000 Mbps, 150 ms RTT | 6.65 s | 2.41 s | 2.12 s | 2.71 s |

Refetch was faster than JPEG 95 at 25 and 100 Mbps and slower at 1,000 Mbps. It sent 6.10 MB of application data versus 12.77 MB for JPEG 95 on this sample. One-request policies added 9,219 application bytes for IDs and framing. Refetch added 10,014. Every pass matched the earlier local queue and encoded-image byte count.

Observed medians exceeded the additive prediction from local time, configured RTT and application bytes by 0.51 to 1.78 s. The local benchmark interleaves codec and scoring work by batch. The TCP benchmark groups sender encoding and receiver decoding and scoring into separate phases. The difference therefore measures the cost of the whole execution path and cannot isolate socket overhead. The experiment uses one host and excludes connection setup and TCP/IP headers. [Transport method](README.md#measure-preview-policies-over-a-controlled-tcp-link)

### Matched streaming follow-up

The sender prepared the next batch while sending the current one. The receiver read ahead by one batch while scoring the current batch. Both modes used the same 256 cutouts, seed 17, 22 refetches and four paced TCP settings. The run interleaved both modes and policies, with one warmup and three measured passes per setting. All 48 measured passes matched the historical final queue, request count and application bytes.

| Link setting | JPEG 95 serial | JPEG 95 streamed | Refetch serial | Refetch streamed |
| --- | ---: | ---: | ---: | ---: |
| 25 Mbps, 30 ms RTT | 6.60 s | 4.46 s | 4.89 s | 3.90 s |
| 100 Mbps, 30 ms RTT | 3.61 s | 2.51 s | 3.43 s | 3.17 s |
| 1,000 Mbps, 30 ms RTT | 2.67 s | 2.37 s | 2.95 s | 2.88 s |
| 1,000 Mbps, 150 ms RTT | 2.83 s | 2.55 s | 3.17 s | 3.13 s |

Streaming reduced JPEG 95 median latency by 10% to 32%. At 100 Mbps, refetch was faster with buffering and JPEG 95 was faster with streaming. At 25 Mbps the streamed refetch retained its latency advantage. The refetch improvement at gigabit rates was small relative to run-to-run variation. For example, the serial refetch runs at 1,000 Mbps and 30 ms RTT ranged from 1.55 s to 2.97 s. The fastest pass sped up both sender read and encode and receiver decode and scoring while the paced write time stayed similar. All passes are retained in the receipt. [Streaming benchmark method](README.md#stream-the-two-shortlisted-transport-policies)

### Paired online request traces at 100 Mbps

We repeated the 100 Mbps, 30 ms comparison on the same 256 GZD-8 cutouts with the seed 17 scorer, 22 lossless refetches and six review slots. Eight rotated pairs per mode limit run-order imbalance. The four startup passes are reported separately and the operating system file cache was unmanaged. Each pass used a new loopback connection. The timed window excludes connection setup and TCP/IP headers.

| Mode | JPEG 95 median | Refetch median | Median paired difference | Range of paired differences |
| --- | ---: | ---: | ---: | ---: |
| Serial | 7.05 s | 6.82 s | +0.35 s | −1.50 to +3.99 s |
| Streamed | 7.05 s | 6.74 s | −0.15 s | −4.10 to +2.00 s |

Paired differences subtract the refetch time from the JPEG 95 time within each repeat. Refetch was faster in five of eight serial pairs and four of eight streamed pairs. The signs of the paired medians follow the earlier crossover, while the standalone streamed medians favour refetch and individual pairs favour each policy. The observed spread leaves the latency ordering unresolved at this link setting.

All 32 measured passes and four startup passes matched the archived final queues, request counts and byte totals. JPEG 95 used 12,771,475 application bytes in one request. Refetch used 6,103,923 across two. The trace replay sorts first-pass scores to recover every requested PNG ID and verifies that the second request started after shortlist ranking completed. Stage work can overlap, so the whole-pass timer supplies the latency comparison. This is a single-host application-paced workload. [Trace benchmark and replay](README.md#verify-the-final-research-evidence)

## Original-image development rehearsal

We withheld loose unbarred spirals from a separate development fit. These are a familiar Galaxy10 class in the frozen benchmark and serve as a proxy for unfamiliarity here. The three compact CNNs trained on the same capped seven-class sample and used disjoint validation objects for checkpoint selection. The shape and size baselines used those same training IDs. The candidates came from the other validation half and the withheld proxy class. This kept the sealed Galaxy10 and GZD-8 scoring objects outside the development comparison. [Rehearsal and reproduction](README.md#rehearse-original-image-detector-utility)

The shape score uses the tenth-neighbour distance over standardized concentration and 180° asymmetry. Concentration is `5 log10(r80 / r20)` within a centered circular aperture of radius 0.375 image widths. Asymmetry is the sum of absolute differences under 180° rotation divided by twice the aperture flux. We used display luminance, subtracted the median in the 0.39–0.47-width annulus, and clipped negative residuals to zero. The size control uses the log of one plus the aperture pixel count above three annulus MAD-based noise scales or one display step, whichever is greater. Images with zero measurable aperture flux leave all method arms before fitting or scoring.

Each Arc fit used 1,120 training and 625 checkpoint-selection images under the same six-epoch cap. The selected familiar-validation macro F1 values were 27.86%, 31.97%, and 36.19% in seed order. All 1,302 query images passed the exact PNG pixel control. The 5% pool retained every familiar candidate and sampled 48 of the 390 proxy positives, so it shares objects with the full rehearsal.

| Method | Full rehearsal hits by seed | 5% pool hits by seed | 5% pool mean hits | 5% pool gain over shape, paired 95% interval in hits |
| --- | --- | --- | ---: | ---: |
| Uniform-review expectation | 14.98 expected | 2.50 expected | 2.50 | — |
| Pooled kNN | 9, 16, 13 | 4, 6, 3 | 4.33 | +3.33 (−0.33 to 6.33) |
| MSP | 10, 19, 19 | 2, 6, 6 | 4.67 | +3.67 (0.00 to 6.67) |
| Shape kNN | 10 each | 1 each | 1.00 | Reference |
| Size-only kNN | 7 each | 0 each | 0.00 | −1.00 (−3.00 to 0.00) |

At 50 reviews, every observed queue was at or below the upper endpoint of its central random reference range, 21 hits for the full pool or six for the 5% pool. Both paired intervals for CNN gain over the shape score include zero. At 100 reviews on the 5% pool, seed 43 exceeded the nine-hit upper endpoint with both CNN scores. The 25-, 50- and 100-review results are archived with all ranked identities. The comparison measures one proxy morphology and a capped training recipe. The paired intervals condition on the fitted models and pool composition.

The prospective capacity check used the prior GZD-8 cohort ledger. It found 3,198 eligible catalogue rows outside the recorded image decisions, pilot exclusions and frozen cohort. Barred spirals, tight and loose unbarred spirals, and edge-on galaxies without bulges all had zero remaining rows. This upper bound before new image checks led to the separate GZD-5 study below.

## Prospective GZD-5 original-image utility

The distinct GZD-5 volunteer release offered all ten strata. The first plan targeted 520 objects and stopped at 180 terminal image decisions. The CCD-edge screen rejected 38 of 121 inspected round-smooth candidates, leaving at most 106 possible passes against a quota of 108. We registered an image-only amendment before scoring any queries. It retained 5% withheld prevalence, ten disturbed and ten merging objects, and 50 review slots in a 400-object pool. Familiar quotas may move only when qualification rules out filling a stratum, with a minimum of four objects per familiar class. A 50-slot queue now covers 12.50% of the pool, compared with 2.15% in the larger frozen studies. The conclusion is specific to this changed campaign, mixture and workload. [GZD-5 volunteer release](https://zenodo.org/records/4573248) · [Original design](configs/extensions/r5-prospective-gzd5.yaml) · [Image-only amendment](configs/extensions/r5-prospective-gzd5-amended.yaml)

The primary score is MSP from the three frozen Galaxy10 CNNs. Pooled kNN and the shape score are comparators. Usefulness requires at least eight withheld hits in two of three seeds and a one-sided 95% paired lower bound above zero for the seed-mean advantage over shape. The fixed floor represents more than one additional withheld hit per ten slots above the uniform 2.5-hit expectation. The study predeclared one JPEG 95 comparison with a one-hit loss ceiling conditional on the original-image gate. [Acquisition and scoring procedure](README.md#run-the-fresh-gzd-5-original-image-test)

The final ledger contains 732 terminal image decisions, including 326 CCD-edge rejections. Of 406 passing objects, 400 filled the fixed totals and six remained outside the pool. Eighteen of the 400 passed the historical size flag, compared with 524 of 2,327 in the earlier GZD-8 cohort. Shape features were measurable for 10,317 of 10,318 familiar training images and all 400 queries. All candidate PNG controls reproduced the exact pixels. The prevalence match leaves differences in apparent size, image qualification and familiar composition.

| Original-image score | Hits at seeds 17, 43, 101 | Mean hits per 50 | Mean precision |
| --- | --- | ---: | ---: |
| Uniform-review expectation | — | 2.50 | 5.00% |
| Shape kNN | 4, 4, 4 | 4.00 | 8.00% |
| Pooled CNN kNN | 9, 11, 7 | 9.00 | 18.00% |
| MSP | 11, 11, 9 | 10.33 | 20.67% |

MSP cleared the eight-hit floor in all three seeds. Its estimated gain over shape was 6.33 hits, with a one-sided 95% lower bound of 2.33 hits. The original-image gate passed and unlocked the sole JPEG 95 comparison. The paired draws condition on the 400 qualified objects' class counts and the three frozen fits. Each cohort retains its own estimates.

### Prospective JPEG 95 policy

On the same 400 candidates, PNG reproduced the original pixels and served as the lossless payload reference. The same frozen fits ranked the JPEG 95 decodes using MSP. Both encodings retrieved **11, 11 and 9** withheld galaxies at seeds 17, 43 and 101. They shared 49, 48 and 49 of the 50 queue members, respectively. The mean observed loss was zero hits, and the one-sided 95% paired upper bound was **0.33 hits**, below the locked one-hit ceiling. All three compressed queues cleared the eight-hit floor.

JPEG 95 used **20,507,618 bytes** across the cohort, compared with **57,632,430 bytes** for PNG, a **64.42%** saving. The evidence supports JPEG 95 for this 50-review workload at 5% withheld prevalence. One hit represents five recall percentage points with 20 withheld objects. The paired uncertainty conditions on the same qualified cohort composition and fitted models. The new study changes the candidate mix, review fraction and primary detector relative to the earlier studies, so it does not identify which change accounts for the stronger yield. [Scoring and verification](README.md#run-the-fresh-gzd-5-original-image-test)

## Local processing and modelled transfer

The benchmark used the same 256 primary-pool candidates and the seed 17 model for every encoding. It ran five measured passes after warmup on Intel Arc with four Torch CPU threads. The native RGB memory map avoided repeatedly inflating the release’s gzip chunks, which each spanned 553 images. Stored replay read equivalent per-item payload files from a warmed cache.

| Encoding | Immediate serial median (s) | Stored serial median (s) | Batched median (s) | Immediate serial at 10 Mbps (modelled s) |
| --- | ---: | ---: | ---: | ---: |
| Raw RGB | 15.05 | 14.31 | 2.67 | 55.32 |
| PNG | 21.48 | 16.07 | 9.24 | 50.90 |
| JPEG 55 | 16.28 | 15.25 | 2.98 | 19.03 |
| JPEG 15 | 16.53 | 14.54 | 3.05 | 17.33 |

Each local total covers the whole 256-object pass and queue build. The immediate profile includes encoding. The transfer column adds payload bits divided by the assumed link rate to the measured local median. It describes serial transfer at one link rate. Measured peak tensor allocation was approximately 9.6 MB in serial scoring and 294.1 MB in batched scoring, including the resident model. The 1.56 GB process RSS peak covers the benchmark process lifetime.

An exact-search follow-up prepared the bank once and partially selected the nearest candidates in each distance tile. It preserved every saved neighbour ID and distance across 36,855 scored embeddings. In five passes over 256 native RGB cutouts with the same Arc model, the median time from pixel reads through ranking fell from 10.45 s to 5.15 s for batch size 1 and from 2.75 s to 2.11 s for batch size 32. This workload isolates scoring from image encoding and transfer. [Exact-search benchmark instructions](README.md#exact-nearest-neighbour-search-pilot)

### Exact-search hardening

The independent global-sort oracle covers equal distances at the tenth-neighbour boundary, duplicates with separate IDs, near ties, tiles smaller than the requested neighbour count, and a prepared bank reused after the caller's input changes. In the full frozen replay, all 36,855 rows again matched saved distances, neighbour IDs, ranks and alarms exactly. The comparison below used five paired repeats on 256 original cutouts. The embedding-only path gave both algorithms identical archived inputs.

| Batch size | Full sort on saved embeddings | Prepared search on saved embeddings | Full-sort whole pass | Prepared-search whole pass |
| --- | ---: | ---: | ---: | ---: |
| 1 | 14.68 s | 2.43 s | 11.10 s | 5.11 s |
| 32 | 1.39 s | 0.46 s | 3.83 s | 2.56 s |

Preparation took 32.26 ms with 10.73 MB of resident prepared arrays. The traced peak during embedding-only scoring at batch 32 was 14.47 MB for the full sort and 2.77 MB of additional allocations for prepared search. Adding the resident prepared arrays puts its comparable observed allocation footprint near 13.50 MB. These traces cover Python and registered NumPy allocations and exclude native BLAS workspace. The embedding-only and end-to-end passes use separate timing windows. The archived frozen scorer serves as the reference for the separately identified follow-ups.

## Reproduction

Frozen study ID `78c3b67c1071f29f81bb114fa66f14a854eda3f31475f261461a78ce231852d0`. The study ran on Windows with CPython 3.11.15 and PyTorch 2.15.0+XPU at Git revision `5914c19`. The protocol pins the source fingerprint, selected recipes, pool and score inputs, exact checkpoints and reference banks. The project README gives the offline smoke workflow, full run commands and steps for finding the existing report and replaying cases. [Reproduction instructions](README.md)

Use the atlas for the achieved rate curves, paired intervals, rank movements and individual cutouts. Its `summary.json` records the primary rows, pool summaries and timing measurements. The evaluation artifact provides per-object ranks, subgroup and cutoff diagnostics, metrics at all review budgets and embedding checks in Parquet.

Atlas case 21 reproduced the JPEG 15 payload digest and the score of a seed 17 example that fell from rank 47 to 360. Its receipt verifies the displayed ranks and the three-seed recall contrast. A separate recount directly sorted the stored scores and matched every rank in the 15 primary-pool queues, including exact original and PNG queue parity.

A local rerun from the frozen checkpoint regenerated both seed 17 score partitions over all 2,457 union objects per encoding. The original and JPEG 15 score tables and embedding arrays matched their published files byte for byte. The primary top-50 queue again contained three and five withheld objects, respectively. The rerun used the verified original arrays and committed JPEG payloads. The course archive includes the full-pair verification receipt.

The final archive indexes packaged evidence by SHA-256 and ties each primary claim to a data file and selector. The timeline records the historical training, freeze, scoring and evaluation stage IDs, UTC times, runtime and output digests. A clean extraction can replay the historical queue, independently recalculate the prospective retrieval and compression decisions, and reconstruct the online PNG requests from the recorded scores. Compare scores under a separately declared numeric tolerance across runtime builds and check IDs, ranks and flags for exact semantic agreement. The byte-exact claim above is scoped to the pinned source and runtime. [Archive verification and offline replay](DEMO.md#verify-and-inspect-the-archive)
