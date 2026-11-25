# Galaxy10 image compression and review queue performance

JPEG quality 15 reduced the mean payload from 143.9 kB with PNG to 4.0 kB. On the primary Galaxy10 review queue, mean Recall@50 fell from 4.02% to 2.87%. The paired 95% interval for the loss was −2.01 to 4.02 percentage points, below the prespecified five-point threshold. The original detector exceeded the study’s random-review threshold for only one of three fitting seeds, so the result says little about how a stronger detector would tolerate compression.

## Data and controlled comparison

The pinned Galaxy10 DECaLS release contains 17,675 audited, canonical 256 × 256 RGB cutouts. The audit found zero unresolved positional pairs within the configured 1 arcsecond review radius. The downloaded file matched the published MD5 `a920094d5e470e3705f4691c0d6dff54`. Its audited SHA-256 is `a75906f8e3eae0150e3c9de48c7dd74faae3a823130e0030d27d6866a8ffbed4`. These results apply to the release’s display RGB cutouts and morphology labels. [Galaxy10 DECaLS release](https://zenodo.org/records/10845026)

The CNN learned the eight familiar classes on original images. Disturbed and merging galaxies served as withheld classes. Each model ranked candidates by the Euclidean distance from their normalized embedding to the tenth nearest normalized embedding in its fixed familiar training bank. The three fits used seeds 17, 43 and 101 on Intel Arc through PyTorch XPU. The selected epochs were 39, 29 and 32, with familiar validation macro F1 of 79.79%, 74.03% and 78.97%, respectively. Holding each fitted model and bank fixed made the encoding the only input change within each seed and object.

The validation-only size sweep selected three JPEG qualities, 95, 55 and 15, with fixed 4:4:4 chroma sampling. The experiment scored the same 2,457-object union for each encoding and seed. Original RGB supplied the scientific baseline, while independently encoded and decoded PNG provided a lossless control. All 15 score partitions and 12 embedding movement checks passed. The PNG control matched pixels, queue ranks and alarm flags for all three seeds before withheld labels were used for evaluation.

## Retrieval and classification

The primary pool contained 2,327 candidates, including 116 withheld objects, with a budget of 50 reviews. Recall@50 divides the withheld hits in those 50 reviews by 116. Random review expects 2.49 hits, equivalent to 2.15% recall, with a 97.5th percentile of six hits. The original detector surfaced 3, 3 and 8 withheld objects in seed order. Any detector can recover at most 50 of the 116 withheld objects at this budget, for a recall ceiling of 43.10%.

| Encoding | Mean payload (kB) | Savings vs. PNG | Hits for seeds 17, 43, 101 | Mean Recall@50 | Recall loss (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Original RGB | 196.6 | — | 3, 3, 8 | 4.02% | — | — |
| PNG | 143.9 | — | 3, 3, 8 | 4.02% | 0.00 | — |
| JPEG 95 | 56.2 | 61.0% | 3, 3, 8 | 4.02% | 0.00 | −0.86 to 0.57 |
| JPEG 55 | 13.6 | 90.6% | 3, 3, 4 | 2.87% | 1.15 | −0.57 to 2.87 |
| JPEG 15 | 4.0 | 97.2% | 5, 3, 2 | 2.87% | 1.15 | −2.01 to 4.02 |

Positive loss means original recall exceeded encoded recall. Each interval uses 2,000 paired, class-stratified object resamples and a fresh top-50 cutoff in each draw. They are pointwise intervals conditional on these objects, class counts and fitted seeds. Payload size uses decimal kB and actual encoded bytes, with raw RGB counted as three bytes per pixel.

H1 specified a loss of at least five percentage points at JPEG 15. Its estimated loss was 1.15 points and its interval’s upper endpoint was 4.02 points. The aggregate meets the stated tolerance for this pool. Seed 101 alone lost six hits, equivalent to 5.17 points, while seed 17 gained two. Alongside the weak baseline, this variation limits a preservation claim.

H2 asks whether the absolute seed-mean recall change exceeds the absolute seed-mean familiar macro F1 change. At JPEG 15 the familiar macro F1 fell by 12.26 points. The H2 statistic was −11.11 points, with a 95% interval from −13.31 to −7.76. The JPEG 95 and 55 intervals spanned zero. These are descriptive comparisons across rates.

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

The external study used a separately frozen pool of 2,327 GZD-8 galaxies, including 58 disturbed and 58 merging objects. The author-derived metadata screen excluded positions matching the Galaxy10 release and the 20 cutout pilot objects. Full image qualification reassigned some familiar quotas before scoring. The external design retained nonuniform small sources, and 524 of the final cutouts met the historical Galaxy10 size threshold. The catalogue and size distribution define a separate transfer population. [External study methods](README.md#qualify-and-freeze-external-images)

Both scorers used the same three Galaxy10 CNNs. The candidate used the smallest class-specific tenth-neighbour distance after scaling each class’s distance by its 95th percentile on familiar Galaxy10 validation. An independent recount verified every top-50 identity and hit count in the 12 external queues.

| Detector | Original Recall@50 | JPEG 15 Recall@50 | JPEG loss in percentage points | Paired 95% interval for loss |
| --- | ---: | ---: | ---: | ---: |
| Pooled kNN | 5.75% | 1.15% | 4.60 | 1.44 to 7.76 |
| Class-normalized kNN | 6.03% | 0.86% | 5.17 | 2.30 to 8.33 |

On original images, the class-normalized candidate gained 0.29 percentage points over pooled kNN, with a paired 95% interval from −1.44 to 2.30. Both methods exceeded the chance threshold of six hits in two of three original-image seeds. The candidate failed the prespecified improvement gate because the gain interval spanned zero.

JPEG 15 reduced payload bytes by 97.47% versus PNG and reduced recall for both methods. Both loss intervals span five points. All six compressed queues fell below the chance threshold and retrieved only merging objects among their withheld hits. At the original familiar-validation thresholds, the pooled familiar alarm rate rose from 20.59% to 59.58% on the external pool. All 2,327 PNG pixel controls passed.

### Exploratory JPEG-matched reference banks

To measure how much reference-bank mismatch contributed to JPEG 15 retrieval loss, we re-embedded the same 10,318 familiar training objects after applying the same JPEG 15 recipe as the queries. The original CNN weights, reference IDs, pooled tenth-neighbour score, compressed queries and 50-review budget stayed fixed. The original-RGB queries with the original bank provide a reference for any remaining loss. We also recalibrated each bank on the same 2,212 JPEG 15 familiar validation objects to separate changes in alarms from changes in queue ranking.

| Pool | RGB with original bank | JPEG 15 with original bank | JPEG 15 with matched bank | Matching gain with paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| Galaxy10 primary | 4.02% | 2.87% | 4.31% | +1.44 (−0.86 to +4.31) |
| GZD-8 external | 5.75% | 1.15% | 2.59% | +1.44 (−0.86 to +3.45) |

The matched Galaxy10 queues retrieved 2, 6 and 7 withheld objects in seed order, and the matched GZD-8 queues retrieved 1, 4 and 4. The matched external queues contained 0, 1 and 2 disturbed hits in seed order. Their unmatched JPEG counterparts contained none. No matched external queue exceeded the six-hit random-review threshold. The external point estimate still trailed the RGB result by 3.16 points, with a paired 95% interval from 0.00 to 6.61 points. Both matching-gain intervals include zero. The 2,000 class-stratified draws pair the comparisons within each pool and condition on the three seeds and previously evaluated objects.

The next table applies thresholds to the JPEG 15 scores. Each recalibrated cutoff flagged 110 of 2,212 familiar validation images. Recall@50 uses a fixed queue size and is independent of these cutoffs.

| Bank and cutoff | Galaxy10 familiar alarm rate | Galaxy10 withheld alarm rate | GZD-8 familiar alarm rate | GZD-8 withheld alarm rate |
| --- | ---: | ---: | ---: | ---: |
| Original bank, original cutoff | 9.94% | 15.23% | 59.58% | 59.77% |
| Original bank, JPEG validation cutoff | 5.01% | 6.03% | 48.98% | 49.43% |
| Matched bank, JPEG validation cutoff | 6.11% | 16.67% | 27.17% | 35.63% |

On GZD-8, matching plus recalibration lowered familiar alarms while also lowering withheld alarms. The external familiar alarm rate remained well above the 5% validation target after both changes. An independent recount reproduced all 18 queue hit counts, the alarm totals and the paired intervals from the archived object scores. [Matched-bank reproduction](README.md#match-the-reference-bank-to-jpeg-15)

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

## Reproduction

Frozen study ID `78c3b67c1071f29f81bb114fa66f14a854eda3f31475f261461a78ce231852d0`. The study ran on Windows with CPython 3.11.15 and PyTorch 2.15.0+XPU at Git revision `5914c19`. The protocol pins the source fingerprint, selected recipes, pool and score inputs, exact checkpoints and reference banks. The project README gives the offline smoke workflow, full run commands and steps for finding the existing report and replaying cases. [Reproduction instructions](README.md)

Use the atlas for the achieved rate curves, paired intervals, rank movements and individual cutouts. Its `summary.json` records the primary rows, pool summaries and timing measurements. The evaluation artifact provides per-object ranks, subgroup and cutoff diagnostics, metrics at all review budgets and embedding checks in Parquet.

Atlas case 21 reproduced the JPEG 15 payload digest and the score of a seed 17 example that fell from rank 47 to 360. Its receipt verifies the displayed ranks and the three-seed recall contrast. A separate recount directly sorted the stored scores and matched every rank in the 15 primary-pool queues, including exact original and PNG queue parity.

A local rerun from the frozen checkpoint regenerated both seed 17 score partitions over all 2,457 union objects per encoding. The original and JPEG 15 score tables and embedding arrays matched their published files byte for byte. The primary top-50 queue again contained three and five withheld objects, respectively. The rerun used the verified original arrays and committed JPEG payloads. The course archive includes the full-pair verification receipt.
