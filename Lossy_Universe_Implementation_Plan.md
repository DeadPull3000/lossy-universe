# Lossy Universe Implementation Plan

**Revised 25 November 2026 · Evidence baseline `a655eb8`**

## Current scope and decision

The follow-up review of snapshot `2183bda` added a submission revision using the saved evidence. The original and JPEG 95 score maps are paired by stable object ID, both qualification funnels are shown on common axes, and the transport and kNN claims carry their measured workload boundaries. [Follow-up evidence and decisions](FOLLOWUP_REVIEW.md)

The course research is complete through the prospective GZD-5 comparison and the paired 100 Mbps transport study. This revision addresses the supplied `Lossy_Universe_Critical_Review_and_Revision_Plan.md` against the local source and receipts. The prospective detector cleared the original-image utility gate, the single locked compression comparison passed, and the transport result was inconclusive. [Project handoff](PROJECT_HANDOFF.md) · [Course report](COURSE_REPORT.md) · [Final archive](artifacts/course-handoff/Lossy_Universe_Final_Submission.zip)

Keep the original protocol and all historical results under their existing IDs. Put new reports or experiments in separate, receipt-backed stages that name the exact source runs and the analysis revision. Any work selected with knowledge of the Galaxy10 and GZD-8 evaluation results is exploratory on those pools. The phases below record the revision decisions, dependencies and exit evidence. The historical plan records the original design and rationale.

## Facts that govern the revision

| Verified finding | Consequence for the plan |
| --- | --- |
| The core original pooled kNN queues retrieved **3, 3, and 8** of 116 withheld objects in 50 reviews. Uniform review expects **2.49** hits, **2.15%** recall and **4.98%** precision. The detector averaged **4.67** hits, **4.02%** recall and **9.33%** precision. Only one seed exceeded the frozen central reference range of **0–6** hits. | Lead with the missed original-image usefulness screen. Show the random reference, lift in hits, per-seed counts and familiar review slots spent. |
| The frozen chance rule requires **7 or more** hits here. The separate exact one-sided 5% criterion requires **6 or more**, with tails of **0.0107** at seven and **0.0356** at six. The fixed budget caps recall at **43.10%**. | Label the rule on tables and figures. Keep the historical rule in all reproductions. If the prospective study uses another criterion, declare it in its own protocol. |
| The core JPEG 15 mean loss is **1.15 pp** with a paired 95% interval of **−2.01 to 4.02 pp**. The historical five-point margin is **5.8 hits**, larger than the original average of **4.67**. Seed 101 went from **8 to 2** hits. | Preserve the conditional H1 result, including the original sign and margin. A complete loss of baseline hits fits inside the margin at the point-estimate level, so claims of useful preservation need separate absolute-yield and paired-loss gates. |
| At JPEG 15, familiar macro F1 fell **12.26 pp**. The H2 statistic was **−11.11 pp** with a paired 95% interval of **−13.31 to −7.76 pp**. The JPEG 95 and 55 intervals span zero. | Show the full across-rate H2 comparison. JPEG 15 alone cannot answer the question about at least one setting. |
| GZD-8 pooled kNN original hits were **7, 5, 8** and JPEG 15 hits were **0, 2, 2** in seed order. Recall fell from **5.75% to 1.15%**, a loss of **4.60 pp** with a paired interval of **1.44 to 7.76 pp**, while saving **97.47%** of PNG payload. Class-normalized kNN went from **7, 5, 9** to **0, 2, 1** and missed its original-image improvement gate. | Show the external failure early. The external loss interval lies above zero and spans five points. Pool differences are a reason to audit transfer, and the comparison cannot isolate which cohort change caused the result. |
| The archive, score and timing receipts, and offline queue replay already exist. The streaming receipt has **three** measured runs and **one** warmup per cell. The timing code ranks each preview pass before choosing the PNG refetch IDs. | Extend the existing evidence and packaging workflow. Add request ID and barrier traceability and distinguish the 256-cutout timing workload from the 2,327-object retrieval evaluation. |

Rates in this plan use percentage points for differences. Historical recall loss is original minus compressed, so positive values are losses. [Core results](COURSE_REPORT.md#retrieval-and-classification) · [External transfer](COURSE_REPORT.md#independent-gzd-8-transfer-study) · [Frozen evaluation code](src/lossy_universe/evaluation.py) · [Online refetch path](scripts/benchmark_preview_transport.py)

## Revision schedule and dependencies

| Phase | Priority and dependency | Main deliverable |
| --- | --- | --- |
| R1. Claims and evidence access | P0 · start with existing receipts | Revised report lead, evidence index, and a verified archive and offline replay |
| R2. External cohort provenance | P0 · can begin alongside R1 | Reconciled GZD-8 cohort ledger and label and image provenance receipt |
| R3. Queue and uncertainty audit | P1 · use R1 receipts and R2 strata for external subgroup work | Traceable queue and interval tables, sensitivity checks, and revised figures |
| R4. Alarm calibration audit | P1 · cached scores and bank receipts, parallel with R2 and R3 | Completed bank-by-validation-encoding matrix and capacity reporting |
| R5. Original-detector utility | P1 · develop after metric contracts are fixed, require R2 logic for fresh cohort | Development comparison, locked prospective design, and fresh original-image utility verdict |
| R6. Exact search hardening | P1 · independent of new cohort acquisition | Matched correctness, throughput and memory evidence with a reference mode |
| R7. Prospective JPEG policy | P2 · R5 original utility must pass | Fresh JPEG 95 versus PNG evaluation with a prespecified loss budget |
| R8. Controlled transport timing | P2 · R6 plus a named systems question | Paired online execution traces and workload-specific latency conclusions |

R1 through R3 are the course-submission priority. R4 and R6 can proceed on existing inputs. A miss at R5 is a reportable outcome and stops the prospective compression-policy claim. Preserve the frozen experiments and report the measured systems gains in either case.

R1 through R3 produced a revised report, a reconciled GZD-8 ledger, 306 audited queue rows, and source-linked figures. The archive includes the evidence index, timeline and offline replay. [Revised evidence instructions](README.md#reproduce-the-revised-evidence) · [Archive verification](DEMO.md#verify-and-inspect-the-archive)

### R1. Correct the claims and make the evidence reachable

- **Report.** Open with mean withheld hits per 50 reviews, the original baseline's one-of-three seed result, the GZD-8 JPEG 15 loss and bytes saved, and exact search as the strongest measured optimization. Place by-seed counts, precision, and chance beside the primary recall and payload rows. Label the frozen core, independent-object transfer and exploratory analyses at the point each is reported. The missed utility screen should be visible before the five-point H1 result.
- **Evidence index and archive.** Extend the existing packaging script and offline replay. Index the archive and each headline table or figure by path, SHA-256, study and run IDs, source rows or keys, source and execution revisions, runtime, and reproduction command. Distinguish the frozen run revision `5914c19` from the handoff snapshot `a655eb8` and later reconstructions. Record when code, checkpoints, membership, recipes and thresholds were committed relative to scoring. Reconcile raw rows, canonical rows and exclusions. Keep the report, downloadable ZIP or stable authorized course path, and digest together.
- **Offline check.** Use a clean extraction with the locked environment to run the synthetic smoke fixture and replay one real queue from packaged scores. Verify key uniqueness, finite scores, the descending-score and ascending-ID rule, expected hit counts and retained IDs. Include smoke cases for zero hits, unchanged count with changed IDs, and a tie straddling the cutoff. Keep the existing byte-exact seed 17 original/JPEG 15 reproduction scoped to the recorded runtime. Declare a separate numeric tolerance and queue/flag agreement policy for cross-environment runs. A second seed and a JPEG 55 partition are optional if resources permit.
- **Exit evidence.** A reader can retrieve and hash the archive, run the replay without the release or model weights after dependencies are installed, and trace a primary table and an atlas caption to source rows. Check all internal links from the extracted archive. An operator check records who ran it and which environment and inputs were used.

### R2. Produce an auditable GZD-8 cohort ledger

- **Labels.** The local acquisition pipeline pins the GZD-8 volunteer core catalogue at Zenodo record `8360385` and reads vote fractions and counts keyed by `dr8_id`. Use the pinned file and digest to record the label source and verify the actual fields. Export all ten mutually exclusive class rules, question-level denominators, artefact filtering, and handling of ambiguous rows. The completed comparison uses catalogue vote rules. Reassess the label description if a future cohort uses predictions or weak vote support, and document any blinded review and disagreement on a prespecified sample.
- **Ledger.** Join the existing catalogue audit, ordered acquisition plan, image qualification decisions, and frozen inference and custody tables. Give counts by class for eligible, planned, attempted, rejected by reason, replaced, qualified and frozen stages. Record coordinates and stable IDs, pilot exclusions, exact source and pixel digests, positional checks against fit and pilot roles and within the cohort, the one-arcsecond screen and disposition of uncertain neighbours. Export a membership digest and keep the scoring projection label-free. The screen establishes the scope of object disjointness within a related survey and label ecosystem.
- **Image scale.** Record the DR8 `grz` 512 × 512 JPEG request at **0.262 arcsec per input pixel**, center crop or bicubic resize to 256 × 256, and each transform's effective scale. The historical size flag uses a smoothed, thresholded foreground-pixel count greater than **3,000** on the trimmed source frame. Treat that as a size proxy and document its units and band combination. Export per-class denominators, the count **524** above the historical threshold, and source-size, brightness or quality-proxy coverage. If a proxy is unavailable or unreliable, record that gap.
- **Exit evidence.** Reconcile all ledger counts to **2,211 familiar + 58 disturbed + 58 merging**, and document the derivation of the 524 size-qualified objects. Freeze strata using image and metadata rules independently of final scores before subgroup analysis. A separately size-matched cohort requires adequate positives and a new membership, mixture, and budget declared before scoring.

[Catalogue rules](scripts/audit_volunteer_pool.py) · [Acquisition](scripts/acquire_volunteer_pool.py) · [Image rules](scripts/volunteer_image_rules.py)

### R3. Rebuild queues, uncertainty and figures from paired scores

- **Queue audit.** Extend the existing ranks, summaries and replay rather than duplicating inference. Export one row per study, pool, seed, condition, scorer and budget with population counts, withheld and per-morphology hits and denominators, precision, recall, exact random range and lift, familiar slots spent, mean actual payload, and source-score digest. Export retained, lost and gained IDs, top-`K` overlap and Jaccard, and the score gap at the cutoff. Use the full mixed queue before tabulating hits and shifts by morphology, size or quality stratum. A new subgroup-only queue is a different analysis.
- **Historical hypotheses.** Rebuild all three original-versus-JPEG contrasts under pooled kNN. Show H1 against five points at JPEG 15 and H2 across settings as the difference in absolute seed-mean changes in Recall@50 and familiar macro F1. Include both original levels, the signed changes, and per-setting intervals where available. Give the same descriptive evidence for MSP where supported by saved scores and predictions. Mark any absent statistic and why it is unavailable. The historical H2 question concerns at least one setting. The JPEG 15 F1 drop alone cannot resolve it. Treat pointwise multi-rate intervals as descriptive and retain the prespecified result.
- **Sampling and sensitivity.** Reuse the 2,000 class-stratified paired object draws and recorded seed, with shared multiplicities across encodings and fitted seeds, occurrence reranking and linear 2.5th and 97.5th percentiles. Store the resampling specification, hit-difference distribution, and diagnostics for heavily repeated objects at the cutoff. Verify a paired identical-score fixture yields zero differences. Report `K = 25, 50, 100`, leave-one-seed-out contrasts, and a predeclared near-cutoff object-deletion or perturbation check. Keep all three seeds in the headline. Counts are exact for the frozen pool. The intervals describe comparable object draws conditional on the models and declared composition.
- **Figures and atlas.** Add per-seed hits with the random reference band and the 8-to-2 failure. Show retained, lost and gained withheld IDs, including the disjoint seed 43 case. Put size and qualification distributions next to separate Galaxy10 and GZD-8 rate–utility panels. Show bytes, hits and paired intervals and label exploratory policies. Pick stable, withheld-loss, familiar-promotion and changed-membership examples under a documented selection rule, with common display gains, labelled residual scale and source IDs. Plot within-rate distortion against score or rank movement when available and treat it as a diagnostic. Put paired per-pass system differences and stage breakdowns alongside workload descriptions.
- **Exit evidence.** Regenerate every headline row from paired IDs and fail on missing partitions. Reproduce seed 43's three withheld hits before and after JPEG 15 with zero shared withheld IDs. Verify PNG full rank and flag parity, reconcile the interval endpoints with frozen outputs, and document discrepancies without changing frozen evidence.

### R4. Separate reference-bank adaptation from alarm calibration

Use fixed JPEG 15 queries. Within each seed, fit a cutoff for each bank and validation encoding using the same familiar validation IDs and the original calibration rule.

| Bank used for validation and queries | Fit on original RGB validation | Fit on JPEG 15 validation |
| --- | --- | --- |
| Original bank | Reuse the frozen cutoff | Reuse the JPEG-validation cutoff |
| JPEG 15 bank | Fit the missing cutoff on original validation embeddings scored against the JPEG 15 bank | Reuse the matched-bank JPEG-validation cutoff |

The existing JPEG-bank result with the frozen original-bank number is a shared-cutoff score-shift diagnostic. Keep it alongside the matrix. Report ranking separately, since changing only a cutoff leaves the top-50 order unchanged. For every seed and cell retain the fit-sample scores or a verified equivalent, numeric threshold, validation count and achieved rate, and each pool's familiar and withheld alarm totals and denominators, alert precision and review volume. Use null with a reason if no alerts make precision undefined.

**Exit evidence.** Each cutoff is reproducible from familiar validation values alone. The two published GZD-8 endpoints reproduce from the paired scores. The original combination averaged about **1,317 familiar and 69 withheld alerts** per seed, and the matched and recalibrated combination about **601 familiar and 41 withheld alerts**, both well above 50 total alerts. Operational calibration would need a disjoint, representative development population and specified capacity. [Existing calibration analysis](scripts/analyze_matched_bank.py) · [Reported alarms](COURSE_REPORT.md#exploratory-jpeg-matched-reference-banks)

R4 reproduced all 24 archived alarm comparisons and filled the missing fit using original RGB familiar validation against the JPEG bank. Its mean GZD-8 load was 60.67 alerts, including 2.33 withheld objects. The revised archive stores all 12 fitted cutoffs, source validation scores and the full alarm matrix. [Completed matrix](COURSE_REPORT.md#complete-alarm-calibration-matrix)

### R5. Establish original-image utility before another preservation claim

- **Cheap development comparators.** On the same held-out development rehearsal, compare pooled kNN, MSP, and one shape distance using display-domain concentration and 180° asymmetry. Add a size-only control if trustworthy measurements can be joined without leakage. Pin centring, aperture, background handling and invalid-image treatment. Fit feature scales and reference banks only on familiar training. Compare absolute and per-morphology hits, precision, familiar slots, and lift over uniform review and the simple baseline at the same budgets. If size or shape matches CNN yield, investigate representation and cohort effects before spending on retraining.
- **Lock two operating gates.** Use development evidence and a documented review workload to choose a minimum useful absolute yield in hits per 50 and a maximum tolerated paired loss in hits. Declare the comparator and chance rule, seed-level pass aggregation, uncertainty rule, target mixture, sample size rationale, dropout/exclusion rules and one candidate JPEG rate before scoring a fresh cohort. Use uncertainty and seed variability to size the study and keep the same fitting checkpoints across conditions. Choose the numerical gates without tuning on the already opened Galaxy10 or GZD-8 results. A one-hit change is about 0.862 pp for a seed with 116 withheld objects.
- **Fresh data and decision.** Freeze identities and labels under the R2 audit, exclude all previously used fit, pilot and evaluation objects under the declared rule, and first assess original-image utility on the untouched cohort. Carry the current exact PNG control into the new run. If the utility gate misses, report the negative result and pause preservation and policy recommendations. If it passes, R7 can evaluate the already locked rate against the same cohort and detector.

**Exit evidence.** The prospective record contains the declared detector and comparator, evidence supporting both numerical gates, the independently frozen cohort, and per-seed hit counts against the random and simple references. Compression-aware retraining is a follow-up only after useful original retrieval and repeatable compressed loss. If warranted, cross training and query encodings at the same capacity and seeds and include a matched-bank-only arm.

The development rehearsal compared the two CNN scores, shape and size-only controls on shared queues. At 5% proxy prevalence and 50 reviews, the CNNs averaged 4.33 and 4.67 hits, and no seed exceeded the six-hit random upper endpoint. The audited GZD-8 reserve had four empty familiar strata and could not reproduce the prior mixture on fresh objects. That capacity audit motivated using a separate volunteer release. [Development results and capacity evidence](COURSE_REPORT.md#original-image-development-rehearsal)

The prospective follow-up uses the separate GZD-5 volunteer release and a smaller, declared mixture. It targets 520 cutouts with 13 disturbed, 13 merging and 494 familiar objects spanning all eight familiar strata. The familiar quotas follow the old Galaxy10 proportions subject to a 75% metadata cap in each stratum. This preserves the 5% prevalence and keeps acquisition reserves. The 50 slots now cover a larger fraction of candidates, so this is a new population and workload. Position checks cover the Galaxy10 release and all recorded prior GZD-8 candidates that were inspected, frozen or used as pilots. Image qualification uses the same DR8 recipe and excludes previously used source and model-pixel hashes. Replace failed cutouts only within the locked stratum, using its declared order. Stop if that stratum is exhausted. [Prospective design](configs/extensions/r5-prospective-gzd5.yaml) · [GZD-5 release](https://zenodo.org/records/4573248) · [DR8 cutouts](https://www.legacysurvey.org/dr8/description/#obtaining-images-and-raw-data)

MSP is the prospective primary score because it had the higher point estimate in the pre-existing 5% development rehearsal. The two CNN estimates' uncertainty warrants retaining pooled kNN as a comparator. Fit the shape comparator on the original Galaxy10 familiar training objects only, using the declared display geometry and a zero novelty score for queries without measurable aperture flux. Original-image utility requires at least eight withheld hits in two of three seeds and a one-sided 95% paired bootstrap lower bound above zero for the seed-mean gain over shape. At 5% prevalence a uniform queue expects 2.5 hits, while eight represents at least one additional hit per ten slots on average. Paired resampling conditions on the fitted seeds and the ten stratum sizes. This is a research gate for the 50-review workload.

Lock JPEG 95 as the sole R7 rate before opening the fresh rankings. If R5 passes, require both a one-sided 95% upper bound of at most one lost hit per 50 and at least eight hits on the compressed queue in two seeds. Use PNG as the lossless control and compare actual payload bytes on the same candidates. One hit is 3.85 recall points on this smaller cohort, so the resolution of the retained-yield claim is limited. If R5 misses, preserve the original-image outcome and close this round's R7 branch at the preregistered stop.

The 520-object plan stopped during image qualification. After 180 terminal decisions, the round-smooth stratum had 83 passing cutouts and 23 unattempted candidates against a quota of 108. The CCD-edge rule accounted for every rejection. The image-only amendment fixes 400 objects, 10 disturbed and 10 merging, before original-image scoring. It permits familiar quota reallocation only when the available count, after qualification failures and within the metadata reserve cap, falls below the locked quota. Each familiar morphology must retain at least four objects. The exact image checks, 50-slot utility gate and conditional JPEG 95 comparison carry over. Reuse the saved qualification decisions with source hash checks. The resulting queue covers one eighth of the smaller population, and a one-hit loss corresponds to five recall points. [Image-only amendment](configs/extensions/r5-prospective-gzd5-amended.yaml)

The amended prospective cohort reached 400 objects before any model scores were opened. MSP retrieved 11, 11 and 9 withheld objects and exceeded the paired shape comparator, with a 2.33-hit lower bound, so R5 passed. The qualifying 18 historical-size cases and the 12.50% review fraction delimit the result. The earlier study conclusions remain specific to their documented populations. [Prospective outcome](COURSE_REPORT.md#prospective-gzd-5-original-image-utility)

### R6. Harden and measure exact search

- Keep reference mode available for replay and cache only against identified bank contents, row order, dtype and query preprocessing. Retain the existing tie and uneven-tile tests and add independent global-sort oracle cases for ties at the tenth neighbour and across tile boundaries, near ties, duplicate vectors with distinct IDs, a ten-row bank, tile size below `k`, partial final tiles and stale cache identity. Verify lower-ID tie resolution against every eligible tied neighbour.
- Benchmark both paths on identical model outputs, bank, threads, batch sizes, tile configuration, storage and cache conditions. Report preparation time, scoring time, whole-pass latency, per-repeat spread and peak memory within the same scope. Keep the codec benchmark and search pilot timing boundaries distinct. The historical pilot matched **36,855** rows and cut whole-pass medians from **10.45 to 5.15 s** at batch 1 and **2.75 to 2.11 s** at batch 32.
- **Exit evidence.** The independent oracle and complete frozen replay agree on distances under the declared precision, neighbour IDs, ranks and alarms. Make default adoption a separate versioned change only after correctness and matched performance checks. Revisit NPU inference only if CNN time remains material after search optimization. Match search backend and hardware conditions and report compilation separately from warm inference.

[Search implementation](scripts/exact_search.py) · [Existing tests](tests/test_exact_search.py) · [Measured results](README.md#exact-nearest-neighbour-search-pilot)

R6 reproduced all 36,855 frozen rows exactly and checked the boundary cases against a separate direct-distance oracle. The benchmark distinguishes the prepared bank's 10.73 MB of resident arrays from per-pass temporary allocations. Whole-pass median improved from 11.10 s to 5.11 s at batch 1 and from 3.83 s to 2.56 s at batch 32. The measurements support the prepared path for the tested workload, with the frozen reference scorer retained for replay. [Exact-search hardening](COURSE_REPORT.md#exact-search-hardening)

### R7. Test one frozen JPEG choice on the fresh cohort

Lead with direct **JPEG 95 versus PNG for all**. It retained every original pooled-kNN withheld hit on the exploratory GZD-8 pool at **34.99%** of PNG payload. JPEG 55 plus 200 PNG refetches reached **5.46%** recall at **16.56%** of PNG payload and its gain over plain JPEG 55 remains uncertain. Choose a single additional policy only if a specific storage or latency decision needs it, and lock the choice before scoring. For a refetch arm, declare shortlist size or its scaling rule and enforce `K ≤ shortlist size ≤ N`. Score both preview-only and refetch on the same objects. Count and report withheld shortlist coverage, final hits, actual preview and incremental PNG bytes, and repeated randomized control outcomes at the declared request count or byte cap. Apply the cap to actual variable-size PNGs. Include direct JPEG 95 as a paired retrieval and cost comparator for refetch.

**Exit evidence.** Paired counts and payloads reconcile to the locked membership and shortlist, with PNG parity, and the result is reported against both absolute yield and tolerated loss. A miss supports a benchmark limit. A pass supports the tested rate and workload. The earlier GZD-8 curves remain exploratory. [Existing rate and refetch evidence](COURSE_REPORT.md#exploratory-rate-and-lossless-refetch-results)

R7 passed both locked gates. JPEG 95 preserved the original counts of 11, 11 and 9 in the paired 50-slot queues, while one, two and one queue positions changed membership. Its one-sided 95% upper bound of 0.33 lost hits was within the one-hit limit. It used 35.58% of PNG payload. The paired test compares aggregate review yield at the GZD-5 operating point. The GZD-8 rate grid measured a different population and detector. [Prospective policy result](COURSE_REPORT.md#prospective-jpeg-95-policy)

### R8. Extend timing only for a concrete deployment question

The existing loopback experiment computes refetch membership online. At 100 Mbps the reported median was **0.18 s** faster for refetch in serial mode and **0.66 s** faster for JPEG 95 in streaming mode. To investigate that result, pair run order and repeats across policies on the same objects, storage, batch size, search backend and link profile. Distinguish fixed request replay from online execution in the evidence. Record the actual first-pass request IDs, shortlist barrier, stage and end-to-end times, link rate, RTT, bytes and request counts, connection setup and protocol overhead coverage, and warm and cold cache profiles. Show overlapping stage intervals and use wall-clock time for the whole pass. Report run-level differences and spread. The three existing repeats per cell describe central timings and variation. Tail-service claims require more runs. Require two real endpoints under intended concurrency and workload before a deployment claim.

**Exit evidence.** Online IDs replay from the first-pass scores, byte and queue checks pass, and the timing comparisons either reproduce the ordering for each declared link or report it as unresolved. Keep the 256-object timing workload and full-cohort retrieval results distinct. [Matched streaming results](COURSE_REPORT.md#matched-streaming-follow-up)

R8 targeted the earlier 100 Mbps and 30 ms crossover with eight paired repeats and a rotating order. All 32 measured passes and four startup passes reconciled. The JPEG 95 minus refetch median paired differences were +0.35 s in serial mode and −0.15 s with streaming, with both ranges crossing zero. The standalone streamed medians favoured refetch. The disagreement and spread leave the latency ordering unresolved. Startup passes characterize this run with an unmanaged OS cache. A deployment conclusion requires measurement on two real endpoints at the intended concurrency and workload. [Timing result](COURSE_REPORT.md#paired-online-request-traces-at-100-mbps) · [Paired trace benchmark](scripts/trace_preview_transport.py)

### Research closeout

| Phases | Final evidence |
| --- | --- |
| R1–R3 | Revised claims, reconciled external cohort, independent queue and paired-interval checks, and a source-indexed archive. |
| R4 | Complete bank and alarm calibration matrix, with threshold results scoped to the calibration encoding. |
| R5 and R7 | Useful original-image MSP ranking and a passing JPEG 95 comparison on the amended 400-object GZD-5 workload. |
| R6 | Independent exact-search oracle, exact agreement on 36,855 frozen rows, and repeated timing and memory measurements. |
| R8 | Reconciled online refetch and payload evidence, with the latency ordering unresolved at 100 Mbps. |

The 520-object qualification failure showed that catalogue reserves alone could not guarantee the required image-qualified strata. Freezing the reduced pool before scoring kept the operating gates independent of model output, at the cost of a higher review fraction and fewer withheld examples. The paired comparisons and the archive replay use that amended workload explicitly. [Evidence verification](DEMO.md#verify-and-inspect-the-archive)

### Deferred extensions

The follow-up review prioritized the release and cached analyses ahead of new experiments.

| Priority | Exit evidence | Decision |
| --- | --- | --- |
| P0. Submission and evidence | New package with the prior evidence bytes, indexed scope and digests, clean extraction and offline replay. | Publish a separate follow-up ZIP to preserve the verified source identity of the earlier package. |
| P0. Exact JPEG retention and chronology | Three complete paired score maps, two 400-record codec totals, per-morphology membership and hash-linked acquisition and score receipts. | Use actual score commitments to establish the temporal order. Keep acquisition logs at their recorded granularity. |
| P1. Comparability | Same-score replay at 50 slots and nearest review fractions, direct paired MSP/kNN uncertainty, joint provenance and terminal disposition tables. | Keep the estimands and denominators explicit. The cached comparison is descriptive because all three cohorts were previously opened. |
| P1. Readable systems evidence | Separately timed kNN lanes with memory scope, raw paired TCP deltas, and the prospective JPEG result on its own row. | Treat all three as scoped measurements. |
| P2. Fresh replication or matched MSP system run | A separately declared target, operator budget and pre-score gates for replication, or a paired delivery and time boundary for an MSP benchmark. | Select the matched MSP systems comparison for the next round. The existing ranked cohort and locked codec pair isolate the delivery question without introducing new training or labels. |

Extra codecs and a wider rate grid follow a prospective direct JPEG test with measured overlapping byte ranges. Synthetic faint-structure experiments require a specific display-domain mechanism question. Calibrated FITS requires its own photometry protocol, units, masks and noise model. More hardware and approximate search require evidence that the optimized exact path still limits the intended workload. These gates preserve time for proving baseline usefulness and making existing evidence accessible.

### Matched GZD-5 MSP systems protocol

**Question.** How much time does JPEG 95 save in the same MSP pipeline when it replaces pixel-exact PNG on the frozen 400-cutout workload? Run the original three models, the canonical candidate order, original preprocessing and batch size 32. Rerun the PNG scorer on actual decoded responses and compare each arm with the corresponding frozen score and top-50 order. Score directly from logits with the fixed MSP definition. The timing path omits reference-bank loading and search. [Locked systems configuration](configs/extensions/gzd5-msp-transport.yaml)

Use serial encode-on-request for both conditions over one paced IPv4 loopback connection per pass at 100 Mbps and 30 ms RTT. This setting has an archived transport precedent and gives real application-level timing under a repeatable constraint. Read from the same committed pixel store, encode and frame all responses, pace all writes, decode in matched batches, run inference and rank. The primary timed boundary starts with the request and ends after ranking. Record TCP setup separately, along with send/read/encode, request-to-last-byte, decode, inference, MSP and ranking. Keep application framing and payload separate. Log lifetime process working-set peak and per-pass accelerator allocation when the device reports it. The OS cache is unmanaged. Startup pairs are reported separately.

Each seed gets one warmup and four measured pairs, with balanced policy order within each seed. Define gain as PNG elapsed time minus JPEG 95 elapsed time for each pair. A practical advantage in this run requires median gain of at least 0.50 s and JPEG 95 faster in at least nine of the 12 measured pairs. The margin requires a visible per-queue gain, and the sign check guards against a median driven by one model or order. These criteria describe this workstation experiment. Record all paired deltas and per-seed ranges. The result does not estimate independent network-session or tail-service performance.

Require exact request IDs, top-50 order and payload counts on every pass. Compare each received JPEG payload hash with its prospective record. Recheck PNG pixels and score parity against original; use the declared maximum per-object MSP deviation of 0.000001 with exact queue parity. Run validation outside the timed boundary when it is only an audit operation. Preserve the prospective and earlier kNN/refetch archives under their existing IDs.

The matched MSP run passed the practical timing rule with a median within-pair gain of 11.32 s and wins in all 12 measured pairs. Independent replay matched all 12,000 scores and 30 ordered queues across measured and startup passes. The sender encode-on-request difference accounts for the largest measured stage contrast, with lower paced transfer and decoding time on JPEG 95. This closes the bounded systems question for this delivery mode. [MSP systems result](MSP_SYSTEMS_REPORT.md)

### Fresh GZD-8 replication protocol

GZD-5 has only 124 untouched eligible rows after its qualification run. The unused GZD-8 core file has more rows and four empty familiar strata. The companion GZD-8 volunteer file supplies unflagged candidates in each of those strata under the same direct-vote masks. Use those two GZD-8 tables as a single named transfer population, exclude every recorded earlier decision, pilot, frozen object and probe by ID or one-arcsecond position, and screen source and pixel digests at qualification. This keeps the DR8 image recipe and label definitions while changing the composition of the review batch. [GZD-8 volunteer release](https://zenodo.org/records/8360385)

The independent workload fixes 400 candidates, ten disturbed and ten merging objects, and 50 reviews. Initialize familiar targets from the prior GZD-5 mixture scaled to the same total, and cap initial familiar quotas at 90% of the untouched metadata supply. Reallocate only on qualification exhaustion, preserve at least one of each of the eight familiar strata, and stop without scoring if this coverage or either withheld quota is infeasible. The smaller familiar minimum reflects the discovered supply. No class is dropped, and tiny strata support only descriptive results. Acquire the smallest strata first so a capacity failure is detected early. Use stable within-class hashing, the frozen models and shape comparator, and commit PNG parity and image-only score receipts before joining labels.

The original utility rule stays at eight hits in at least two seeds and a positive one-sided 95% lower bound for seed-mean MSP gain over shape. Only a pass opens the fixed JPEG 95 comparison. Its rule stays at eight hits in at least two seeds and a one-sided upper loss bound of at most one hit. Use 4,000 class-stratified paired draws, report counts and overlap by morphology, and keep the 400-object GZD-5 result scoped to its original cohort. [Locked replication configuration](configs/extensions/gzd8-fresh-replication.yaml)

The fresh replication completed with all ten strata from 441 terminal DR8 decisions. MSP found 6, 7 and 7 withheld objects. It cleared the paired gain requirement with a 3.00-hit lower bound over shape, and none of the three seeds reached the eight-hit floor. The locked stop closed the JPEG branch with zero compressed score partitions. Pooled kNN's 7, 9 and 9 hits are an exploratory comparative result on this opened cohort. The final archive verifies the frozen membership, score commit order and stop decision. [Fresh replication report](GZD8_REPLICATION_REPORT.md)

## Historical implementation plan

The following sections preserve the original build sequence and pre-execution decision criteria. Planned interfaces, dates and pilot assumptions describe the original proposal. Use the README and receipts for the as-built interfaces and evidence.

Build a reproducible benchmark of how additional image compression changes a galaxy review queue and its processing cost. The primary comparison is the mean across three model seeds of the change in Recall@50 for each of three JPEG recipes on the same constructed 5% withheld pool. Original means the supplied decoded RGB pixels. Exact PNG provides a lossless control and a file-based storage baseline. The upstream preparation code requests DR8 JPEG previews, so the experiment concerns visible morphology in supplied cutouts. [Galaxy10 preparation code](https://github.com/henrysky/Galaxy10/blob/master/downloader_gzdes_ab_des_dr8.py) · [Legacy Surveys DR8 products](https://www.legacysurvey.org/dr8/description/#obtaining-images-and-raw-data)

Use the attached architecture brief as the design baseline. The decisions below specify how to implement it, which defaults need pilot evidence, and what a change would do to the study. The working assumption is one implementer, six weeks, and one workstation per measured hardware target. Effort ranges are planning estimates in active person-hours. Measure compute and transfer time separately in development.

### Schedule and dependencies

| Phase | Target | Effort | Evidence required to advance |
| --- | --- | ---: | --- |
| 1. Synthetic end-to-end run | Week 1 | 16–22 h | Offline CPU smoke run, known-answer metrics, independent PNG inference, interruption recovery |
| 2. Galaxy10 audit and codec pilot | Weeks 1–2 | 10–16 h | Verified release and canonical splits, familiar contact sheet, validated JPEG recipes and rate separation |
| 3. Model and detector pilot | Weeks 2–3 | 16–24 h | Familiar validation, checkpoint and bank checks, proxy rehearsal or documented resource omission, compute forecast |
| 4. Release candidate and protocol freeze | End of Week 3 | 7–11 h | Full dry run, verified study digest, fixed candidate memberships, scoring and custody views |
| 5. Paired scoring and systems measurement | Week 4 | 9–14 h | Complete committed score matrix, PNG equivalence, actual byte accounting, timing and transfer receipts |
| 6. Evaluation and visual atlas | Week 5 | 12–18 h | Paired estimates and diagnostics, traceable figures, reproducible atlas |
| 7. Reproduction and handoff | Week 6 | 5–8 h | Fresh smoke run, one reproduced real result and card, report and run instructions |

Total planned effort is **75–113 h**, with **8–12 h** reserved for audit, environment, or rerun work. The critical path is smoke → audit and split → train and validate → freeze → paired score validation → evaluation → handoff. The codec pilot can progress alongside model fitting after split. Figure and atlas layouts can use synthetic receipts while training runs. Schedule measured timing passes on an idle target. Treat the end of Week 3 as the scope decision point so Week 4 remains available for frozen execution.

### Repository and artifact contracts

Put executable logic in `src/lossy_universe/` and expose it through `python -m lossy_universe`. Keep fixture tests in `tests/`, typed profiles in `configs/`, the verified download in `data/raw/`, and generated results in `artifacts/`. Use a local CLI because the same entry points can run on CPU, a borrowed accelerator, and a second operator’s machine. Keep code, configs, dependency lock, fixtures, and regeneration instructions in version control. Ignore raw data, model binaries, and generated output. Reuse common config fields across profiles and validate the resolved config at each entry point. Use `smoke.yaml` for fixtures, `development.yaml` for familiar-only iteration, and `core.yaml` for the intended production protocol.

`cli.py` and `__main__.py` own argument parsing and dispatch. `config.py` validates types, ranges, required fields, and profile-specific constraints before work starts. `artifacts.py` owns `validate_table()`, `commit_stage()` and `read_receipt()`. Each stage reads committed upstream receipts and emits a `run_manifest.json` with schema version, profile provenance, run and study IDs where assigned, code and environment fingerprints, input and output digests, status, and timestamps. Use `synthetic`, `development`, or `frozen core` in output manifests and report titles. A reduced or exploratory run carries its specific designation as well.

| Artifact | Key and required linkage |
| --- | --- |
| `data_manifest.json` | Release and file ID, published MD5, local SHA-256, bytes, actual schema, class map, audit rules and reconciled exclusions |
| `images.parquet`, `pair_decisions.parquet` | Sample ID for source row, pixel digest, object group and custody metadata. Sorted pair of sample IDs for evidence and grouping disposition |
| `split.parquet` | Object ID for canonical sample, catalogue class and role. Dev export exposes familiar train and validation rows only |
| `pool.parquet`, `scoring_union.parquet`, `benchmark_samples.parquet` | `(pool_id, object_id)` for custody membership and labels. Score sees `(object_id, sample_id)` for the ordered union. Timing sees the fixed sample export |
| `recipes.json`, `encodings.parquet` | Condition ID for native build, encoder parameters and pilot digest. `(object_id, condition_id)` for shape, bytes, payload digest, blob locator or recipe, reconstruction metrics and status |
| `model_manifest.json`, `bank.npy`, `bank_ids.parquet` | Seed for class map, fitting inputs, normalisation, checkpoint and bank hashes and validation evidence. Ordered bank row for object ID and normalized feature |
| `scores.parquet`, `embeddings.npy` | `(seed, condition_id, object_id)` for sample ID, logits in declared order, mapped prediction, MSP and kNN scores, neighbour IDs and distances, feature row and status |
| `ranks.parquet` | `(pool_id, seed, condition_id, score_method, object_id)` for score, rank, original score and rank, and threshold alarm when defined |
| `metrics.parquet` | `(pool_id, seed_or_aggregate, condition_id, score_method, budget, subgroup, metric_id)` for value, exact counts where applicable, interval, units, baseline condition and status |
| `timings.parquet` | `(benchmark_profile, repeat, condition_id, stage_id, timing_unit_id)` for stage and measured scope, elapsed ns, bytes, processed count, cache state and hardware |
| `protocol.json`, `run_manifest.json` | Frozen configuration and input digests for study identity. Stage receipt for the exact execution and committed outputs |

Use Parquet for joins and typed nulls, NumPy arrays for fixed-shape features, and canonical JSON for small receipts. Validate keys, foreign IDs, dtypes, row order where contractual, finiteness, and status at every stage boundary. `null` carries a reason such as `exact_match`, `zero_denominator`, or `unavailable`. Retain integer counts, bytes, and nanoseconds and store metric rates as fractions. Use canonical IDs and sort order for semantic comparisons when separate library builds serialize tables differently.

**Why commit at stage and partition boundaries?** An interrupted run can leave a plausible-looking but incomplete table. Write to a unique sibling staging directory on the same volume, close writer handles, validate coverage and hashes, and rename to an absent final path. Use one writer per partition and verify an existing commit before reusing it. Identify a partition by stage, study, relevant input and execution digests, condition and seed as applicable. A failed attempt has an explicit receipt outside the successful path with its error and affected IDs. Keep any diagnostic rows tied to that failure. The development index under `artifacts/development/index/` holds pointers to committed receipts and can advance when a stage is rerun. A protocol pins the receipts by digest so later index changes cannot change its inputs. This is sufficient for a local pipeline with resumable conditions.

### Phase 1. Synthetic end-to-end run

#### Establish the command line and environment

Add `pyproject.toml`, `uv.lock`, `.gitignore`, `README.md`, `configs/smoke.yaml`, and the CLI, config and artifact modules. Start with the brief’s Python 3.11 and NumPy, h5py, Pillow, PyTorch, scikit-learn, SciPy, scikit-image, PyArrow, Matplotlib and pytest. Add a YAML parser and validate the parsed data in typed config objects. Build one tested lock with a CPU PyTorch extra and a mutually exclusive CUDA extra if an appropriate GPU is available. `uv` is a proposed implementation choice. Its per-extra indexes keep wheel provenance explicit within a single project specification. The workspace currently exposes Python 3.13 through the Windows launcher. Provision a project-managed 3.11 interpreter for the first build and record the exact build that passes smoke. [uv PyTorch extras and indexes](https://docs.astral.sh/uv/guides/integration/pytorch/#configuring-accelerators-with-optional-dependencies) · [PyTorch installation selector](https://docs.pytorch.org/get-started/locally/)

The following PowerShell commands are target interfaces, executed once the files exist. Lock generation is an implementation step. Reproduction uses the committed lock.

~~~powershell
uv sync --python 3.11 --locked --extra cpu
$pythonExe = Join-Path $PWD '.venv\Scripts\python.exe'
& $pythonExe -m pytest -q
& $pythonExe -m lossy_universe smoke --config configs/smoke.yaml
~~~

#### Exercise every production stage on a tiny fixture

Build `data/synthetic.py:write_fixture()` and `smoke.py:run_smoke()`. Generate 32×32 RGB colour ramps, textures, spirals and asymmetric patches with a fixed seed. Use 16 unique objects per familiar class and four per withheld class, plus one exact duplicate. This gives an expected familiar split of 88 train, 24 validation and 16 test, and a 20% smoke pool with four withheld objects and 20 objects total. Generate a separate fixture with identical pixels and conflicting labels to test quarantine. Choose tiny CNN widths, one training epoch, one seed and budgets 2 and 4. The smoke bank still has enough objects for kNN with k=10.

Use the real stage functions for audit, split, codec pilot, train, bank and thresholds, freeze, encode, score, evaluate, benchmark, and report. Implement a minimal variant of each first. Keep a tiny report and one example card or equivalent source record. Synthetic inputs make failures fast to isolate. Real stage calls exercise schemas, label boundaries and I/O before the large download. The smoke gate tests correctness and full coverage on known inputs. Familiar model quality is measured on Galaxy10 in Phase 3.

#### Verify numerical answers and recovery independently

Use `tests/test_evaluation.py` for the brief’s six-object score fixture and `tests/test_pipeline.py` for the generated images. With two withheld examples and K=2, assert original recall and precision 1, changed recall and precision 0.5, positive loss 0.5, overlap 1, and the threshold false alarm change from 0/4 to 1/4 at 0.79. Check that adding 0.10 to all original scores leaves rank fixed and gives 2/4 false alarms at that same threshold. Add a swap with equal yield and different withheld IDs, a tie using opaque IDs, chance hits 2/3, recall ceiling 1, and zero paired loss on identical scores across all draws. Keep this oracle independent of the trained model.

Add targeted tests for a wrong release hash, a group with conflicting labels, invalid K, duplicate and mismatched IDs, missing score coverage, nonfinite scores, wrong bank digest and interrupted writes. Include a valid final short batch. For PNG require equal dtype, shape and pixels plus independent inference equivalence. Require positive JPEG payload bytes, matching decoded shape, and positive MSE on a deliberately lossy fixture. Failures should identify the stage, the contract, and the relevant receipt or object. Re-run smoke from a fresh output root to check the stable tables and run it again with a matching committed partition to check resume. **Gate (§§3, 9–10, 16).** Pass tests and build the synthetic report locally on CPU with fixture-only inputs. Audit and production commands may then use the same contracts.

### Phase 2. Galaxy10 audit and codec pilot

#### Verify the release and the pixel representation

Implement `data/hdf5.py:inspect_release()` and `read_rgb()` and `data/audit.py:audit_release()`. Download `Galaxy10_DECals_NoDuplicated.h5` from Zenodo record `10845026` into a temporary path, check MD5 `a920094d5e470e3705f4691c0d6dff54`, compute SHA-256, then publish the source as read-only input. Use the recorded SHA-256 for all subsequent stage identity checks. Record actual counts, schema and alignment and validate label IDs 0–9, dtype, shape, range, and channel convention. The documented 17,736 rows and keys describe the standard file. Inspect the selected variant for the actual presence, units and coverage of RA, Dec, pixel scale, redshift and source IDs. Channel provenance and a fixed-gain familiar contact sheet support the RGB assumption. A mismatch stops the core path and calls for a documented pre-freeze conversion decision with an updated claim. [Zenodo v1 files and checksums](https://zenodo.org/records/10845026) · [Galaxy10 author schema](https://astronn.readthedocs.io/en/latest/galaxy10.html)

Read source arrays in bounded contiguous audit blocks and check targeted reads against manifest IDs. Open HDF5 in read-only mode with one handle in the main process. If development justifies workers, create each handle after its process starts. The scorer uses an image-only adapter with the validated image-key configuration. This keeps custody access explicit and supports stable loading on Windows. [h5py read-only file access](https://docs.h5py.org/en/stable/high/file.html)

Use `scripts/fetch_data.ps1 -OutputDir data/raw` as the proposed acquisition command. It downloads the pinned Zenodo file, checks size and MD5 before promotion, and returns the path of an existing verified copy on retry. Keeping this step outside the CLI makes offline reruns possible with a copied, verified input.

#### Resolve identities before assigning roles

Implement `data/identity.py:nominate_pairs()` and `resolve_groups()`. Hash each sample ID from the lower-case release SHA-256, a literal colon, and the decimal HDF5 row. Hash validated contiguous pixel bytes separately. Use exact valid-array hashes and verified source IDs for strong identity evidence. Where coordinates are verified, use a spherical search with a 1 arcsecond initial review radius and test RA wraparound and polar geometry. Use a fixed 64-bit perceptual thumbnail hash at Hamming distance at most four for a visual screen when identity coverage warrants it. Pin grayscale conversion, resize, hash implementation and version. Keep a pair decision log so visual similarity and sky proximity lead to review, with merges based on verified identity or documented shared image content. Inspect multi-edge components for incorrect transitive grouping of adjacent galaxies. Record coordinate and source ID coverage, review decisions, inconclusive candidates, and exclusion reasons.

Use the lexicographically smallest sample ID as the object ID and the lowest valid source row as representative in a consistent group. Quarantine conflicting labels and credible unresolved repeated views. Retain and disclose low-confidence nominations with their disposition. When metadata supports them, register a stricter grouping sensitivity if plausible unresolved repeats could affect enough queue slots to reach the five-point loss scale. This ties the extra work to the study’s practical tolerance. Keep real withheld images, labels and pair reviews in data custody. Model development receives familiar samples and audit feasibility counts.

#### Export deterministic familiar splits

Implement `data/split.py:allocate_strata()` and `write_role_views()`. Order canonical IDs, then shuffle each familiar class with `PCG64(SeedSequence([311, class_id]))`. Split 70/15/15 by largest remainder using integer quotas and ties in train, validation, test order. The custody view keeps familiar test and withheld allocations. The development view carries train and validation for classes 2–9. Reserve classes 0 and 1 for frozen evaluation. Verify disjoint objects and duplicate hashes across roles, every familiar class in each role, one canonical object per eligible group, and a full reconciliation of source rows. Object grouping before stratification preserves independent review slots and prevents repeated views leaking across roles.

#### Choose JPEG rates with familiar validation pixels

Implement `codecs/pillow_codec.py:encode()` and `decode()`, `codecs/quality.py:compare_pixels()` and `codecs/pilot.py:select_recipes()`. Encode each condition directly from its canonical array. Preserve native shape and use PNG level 6, JPEG 4:4:4 (`subsampling=0`), `optimize=False`, `progressive=False` and explicit quality. Pin colour handling and Pillow, JPEG and PNG build versions. The fixed recipe controls isolate the effect of selecting different JPEG quality rates. Confirm effective sampling on saved JPEGs. Test a fresh RGB conversion after decode and equality by pixels for PNG. [Pillow JPEG options](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#jpeg) · [Pillow sampling inspection](https://pillow.readthedocs.io/en/stable/reference/JpegPresets.html#subsampling)

Use at most 16 validation objects per familiar class, up to 128, sampled with seed 729 from sorted IDs. Sweep qualities 15, 25, 35, 45, 55, 65, 75, 85, 90, 95 on the same sample. Select quality endpoints when medians have the expected order. Select the strictly intermediate median closest to their geometric mean, resolving ties by lower quality. For each adjacent pair require a difference of at least 10% of the larger median. This makes the three points distinguishable at validation rates. If the grid fails, inspect the encoder settings and revise the grid on those development IDs. Store selected recipes, validation subset, measured medians, percent gaps, and a contact sheet.

Use floating-point MSE over pixels and channels, PSNR with range 255, and RGB SSIM with `channel_axis=-1`, `data_range=255`, `win_size=7`, `gaussian_weights=False` and `use_sample_covariance=True`. For zero MSE set `exact_match=true` and `psnr_db=null` with reason. Compute actual payload bytes from serialization and account for any required sidecar. A raw 256×256×3 uint8 array represents 196,608 payload bytes. HDF5 download size belongs to acquisition. Pin this SSIM convention so numeric differences reflect images under a common definition. [scikit-image SSIM API](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity)

~~~powershell
$study = 'artifacts/development'
$release = 'data/raw/Galaxy10_DECals_NoDuplicated.h5'
& $pythonExe -m lossy_universe audit --config configs/core.yaml --data $release --study $study
& $pythonExe -m lossy_universe split --config configs/core.yaml --audit "$study/index/audit.json" --study $study
& $pythonExe -m lossy_universe pilot-codec --config configs/development.yaml --split "$study/index/split.json" --study $study
~~~

**Gate (§§4–6, 9, 16).** Require the verified file, reconciled row and group counts, clean split checks, a familiar contact sheet, exact PNG arrays, and three valid, separated JPEG recipes. Measure current free disk, RAM and available accelerator memory for Phase 3. A schema or release problem returns to the audit. A recipe gap returns to the familiar validation sweep.


### Phase 3. Model and detector pilot

#### Train and validate a familiar classifier

Implement `models/inputs.py:fit_normalisation()` and `to_tensor()`, `models/cnn.py:FamiliarCNN` and `models/train.py:train_seed()`. Accumulate original familiar train channel moments in float64, using population standard deviations on values scaled to [0,1]. Pin preprocessing to HWC uint8 → CHW float32 → divide by 255 → channel standardisation. A nonfinite or effectively constant channel returns to audit. Apply random exact 90-degree rotations during training. Use evaluation mode and an inference context for validation and scoring. A common, frozen transform gives compression one route into the model through the decoded pixel values.

Start with the brief’s four conv–batch norm–ReLU–pool blocks of widths 16, 32, 64, 128, global spatial mean, 128-dimensional projection and eight-class linear head. Train from scratch with cross-entropy, AdamW at 0.001, weight decay 0.01, batch 32 and at most 40 epochs. Select the earliest maximum familiar validation macro F1 checkpoint with patience seven. Pin class mapping 2–9 to classifier indices 0–7. A small model and fixed native input size preserve direct comparison and bound the hardware dependency. Add the training majority predictor with ties resolved by class ID, full eight-class macro F1, per-class recall, confusion matrix and curves. Require every frozen checkpoint to beat its majority control and record any class-level weaknesses.

Use training seeds 17, 43 and 101 with independent generators for data order and rotations. Record the seed mapping, elapsed training time, checkpoint epoch, fitting and validation digests, dependency and device fingerprint, and selected weights. Commit each validated epoch atomically with the optimizer, best weights, and random states. A retry with matching inputs can repeat a partial epoch from its last completed boundary. This limits work lost during multi-hour fits. Keep recovery state outside the final seed receipt until fitting and calibration succeed. Use deterministic evaluation settings on the declared target and repeat a fixed slice in separate invocations. Save the inference batch policy and backend settings. Treat a hardware or build change as a new execution provenance and verify numerical equivalence before interpreting a comparison across targets. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.15/notes/randomness.html)

#### Prove the scorer and fixed threshold

Implement `detection/bank.py:build_bank()`, `detection/knn.py:score()` and `detection/ranking.py:rank()` and `fit_threshold()`. From each seed’s original familiar train images, extract the pre-head vector and normalize as `z = h / max(norm(h), 1e-12)`. Persist contiguous features and ordered distinct object IDs, matching the training manifest exactly. Record near-zero norms and reject nonfinite vectors. Hash features, ID order, checkpoint and preprocessing together. Keeping each bank tied to its seed makes the score a comparison to a fixed reference under every encoding.

Start exact search at query chunks of 128 and bank chunks of 2,048. Evaluate all reference distances with the float64 squared-distance identity, clipping negative roundoff to zero. Merge neighbours by computed distance and reference ID. Resolve all ties at the chunk cutoff before trimming and take the square root for the tenth neighbour. Verify distances against direct Euclidean calculations on fixtures and a development slice and verify the same selected IDs and rank tie order under the declared numerical policy. Exact search keeps approximate retrieval error out of the paired measurement. Compute MSP as one minus the maximum stable softmax and store both scorers from the same forward pass. Include random review as a chance control. Rank by descending unrounded score and ascending opaque ID. [Deep nearest neighbours](https://proceedings.mlr.press/v162/sun22d.html) · [Maximum softmax baseline](https://arxiv.org/abs/1610.02136)

Fit one threshold per seed and deterministic scorer on original familiar validation scores. For n scores in ascending order take zero-based index `n − floor(0.05n) − 1` and alarm for `score > threshold`. Require at least 20 familiar validation examples for each core threshold and record the achieved rate. Test ties and values equal to the threshold. Fixed thresholds measure score calibration drift, while top-K queues measure relative rank. Validate both behaviours independently.

#### Rehearse the detector and confirm the compute budget

Implement `evaluation/rehearsal.py:build_proxy_pool()` and `run_rehearsal()`. Temporarily hold out familiar class 7 from proxy normalisation, fitting and bank construction. Split each of the other familiar validation classes deterministically in half for checkpoint selection and proxy queries. Use class 7 validation rows as proxy withheld candidates. Measure original ranking versus chance, paired codec coverage and threshold behaviour. The rehearsal tests whether the approach and data path can support a held-out morphology while keeping both final classes sealed. Train the final eight-class models from fresh initialization. For weak proxy results inspect orientation, class confusion, bank linkage and feature norms on development inputs. Record the diagnosis. If compute rules out the rehearsal, retain the synthetic analysis check and record the omitted evidence.

Use `train --preflight-only` for a short batch trial followed by one representative epoch with validation on the available target. Persist `resource_forecast.json` with epoch wall time, I/O fraction, host and device memory observations, bank and inference time, dtype and device. Use 16 GB of host RAM as the planning target and the measured peak as the allocation criterion. Extrapolate by planned seed count and both plausible early stopping and the 40-epoch cap. Estimate scoring for five conditions × seeds × candidate union size and include room for a retry. Forecast disk from the verified release, environment, checkpoint and feature sizes, measured validation payloads and temporary copies. Check available machine hours through Week 4 before launching all seeds. A compatible accelerator helps fitting, while CPU smoke, audit, codecs and the detector arithmetic remain runnable on a workstation.

~~~powershell
& $pythonExe -m lossy_universe train --config configs/development.yaml --split "$study/index/split.json" --study $study --seed 17 --preflight-only
& $pythonExe -m lossy_universe rehearse --config configs/development.yaml --split "$study/index/split.json" --study $study
foreach ($seed in 17,43,101) {
    & $pythonExe -m lossy_universe train --config configs/development.yaml --split "$study/index/split.json" --study $study --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
}
~~~

**Gate (§§7–8, 10, 14, 16).** Verify every intended seed’s majority comparison, class metrics, repeat inference, exact-search oracle, bank identities and calibration thresholds. Attach the proxy receipt or its omission and record the compute forecast. Repair invalid checkpoints or bindings on development data before freeze. A weak proxy result with valid controls is a limitation to document and carry into the original-queue diagnostic.

### Phase 4. Release candidate and protocol freeze

#### Test the production paths before freeze

Complete the Phase 5 scoring and timing code and the Phase 6 evaluator and case-selection logic on synthetic and familiar-only inputs. Use a small development run with production schemas, recipe and model receipts, a representative batch size and a partial final batch. Rehearse the full label release and recovery sequence. Pin the validated source revision with the protocol. If a fitting or preprocessing code path changed during this work, rebuild the affected development artifacts before freezing. This keeps changes to evaluation logic dependent on fixture and rehearsal evidence. Figure layout and atlas styling can continue in Phase 6 under their own report revision, consuming the frozen result tables.

#### Assemble fixed pools in data custody

Implement `data/pools.py:build_pool()` and `export_scoring_view()`. Include every familiar test object. For integer target percentage p and n familiar objects, set `d = 100 - p` and compute `m = (2*n*p + d) // (2*d)` for exact round-half-up. Allocate `floor(m/2)` disturbed and `ceil(m/2)` merging. Shuffle each withheld class from sorted canonical IDs with `PCG64(SeedSequence([1205, class_id]))`, then take prefixes for 1%, 5% and 10%. Sort each final membership by opaque object ID, verify nesting for available pools, and record exact realized prevalence and subgroup counts. Nesting varies rarity while reusing familiar membership and the same hidden draws. The scenarios share objects and their results should be read as related comparisons.

The 5% pool must contain at least 100 eligible unique objects and both withheld classes. An insufficient class supply yields an explicit unavailable status for the affected secondary scenario and blocks freeze if it affects the primary. Validate each advertised K against its available pool size. Budgets are 25, 50 and 100, with 50 primary. Grouping, membership and ordering are pinned independently of recipes and training seeds.

**Why give the scorer only the union?** The additions between nested pools identify withheld objects by construction. Export the ordered union as `scoring_union.parquet` with `object_id` and `sample_id` and an image-only ID-to-row lookup. Keep scenario membership in custody until score validation. Generate the fixed benchmark sample independently as a label-free input for the timing command. This narrows the brief’s per-pool scoring projection and leaves every planned queue reproducible from the same union scores.

#### Pin every decision that can affect the result

Implement `protocol.py:freeze_protocol()` and `load_protocol()`. Verify the Phase 1–3 receipts. Serialize a canonical JSON payload with sorted keys, stable list order, finite numbers and portable artifact references. Hash it before adding `study_id` and keep volatile execution metadata in run receipts. Pin the release, audited identities and split, ordered pool memberships, scoring and custody file digests, resolved codec settings, model and bank digests, threshold values, software and source revision, evaluation rules, and benchmark and atlas parameters. Test that a change to a material input changes the digest and that moving an intact artifact tree preserves the study ID.

Use a scoring protocol with input references limited to scoring resources. Keep the custody membership and label path in a separate receipt and pin its digest for later verification. Make `evaluate --check-only` validate committed partitions and controls using label-free union inputs. Identical original and PNG order on that union implies identical order on every fixed subset. The evaluator opens the custody file only after these checks. This is a workflow boundary for a local study. Confirm it with schema allowlists, a scorer test using an image-only fixture, and a test that rejects evaluation of uncommitted scores.

Freeze the baseline sign, H1 and H2 statistics, bootstrap algorithm and seed, chance-screen rule, timing comparisons, case selection seed and failure policy. Record development-driven amendments with the observed trigger and what interpretation changes. An interrupted stage or corrupt output can be regenerated under the same frozen inputs. A change to the frozen code or settings produces a new study ID. If it follows inspection of final scores or labels, use exploratory provenance and reserve a fresh holdout for confirmation.

~~~powershell
& $pythonExe -m lossy_universe freeze --config configs/core.yaml --study $study
$protocol = (Get-Content "$study/index/freeze.json" -Raw | ConvertFrom-Json).protocol_path
~~~

**Gate (§§2, 5, 9–11, 16).** Verify the full dry run, protocol digest, approved checkpoints and recipes, ordered pool keys and denominators, and custody boundary. A primary pool, artifact integrity or model validity failure returns to its development stage. If the expected compute exceeds the available allocation, select the pre-freeze fallback in the decision table below and freeze it under its own study designation.

### Phase 5. Paired scoring and systems measurement

#### Encode once and score the frozen union

Use `codecs/run.py:encode_condition()` and `detection/inference.py:score_partition()`. Add an explicit `encode` stage because encoding and distortion depend on condition and object, while inference also depends on seed. Encode the frozen union once per condition and retain encoded blobs by default, their hashes, actual byte lengths and distortion metrics. For `original`, use supplied arrays and the declared raw payload length. The original and each reconstruction use independent codec paths from the same source. A disk-constrained run may regenerate eligible payloads from the pinned recipe and verify the payload digest before scoring. Benchmarking will time actual encode and decode through its own measured paths.

Score `original` and `png` first on seed 17 to detect pipeline failures early. Validate each PNG score partition against that seed’s original as soon as both are available. Use the same ordered IDs, batch boundaries, normalisation and checkpoint per seed across conditions. Compute each seed and condition for the union once and later select pool membership before ranking. Persist one score row for every expected ID. A decode or nonfinite score produces a failed attempt and status details. A dependent core comparison remains incomplete until the partition passes. Retries verify matching committed receipts and recompute the affected partitions. Keep survivor-only diagnostics labelled exploratory with their own denominators.

#### Validate completeness and the lossless control

Use `evaluation/validate.py:validate_score_matrix()`. Compare the full expected key set against scores and encodings, including sample IDs and checkpoint and bank linkage. Verify every PNG round trip is byte-exact at the pixel array level. Check independently computed original and PNG logits and features within `atol=1e-6` and `rtol=1e-5`. Require exact ranks, queue membership and alarm flags. The evaluator then verifies equal metrics. An exact pixel control distinguishes codec damage from implementation or numerical drift. Diagnose any mismatch with a same-device repeat and the first differing object and batch. Treat any required control mismatch as a validity failure.

~~~powershell
$frozen = Get-Content -LiteralPath $protocol -Raw | ConvertFrom-Json
$conditions = @($frozen.codec.required_conditions)
foreach ($condition in $conditions) {
    & $pythonExe -m lossy_universe encode --protocol $protocol --condition $condition --resume
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $condition" }
}
foreach ($seed in $frozen.model.training_seeds) {
    foreach ($condition in $conditions) {
        & $pythonExe -m lossy_universe score --protocol $protocol --condition $condition --seed $seed --resume
        if ($LASTEXITCODE -ne 0) { throw "Scoring failed for $condition, seed $seed" }
    }
}
& $pythonExe -m lossy_universe evaluate --protocol $protocol --check-only
~~~

#### Measure costs at matched workload boundaries

Use `benchmark/timing.py:measure_stage()` and `run_profile()`, `benchmark/memory.py:capture_peaks()` and `benchmark/transfer.py:model_link()`. Freeze up to 256 candidates from the primary pool by seed 821, with the same stable order in all conditions. Use the seed 17 checkpoint and bank by default so timing comparisons share a model and reference set. Use a declared warm-up pass, then five repeats with cyclic condition rotation so each runs in each position. Start with one benchmark CPU thread and pin actual numerical library and Torch thread counts. Record hardware, device, clock and load conditions, batch sizes, sample count, build versions and cache state. Repeated passes and fixed objects let the timing differences be read at a common workload.

| Profile | Scope and checks |
| --- | --- |
| In-memory codec | Time actual encode and decode separately per item. Record bytes, p50 and p95. Mark pass-through components for original. |
| Serial immediate send | Start all conditions at the same source read or supplied array. Time read, encode, decode, preprocessing, device transfer, synchronized inference, scoring and one queue build over the scored set. State which parts are included in each total. |
| Serial stored replay | Start from equivalent per-item files, including contiguous HWC raw RGB for original. Time read through queue and account for one-time encode separately. Declare cache state and reuse if amortizing encode. |
| Batched pipeline | Use fixed batches and score tiles, including the last partial batch. Measure wall time and processed count for throughput. State whether outputs are written. Measure process RSS and GPU allocated peaks on matched passes and record the scope, sampling interval or unavailability. |

Use a monotonic clock, synchronize accelerator work around measured sections, and record whole-path samples. Compute end-to-end quantiles from those samples because component quantiles can come from different items. Measure quality metrics, bootstrap and figure rendering outside service timing. Document the exact workload used for serial totals and any separate per-image measurements.

For each named serial profile use `T_modelled = T_local + 8B/(1e6*b)`, with seconds, actual sent bytes and decimal Mbps `b`. Evaluate 1, 10, 100 and 1,000 Mbps. Compare JPEG to PNG at matched workload and reuse. If JPEG saves `ΔB > 0` bytes and adds `ΔT > 0` seconds, the break-even bandwidth is `8ΔB/(1e6ΔT)` Mbps and JPEG wins below it. Use signed total differences for other cases. Unit-test the brief’s example of 10,000 bytes saved and 4 ms added, which gives 20 Mbps. Whole-pool storage totals and timing-sample estimates use their respective object counts. Modelled transfer curves represent a serial single-link scenario.

~~~powershell
& $pythonExe -m lossy_universe benchmark --protocol $protocol
~~~

**Gate (§§6, 8–9, 12, 16).** Require complete successful seed-by-condition partitions, independent PNG equivalence and per-object byte evidence. Verify timing sample and repeat counts, units, hardware and scope. If a whole timing profile fails, rerun it under a consistent target or mark it unavailable with its reason. A valid paired accuracy comparison can still be reported with the systems coverage gap explicit.


### Phase 6. Evaluation and visual atlas

#### Evaluate the fixed queues and report exact counts

Use `evaluation/metrics.py:evaluate()`, `evaluation/chance.py:random_reference()` and `evaluation/diagnostics.py:compare_rankings()`. Verify the custody table digest and join one-to-one within each pool after Phase 5 validation. For each pool, seed, condition and scorer, form one mixed queue. At each K, report hidden hits over all withheld objects for recall and over K for precision. Report each withheld class’s hits and class denominator within the same queue. Use status and a null value for subgroup denominators of zero. Also report fixed-threshold familiar false positive rate and withheld true positive rate, familiar macro F1 and class recall, and top-K overlap plus counts of withheld objects retained, lost or gained and familiar promotions. A shared review queue represents competition among candidates. Fixed-threshold metrics expose calibration changes separately from that ordering.

For each JPEG on the primary pool compute `loss = mean_seed(Recall@50_original − Recall@50_JPEG)` under kNN. Positive values mean loss. Show all three contrasts and the results for each seed. Use the strong JPEG contrast for H1 and the tolerance of 0.05, or five percentage points. For H2 freeze `abs(mean_seed(ΔRecall@50)) − abs(mean_seed(Δmacro_F1))`, with each delta defined as original minus JPEG. Evaluate macro F1 on familiar test objects with the fixed eight labels. This definition compares the magnitude of two changes averaged over the same fitted seeds. A per-seed absolute change answers a different question about variation, so include each seed’s signed deltas as context. Treat the three H2 contrasts as descriptive unless a simultaneous procedure is declared at freeze.

Show the exact hypergeometric chance distribution for `K` draws from `N` objects with `M` withheld. Print expected hits `K*M/N`, expected recall `K/N`, expected precision `M/N`, discrete 2.5% and 97.5% hit quantiles, and attainable recall `min(K,M)/M`. Flag an original seed as weak when its hit count is at or below the upper chance quantile. Require a majority of original seeds above the upper quantile before describing compressed scores as preserving useful triage. This screen is descriptive on the constructed pool. Report excess over chance and the observed paired changes even when original performance is weak. [SciPy hypergeometric distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.hypergeom.html)

#### Compute paired intervals at the true review cutoff

Use `evaluation/bootstrap.py:paired_intervals()`. For each of 2,000 draws from seed 8401, resample object groups with replacement within each of the eight familiar and two withheld classes at their observed counts. Reuse the exact draw across encodings and model seeds. Rank occurrences by descending score and then ascending opaque object ID and occurrence number, take K, compute counts, and average changes over seeds within the draw. Use the same familiar draws for H2’s macro F1 by computing a weighted confusion matrix. Pin the percentile convention to linear 2.5th and 97.5th percentiles. Paired draws preserve which cutout is being compared, and reranking lets movement around the cutoff affect the interval.

Start with a literal rerank oracle in tests. For the production calculation, sort each unique queue once. In each draw, read multiplicities in rank order, count each tied object’s occurrences together, and take only the occurrences needed to fill K. This yields the same order as explicit occurrence sorting at substantially lower cost. Verify both algorithms on fixtures with tied scores, zero multiplicities, repeated objects crossing the cutoff, and K equal to pool size.

Report the interval as conditional on the sampled objects, fixed stratum sizes and fitted seeds, with the seed range alongside. Record N, M, integer hits, and the recall step of `1/M` for each seed. Express the five-point tolerance in comparable hit counts for the realized pool. Treat an upper endpoint strictly below 0.05 as meeting the tolerance and a lower endpoint strictly above 0.05 as exceeding it. Equality or overlap leaves the tolerance unresolved. Retain exact counts and actual savings for all outcomes. Review pointwise intervals in the context of the three planned rates and the fixed benchmark population.

#### Diagnose movements and package the evidence

For each recipe and seed compare per-object score, rank and membership movements. Store the original cutoff gap `s_K − s_(K+1)` when K is smaller than N, the tie count at the boundary, and the maximum absolute score shift `e`. A gap above `2e` guarantees equal membership under the same scoring rule. Check the kNN distance change against normalized embedding movement with a documented numeric tolerance for the fixed bank. Investigate violations as possible wiring or precision problems. Use rank and score traces to identify candidate competition when recall is stable and the IDs change.

Compute per-recipe, per-group Spearman correlations between reconstruction distortion and absolute score movement. Report sample sizes and unavailable reasons for constant inputs or insufficient observations. Mark exact matches separately and keep comparisons within recipe because repeated objects and rate differences affect pooled associations. Use attained mean bytes per cutout on the primary plot and compute pool-level bits per pixel as eight times total bytes divided by total spatial pixels. Include median and spread and savings against both actual PNG file sizes and raw payload bytes. PNG and original provide paired controls even if the JPEG rate order on the final pool differs from the validation medians.

Implement `reporting/figures.py:build_figures()` and `reporting/atlas.py:build_atlas()` using the frozen `select_cases()` rule. Produce recall versus achieved bytes with per-seed points, original recall as a reference, PNG and the three tested JPEG rates, chance and ceiling. Plot paired loss intervals with the five-point line, queue turnover and rank movement with the cutoff, distortion versus score movement, and grouped timing with a labelled modelled transfer view. Export source tables under `figures/data/` and the summary as `summary.json`. Carry forward the development contact sheet with its provenance. A static local atlas keeps the visual evidence reproducible from the run receipts.

For each presented seed and JPEG recipe, select up to six lost withheld objects, six newly promoted familiar objects, and six stable examples. For moves order by absolute rank shift, then object ID. Define stable as equal membership status and draw from that group with a pinned atlas seed. State the eligible count for each case type, including zero. Add a reproducible lost and gained withheld pair when the recall count is equal and identities changed. Each card links to study, pool, object, seed, scorer and condition. Show same-crop original and reconstruction at identical gain. Compute the pixel difference as the mean absolute RGB channel difference in intensity units and apply one global scale with a labelled clipping limit. Show bytes, PSNR or exact match, cutoff, score change, ranks and nearest familiar references. Mark the two withheld categories with text as well as colour. Include descriptions, alt text, clear focus order if controls are used, and a machine-readable case index. A visual feature on a card supports a description of the cutout. Attribution to a model mechanism requires a separate intervention.

~~~powershell
$labels = (Get-Content "$study/index/freeze-custody.json" -Raw | ConvertFrom-Json).labels_path
& $pythonExe -m lossy_universe evaluate --protocol $protocol --labels $labels
& $pythonExe -m lossy_universe report --protocol $protocol
~~~

**Gate (§§11, 13, 16).** Verify the three primary JPEG rows, seed counts and denominators, paired interval calculations, PNG metric equivalence, chance and ceiling, coverage and timing status, figure source tables and reproducible case selection. An independent recomputation from the committed score tables should match the displayed primary row and one queue. Tables and figures remain available in a minimal report profile with the atlas switched off.

### Phase 7. Reproduction and handoff

Implement `reporting/reproduce.py:verify_case()` and document the workflow in `README.md`. Use a fresh project environment with the committed lock to run smoke. Use the verified release, frozen protocol, exact checkpoint, bank and software fingerprint to reproduce a preselected real card. Regenerate original pixels and encoded payload, compare digests, reconstruct the saved batch containing the example to rerun inference, and recover the displayed ranks from the committed pool score tables. Regenerate a primary table row from complete score partitions. If the Week 6 compute allocation permits, recompute the full original and selected JPEG partitions for that seed into a new output root and compare a whole queue. These checks cover regeneration of a data item, correctness of aggregation and, when run, full paired execution.

~~~powershell
& $pythonExe -m pytest -q
& $pythonExe -m lossy_universe smoke --config configs/smoke.yaml
& $pythonExe -m lossy_universe report --protocol $protocol --verify-case $caseKey
~~~

The case key comes from the atlas case index and binds the pool, object, seed, method and recipe. Ask a second operator to follow the README and record checks in `reproduction.json`. If an independent operator is unavailable, use a clean environment and state who ran the check. Record exact versus tolerance-based matches for numeric evidence. Reproduce payload bytes under the pinned encoder build.

Prepare the course submission with the release audit, scientific and systems methods, tested comparisons, primary and secondary results, protocol ID, limitations and reproduction instructions. Distinguish a complete benchmark with weak or inconclusive evidence from a blocked comparison with a missing validity artifact. If the detector failed development validity, report the measured codec and resource work and the documented bottleneck. A smaller frozen design discloses the exact reductions and supports the paired interpretation for its declared model and seeds. **Gate (§§14, 16–17).** A reader can verify one complete result from the machine-readable outputs, reproduce a real example with the pinned inputs, and run the smoke command locally without downloading Galaxy10.

### Pilot decisions and fallbacks

Use these defaults until Phase 2 or 3 provides the evidence in the third column. Record each chosen value and its reason in the resolved config and carry the selected inputs into the protocol.

| Decision under test | Default and rationale | Change signal and configuration |
| --- | --- | --- |
| Which interpreter and backend can run the project? | Managed Python 3.11, CPU for smoke, stock float32 PyTorch on CPU or compatible CUDA for real fitting. A common lock records resolved package sources. | Try an available supported Python build if 3.11 provisioning or wheel resolution fails. Pass the full CPU smoke and target pilot on that build, then resolve and record `runtime.python`, `runtime.torch_extra`, `runtime.device` and the lock digest. Require matching build or measured equivalence for reproduction. |
| Is object identity supported by the selected file? | Original array hashes, verified IDs and spherical review at 1″ where coordinate metadata supports it. Visual hash nominates lookalikes for audit. | Missing or implausible metadata or large ambiguous clusters warrant an audit evidence review. Record `data.audit.coordinate_keys`, `data.audit.radius_arcsec`, `data.audit.perceptual_hash` and disposition digest. A representation conversion needs a revised common pixel contract and a documented study amendment. |
| Are three JPEG rates distinguishable? | Same validation sample and fixed 4:4:4 parameters. The geometric middle balances multiplicative spacing between measured endpoints. | If endpoint order or 10% adjacent median separation fails, verify encoder arguments and revise `codec.jpeg_quality_grid`. Record all trials and freeze `codec.selected_recipes`. Fixed chroma sampling makes this a comparison of quality levels under one JPEG recipe family. |
| Will the standard model finish? | Widths 16/32/64/128, batch 32, 128-dimensional features, three seeds and native pixels. Repeated seeds expose training variation. | On OOM, halve `model.batch_size` first and rerun a fresh pilot. If the measured forecast with a retry still exceeds available compute, test `model.widths: [8,16,32,64]` at native size on the same familiar roles. If necessary and valid, predeclare seed 17 alone in `model.training_seeds` under a reduced protocol. A narrower CNN limits applicability to the planned architecture. A single seed limits inference about training variation. |
| Can a different loader or distance tile help? | `runtime.num_workers=0` on Windows and chunks 128×2,048 for exact scoring. This bounds open handles and the float64 distance tile is 2 MiB before scratch arrays. | If stage timing shows loading dominating epoch time, compare a small worker count with worker-local handles. If search dominates or approaches memory budget, sweep `detection.query_chunk` and `detection.bank_chunk` with exact-distance and tie tests. Use any new setting only after measured improvement or recovery from memory pressure. An approximate index would add a second source of rank changes and belongs in a separately evaluated design. |
| What if free disk is tight? | One committed encoded payload per object and condition and one feature table per seed and condition. This minimizes repeat encoding and makes the atlas traceable. | Compare measured free space to projected data, lock and caches, payloads, score partitions and temporary writes with headroom for a retry. If capacity is inadequate, select `codec.cache_mode=regenerate` with pinned builds and verified hashes. Keep the PNG and JPEG files needed for the stored replay timing sample. Record the changed I/O and compute cost. |
| Is the CPU fallback a valid study? | CPU uses the same transforms, exact scorers, thresholds and tests. Full coverage and the same pool protect the estimand. | Prefer a compatible GPU for training if the forecast supports access through the planned schedule. Otherwise fit the validated CPU profile, reduce optional runs first, then use the documented reduced model or seed schedule as needed. A failed majority or bank check still blocks scientific scoring. Record `runtime.resource_budget` and `study.designation` before freeze. |
| How much can throughput claims generalize? | One thread for benchmark, one warm-up pass, five rotated repetitions, a fixed seed 17 checkpoint and separate serial and batch profiles. This gives a consistent workload in the course timeframe. | If a pilot shows initialization still in recorded measurements, increase `benchmark.warmup_passes`. If batch timing hits memory pressure, reduce `benchmark.batch_size` consistently before freeze. Record `benchmark.threads`, `benchmark.model_seed`, cache state and actual device. A different target gets a complete new set of profile runs. |
| How are interpretation choices pinned? | Exact chance control, original-minus-JPEG sign, H2 defined on the seed-averaged changes, 2,000 paired draws, and deterministic case selection. This ties plots and uncertainty to declared quantities. | If development shows unstable interval endpoints with 2,000 draws, compare a larger draw count on rehearsal scores and freeze `evaluation.bootstrap_draws` and its seed. Freeze the case sampler seed and a common difference scale in `reporting.atlas` using familiar pilot displays. Any final-outcome-driven selection carries exploratory provenance. |

If the original CNN fails the familiar majority gate, first verify the data and class map, rotations and augmentation, preprocessing, device and checkpoint selection. Use the remainder of Week 3 for a bounded repair on familiar data. If the repair fails, measure codec and I/O costs on familiar validation cutouts and report the detector’s failed gate. This uses a development timing receipt and keeps the locked candidate pools in custody.

~~~powershell
& $pythonExe -m lossy_universe benchmark --config configs/development.yaml --split "$study/index/split.json" --profile codec
~~~

### Extension entry criteria and evaluation

Choose at most one extension after reproducing the required core results, except for the inexpensive shape-feature diagnostic during development. Each extension has a separate profile under `configs/extensions/`, its own run ID, and a link to the baseline protocol. Final-data-guided extensions are exploratory until tested on a fresh pool.

| Extension | Entry and inputs | Change and acceptance evidence |
| --- | --- | --- |
| Four-way score replay | Complete paired scores at a declared rate. Start here if queue turnover needs explanation and the deadline is close. | Add an evaluator replay `R00/R10/R01/R11` for original and compressed scores, with the first digit for familiar candidates and the second for withheld candidates. Rerank at fixed K. Report `R10−R00`, `R01−R00`, `R11−R10−R01+R00` and membership turnover, with paired draws for intervals. Group-aware replay is a diagnosis using evaluator labels. |
| Compressed reference and recalibration | A score shift or recall loss makes representation mismatch worth testing. Use frozen CNN and same-rate compressed familiar train and validation cutouts. | Build a matched bank to score the same compressed queries. Compare original and matched banks with the same query set. Fit a matched validation threshold as its own comparison. Report whether recovery appears in ranking, threshold performance, or both. |
| Preview followed by a lossless fetch | Verified byte and scoring receipts and a shortlist size chosen on development. | Rank all previews, fetch lossless payloads for M candidates with M≥K, and rerank that shortlist. Report all preview bytes plus fetched bytes, shortlist hidden coverage, Recall@50 and measured local time. Compare lossless-all, preview-only and equal-budget random fetch. |
| Classical shape features | CPU bottleneck or a need to inspect an interpretable development baseline. Use display luminance and original familiar train pixels for feature scaling and the bank. | Add rotational asymmetry and concentration with fixed centring, aperture and background rules. Assess ranking and timing on matched pools and bytes and check sensitivity to centring, scale and contamination. Interpret values in the display domain. [Galaxy morphology measurements](https://doi.org/10.1086/421849) |
| Retrain on one encoding | Matched-bank results are available or one moderate-rate training run fits the resource budget. | Train a new model of the declared architecture and seed schedule on matched compressed familiar roles. Score original and compressed queries using the appropriate fixed reference bank. Compare measured recall recovery, compute and memory against frozen baselines. |
| WebP codec comparison | Completed JPEG sweep with overlapping attainable rates on familiar validation. | Add a codec implementation through the shared interface. Match approximate payload sizes on validation and report residual byte mismatch, timings and colour handling. Restrict comparisons to overlapping achieved byte ranges. |
| Faint structure injection | A display-domain feature hypothesis supports a controlled test on familiar development backgrounds. | Add known location, width and contrast with fixed masks, random placements and paired background-only controls. Replicate backgrounds and report regional distortion and paired score changes across the grid. |
| Calibrated FITS cutouts | Verified coordinates, calibrated units and an identified release for a bounded matched subset. | Add a FITS adapter with fixed band, scale, masks, aperture, sky treatment and numeric compression. Compare aperture flux residuals and use uncertainty only where verified noise metadata supports it. Record headers, units and invalid-value handling. [Legacy Surveys products](https://www.legacysurvey.org/dr8/description/#obtaining-images-and-raw-data) |
| New held-out classes or survey field | Core reproduced and the new pool, label provenance and overlap policy can be declared in advance. | Add a separate split and transfer protocol. Repeat identity, pool and chance checks and document depth, survey and training differences. An artefact-rejection study requires labelled artefacts. |

### Acceptance coverage

| Architecture check | Implementation evidence |
| --- | --- |
| Release and schema | Phase 2 verified source receipt, actual HDF5 schema and reconciled audit |
| Integrity of splits and invariance of pools | Phase 2 disjoint group and hash checks, Phase 4 membership and denominator digests, Phase 5 exact key coverage |
| Lossless and JPEG controls | Phases 1 and 2 native pixel and payload checks, Phase 5 independent original/PNG scores and Phase 6 metric parity |
| Model and bank | Phase 3 repeated inference, majority comparison, seed-specific original train bank and brute-force oracle |
| Ranking and statistics | Phase 1 six-object oracle, Phase 3 threshold and rank ties, Phase 6 paired bootstrap and chance controls |
| Fault handling | Phase 1 negative fixtures, Phase 4 label access gate, Phase 5 failed receipts and resume |
| Systems accounting | Phase 5 matched scopes, repeats, hardware, measured bytes and separate transfer calculations |
| Reporting and handoff | Phases 6 and 7 source tables, report and atlas provenance, fresh smoke and real case reproduction |
