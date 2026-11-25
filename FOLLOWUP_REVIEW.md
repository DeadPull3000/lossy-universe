# Lossy Universe follow-up and submission guide

**26 November 2026 · Machine Learning Systems final project**

On the prospectively qualified GZD-5 cohort, maximum-softmax unfamiliarity (MSP) found an average of **10.33 withheld galaxies in 50 reviews**, compared with **2.50** expected from uniform review and **4.00** for the shape baseline. The cohort contained **400 candidates, including 20 withheld**, so the reviewer saw 12.5% of the candidates. JPEG 95 passed the locked one-hit loss bound, retained every original withheld hit in the observed queues and used **64.42% fewer encoded bytes than PNG**. The separate GZD-8 JPEG 15 experiment showed a drop from **5.75% to 1.15% Recall@50** with pooled kNN. Prepared exact search accelerated the measured Galaxy10 kNN workflow. The 100 Mbps loopback runs left the faster delivery policy unresolved. These results refer to distinct workloads. [Evidence index](evidence/index.json) · [Frozen studies and methods](COURSE_REPORT.md)

## Read the submission

The course package contains this guide, the evidence tables, the source for the replay and a local HTML atlas. Start with the membership result below, then open the atlas for the historical Galaxy10 cases and the source index for study IDs, configuration digests and reproduction commands. The work log covers the original research through the prior verified ZIP. [Atlas](atlas/index.html) · [Evidence index](evidence/index.json) · [Original work log](LOSSY_UNIVERSE_WORK_LOG.md)

## Prospective outcome and exact membership

The original gate required at least eight withheld hits in two of the three seeds and a positive one-sided 95% lower bound on MSP gain over shape. It passed with a mean gain of 6.33 hits and a lower bound of 2.33. For a uniform 50-slot queue on the same 400 objects and 20 positives, the exact probability of at least eight hits is 0.134%. Each fitted seed uses the same objects. [Locked design](configs/extensions/r5-prospective-gzd5-amended.yaml) · [Original decision and per-seed chance reference](evidence/completion/prospective/prospective_utility.json)

| Original score | Hits in seeds 17, 43 and 101 | Mean hits | Mean precision | Mean Recall@50 |
| --- | --- | ---: | ---: | ---: |
| Uniform review expectation | 2.50 expected per seed | 2.50 | 5.00% | 12.50% |
| Shape kNN | 4, 4, 4 | 4.00 | 8.00% | 20.00% |
| Pooled CNN kNN | 9, 11, 7 | 9.00 | 18.00% | 45.00% |
| MSP | 11, 11, 9 | 10.33 | 20.67% | 51.67% |

| Seed | Disturbed retained of 10 | Merging retained of 10 | Withheld lost or gained | Full-queue overlap of 50 |
| --- | ---: | ---: | ---: | ---: |
| 17 | 5 | 6 | 0 / 0 | 49 |
| 43 | 6 | 5 | 0 / 0 | 48 |
| 101 | 3 | 6 | 0 / 0 | 49 |

The replay joined full-precision original and JPEG 95 MSP scores by seed and object and sorted by descending score, then by object ID. All **31 original withheld hit occurrences** survived, including 14 disturbed and 17 merging occurrences. The four replacements were all familiar. The 31 counts are occurrences across fitted queues that share objects. The membership table records exact kept, lost and gained IDs, union sizes, denominators and both category rows. Zero withheld replacements explain why there is no changed-withheld atlas card for this comparison. For an example with actual withheld turnover, see the historical Galaxy10 seed-43 diagnostic. [Membership and hashed IDs](evidence/followup/tables/gzd5_hit_membership.csv) · [Membership panel](evidence/followup/figures/gzd5_membership.png) · [Historical turnover](COURSE_REPORT.md#exploratory-jpeg-15-queue-replay)

Both codecs have 400 payload records. PNG decoded pixel-exactly, so its score reference reuses original scoring. JPEG 95 was decoded and rescored using the frozen models. The joint score table covers all 2,400 seed-by-condition rows and records the common 256 × 256 × 3 model shape. The paired one-sided 95% upper bound was **0.33 lost hits**, against a margin of **one hit**. One hit is five recall points on this cohort. The bound conditions on the fitted models and class counts and uses 4,000 paired object draws. [Paired score rows](evidence/followup/tables/paired_msp_scores.parquet) · [Codec payload rows](evidence/followup/tables/gzd5_payloads.csv) · [JPEG verdict](evidence/completion/policy/prospective_policy.json)

| Encoded payload | Total bytes | Mean bytes per cutout |
| --- | ---: | ---: |
| PNG | 57,632,430 | 144,081 |
| JPEG 95 | 20,507,618 | 51,269 |
| Saved | 37,124,812 | 92,812 |

## Cohort provenance and score chronology

The GZD-5 plan initially required 520 objects and 26 positives. At 180 terminal decisions, the round-smooth stratum had 83 qualified and 23 unattempted against a quota of 108. The most it could attain was 106. The amendment kept the 50 reviews and both decision gates, reduced the cohort to 400 and the positives to 20, and allowed deterministic familiar-quota reallocation on exhaustion. The review fraction changed from a planned 9.62% to 12.50%. The two config hashes, immutable journal snapshots, amended inference and custody digests, score-input receipt, score manifests, evaluator event and JPEG verdict are in the replay. [Initial design](configs/extensions/r5-prospective-gzd5.yaml) · [Amendment](configs/extensions/r5-prospective-gzd5-amended.yaml) · [Full chronology](evidence/followup/tables/prospective_chronology.json)

| Committed milestone on 25 November 2026 | Time in India |
| --- | --- |
| Initial cohort plan | 17:17:19 |
| Image-only amendment, binding the initial terminal journal | 17:32:44 |
| Amended cohort freeze | 17:44:49 |
| Label-free pixel stage with PNG control | 17:46:22 |
| First original seed score commit | 17:46:52 |
| All three original score receipts indexed | 17:47:03 |
| Evaluator commits the original-image gate after opening custody | 17:47:30 |
| JPEG policy decision | 17:56:40 |

The stages carry UTC timestamps in their manifests. The acquisition journals carry a run ID and terminal image dispositions without per-request clock times. The adjacent committed stages and journal digests establish their order relative to scoring. Catalogue labels were available for sampling. The inference projection supplied IDs and pixels, and the evaluator opened custody after original score commitment. The replay hashes both the parsed designs in canonical JSON and the YAML with normalized line endings, so Git checkout settings leave those fingerprints stable. [Chronology and content hashes](evidence/followup/tables/prospective_chronology.json)

| Selection and provenance | GZD-8 | GZD-5 |
| --- | --- | --- |
| Direct volunteer table | `gz_desi_gzd8_volunteer_core_catalog.parquet`, Zenodo 8360385 v1.0.1, `dr8_id` | `gz_decals_volunteers_5.parquet`, Zenodo 4573248 v0.0.2, `iauname` |
| Parent table rows / metadata eligible | 54,716 / 5,776 | 253,286 / 856 |
| Within one arcsecond of Galaxy10 | 20 | 4,105 |
| Additional prior-use controls | 20 pilot IDs excluded before acquisition | Screened 2,579 prior GZD-8 records and probe positions with zero additional removals, then rejected prior source and pixel digests during image qualification |
| Terminal / strong CCD edge / qualified | 2,558 / 230 / 2,328 | 732 / 326 / 406 |
| Qualified but unselected | 1 intermediate-smooth galaxy | 3 disturbed and 3 merging galaxies |
| Selected / historical size flag | 2,327 / 524 (22.5%) | 400 / 18 (4.5%) |

The two exact source tables contain volunteer responses. The GZD-8 release also distributes a separate automated prediction table. Both label mappings use the campaign-C vote masks, require more than ten votes in each of the smooth/featured and merging branches and retain a single unambiguous class. The disturbed rule requires major disturbance fraction greater than 0.5 or minor fraction greater than 0.7, and merger fraction below 0.2. The merging rule requires merger fraction greater than 0.7. The familiar branches add class-specific vote-count and fraction checks. The code and vote fields record every rule. [GZD-8 release](https://zenodo.org/records/8360385) · [GZD-5 release](https://zenodo.org/records/4573248) · [Exact label rules](scripts/audit_volunteer_pool.py)

Model images in both cohorts came from the Legacy Surveys DR8 colour JPEG endpoint, using a catalogue-centred 512-pixel `grz` frame at 0.262 arcsec per native pixel. Images above 17,500 smoothed foreground pixels were bicubically resized to 256 × 256. Other images were centre-cropped. A nonuniform input and fewer than three channel-pixel responses above 2.2 under the vertical Sobel rule were required. The historical size flag marks more than 3,000 foreground pixels after smoothing and Otsu thresholding. The 9.0% and 44.5% rejection shares describe the logged, quota-driven acquisition funnels. The per-class feature quantiles describe display brightness, foreground-pixel count and nominal sampling. Angular extent requires a separate measurement. [Legacy Surveys DR8 images](https://www.legacysurvey.org/dr8/description/#obtaining-images-and-raw-data) · [Provenance](evidence/followup/tables/cohort_provenance.json) · [Per-class attrition](evidence/followup/tables/cohort_attrition.csv) · [Dispositions](evidence/followup/tables/terminal_dispositions.csv) · [Feature quantiles](evidence/followup/tables/image_feature_quantiles.csv)

## Same-score comparisons at matched review fractions

This descriptive replay uses the original saved scores and the nearest integer budget with half-up rounding. Withheld prevalence is about 5% in the three pools. Matching 50 of 2,327 gives 9 of 400. Matching 50 of 400 gives 291 of 2,327. At 50 slots, recall ceilings are 43.10% on the larger pools and 100% on GZD-5. The source table includes exact observed-tail probabilities, class counts, precision and recall for each seed. [All 36 score and budget rows](evidence/followup/tables/matched_budget_replay.csv)

| Original cohort | Budget | Fraction reviewed | Expected uniform hits | Central random upper endpoint | Pooled kNN hits | MSP hits |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Galaxy10, 116 / 2,327 withheld | 50 | 2.15% | 2.49 | 6 | 3, 3, 8 | 6, 8, 7 |
| GZD-8, 116 / 2,327 withheld | 50 | 2.15% | 2.49 | 6 | 7, 5, 8 | Unavailable |
| GZD-5, 20 / 400 withheld | 9 | 2.25% | 0.45 | 2 | 3, 4, 3 | 4, 3, 2 |
| Galaxy10, 116 / 2,327 withheld | 291 | 12.51% | 14.51 | 22 | 37, 36, 34 | 21, 24, 30 |
| GZD-8, 116 / 2,327 withheld | 291 | 12.51% | 14.51 | 22 | 24, 30, 31 | Unavailable |
| GZD-5, 20 / 400 withheld | 50 | 12.50% | 2.50 | 6 | 9, 11, 7 | 11, 11, 9 |

MSP's retrospective gain over pooled kNN on GZD-5 at 50 slots was 1.33 hits, with a paired central 95% interval from **−1.67 to +4.00**. At nine slots, pooled kNN had the higher observed mean. The prospectively tested claim compares MSP with shape at 50 slots. The common-score replay illustrates how the budget changes the comparison, with pool composition and image qualification still in play. The cached GZD-8 external score partitions contain pooled and class-normalized kNN. MSP would require a new external score pass. [Scores and unavailable combinations](evidence/followup/tables/followup_review.json)

The historical Galaxy10 H1 result stays under the original five-point loss margin even though the RGB queue averaged only 4.67 hits. The historical H2 table contains six pointwise contrasts across the two scorers and three rates. Four intervals span zero and both JPEG 15 intervals are wholly below zero. The GZD-8 JPEG 15 pooled kNN loss was 4.60 points, with paired 95% interval 1.44 to 7.76. [Historical H1 and H2](COURSE_REPORT.md#retrieval-and-classification) · [GZD-8 transfer](evidence/external-transfer/external_transfer.json)

### Alarm volume and yield on GZD-8 JPEG 15 queries

| Bank and validation encoding | Mean total alerts | Mean withheld alerts | Pooled precision | Mean seed precision |
| --- | ---: | ---: | ---: | ---: |
| Original bank and original validation | 1,386.67 | 69.33 | 5.00% | 5.03% |
| Original bank and JPEG validation | 1,140.33 | 57.33 | 5.03% | 5.06% |
| JPEG bank and original validation | 60.67 | 2.33 | 3.85% | 2.96% |
| JPEG bank and JPEG validation | 642.00 | 41.33 | 6.44% | 6.37% |

The calibration input switch reduced the familiar alarm rate by 10.60 points with the original bank and increased it by 24.53 points with the JPEG bank. The lowest-volume cell exceeded 50 mean alerts and had lower precision than the uniform review prevalence. Pooled precision sums alerts before division, and mean seed precision averages three seed ratios. The matrix describes transfer sensitivity at a variable alarm volume. [Alarm yield and volume](evidence/followup/tables/gzd8_alarm_yield.csv)

## Systems results by workload

| Workload and measurement boundary | Batch | Full sort | Prepared exact | Speed ratio |
| --- | ---: | ---: | ---: | ---: |
| Galaxy10 cached embeddings, normalization through kNN ranking | 1 | 14.68 s | 2.43 s | 6.05× |
| Galaxy10 cached embeddings, normalization through kNN ranking | 32 | 1.39 s | 0.46 s | 3.01× |
| Galaxy10 native RGB reads through synchronized Arc CNN, kNN and queue | 1 | 11.10 s | 5.11 s | 2.17× |
| Galaxy10 native RGB reads through synchronized Arc CNN, kNN and queue | 32 | 3.83 s | 2.56 s | 1.50× |

Both timing lanes used 256 queries, a 10,318-row bank, seed 17 and four numerical threads. Each lane was timed separately. The equivalence replay covered all 36,855 rows across the frozen matrix and matched distances, neighbour IDs, ranks and alarms. At batch 32, the Python and registered NumPy peak was 14.47 MB for full sort and 2.77 MB additional above 10.73 MB of resident prepared arrays for prepared search. Native BLAS workspace lies outside the trace. The GZD-5 JPEG policy ranks MSP directly from logits. The original utility run also computed kNN for its comparator. These timings quantify the older kNN workflow. [Search timing source](evidence/followup/tables/exact_search_timings.csv) · [Search panels](evidence/followup/figures/exact_search_timings.png)

The separate GZD-8 transport trace used 256 cutouts, pooled kNN, 22 online PNG refetches and a final six-slot queue. Across eight pairs per execution mode at 100 Mbps and 30 ms RTT, the median within-pair JPEG 95 minus refetch difference was **+0.35 s serial** (−1.50 to +3.99) and **−0.15 s streamed** (−4.10 to +2.00). The separately computed policy medians favoured refetch in both modes. All 36 traces, including warmups, reconciled. The wire application bytes imply an ideal serialization difference of approximately 0.53 s at the nominal line rate. The observed ordering remains unresolved once compute, shortlist barriers and cache variation enter the single-host pass. [Paired differences](evidence/followup/tables/transport_paired_differences.csv) · [Timing dot plot](evidence/followup/figures/transport_pairs.png) · [Earlier streaming timings](COURSE_REPORT.md#matched-streaming-follow-up)

## Reproduce the release

The shareable files are the follow-up ZIP, its `.zip.sha256` sidecar and verification receipt in the repository's `artifacts/course-handoff` directory. Keep them together. This guide's evidence and atlas links open from the extracted ZIP. From the repository root, verify the package against its sidecar.

```powershell
& ./.venv/Scripts/python.exe ./scripts/verify_course_evidence.py --archive artifacts/course-handoff/Lossy_Universe_Followup_Submission.zip
```

From a fresh extraction, install the locked CPU dependencies once, then run the offline checks.

```powershell
uv sync --locked --extra cpu --python 3.11
$pythonExe = Join-Path $PWD '.venv/Scripts/python.exe'
& $pythonExe -m lossy_universe smoke --config configs/smoke.yaml --output-root artifacts/clean-smoke
& $pythonExe ./scripts/replay_queue.py --ranks evidence/evaluation/ranks.parquet --summary atlas/summary.json --output artifacts/offline-replay
& $pythonExe ./scripts/verify_research_completion.py
& $pythonExe ./scripts/audit_followup_review.py --output artifacts/followup-replay
```

The last two checks should recount nine prospective queues and 4,000 draws, replay 36 timing traces, then reconstruct nine membership rows, 36 budget rows, 16 timing pairs and the 13-event chronology. Full real-image score regeneration requires the original frozen runtime, images, checkpoints and banks. The release verification receipt records the operating system actually used. [Core replay instructions](DEMO.md#replay-the-queue-from-the-course-archive)

## Decisions for a later study

The follow-up closes the submission and cached-analysis items. A replication would target a named population and a declared number or fraction of review slots with enough fresh objects in both morphologies. It would precommit acquisition and fallback rules, both gates and class-level retention reporting. A separate systems study would time original PNG and JPEG 95 with the actual MSP workflow, fixed identities, explicit delivery mode, and matched cache and timing boundaries. The existing loopback result already gives the paired evidence for the current refetch question. [Revision plan](Lossy_Universe_Implementation_Plan.md)
