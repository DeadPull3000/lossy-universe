# Fresh GZD-8 replication of the MSP review workflow

**26 November 2026 · 400 candidates · 20 withheld · 50 review slots**

The fresh GZD-8 replication **missed the locked original-image utility gate**. MSP retrieved **6, 7 and 7** withheld galaxies. Its paired lower gain bound over shape was **3.00 hits**, and none of the three seeds reached the required eight hits. As preregistered, the JPEG 95 branch closed before compressed scoring. This result limits transfer of the earlier GZD-5 operating point to the newly qualified GZD-8 mixture. [Original utility verdict](evidence/replication/prospective/prospective_utility.json) · [JPEG branch receipt](evidence/replication/policy/prospective_policy.json)

## Cohort design and qualification

The earlier GZD-5 study established a useful MSP operating point and a passing JPEG 95 comparison on its qualified cohort. A new GZD-5 batch of the same size was infeasible. Only **124** eligible rows remained after excluding prior image decisions, and six familiar morphologies had no remaining rows. The GZD-8 core reserve contained **3,198** unused rows and lacked four familiar morphologies. The companion extended volunteer table had 50,438 rows, including **920** without the possible-artifact flag. **138** of those unflagged rows matched exactly one existing morphology mask. They supplied candidates for the four depleted familiar strata. The public core and extended files had disjoint IDs. The analysis uses the companion direct volunteer tables from the same GZD-8 campaign. [GZD-8 volunteer release](https://zenodo.org/records/8360385) · [Allocation and provenance receipt](evidence/replication/plan/pool_plan.json)

The preregistration in commit `391e5a3` fixed the 400/20/50 workload, ten objects in each withheld class and the original GZD-5 operating gates. It retained the DR8 JPEG cutout recipe, direct vote masks, frozen three CNNs, MSP ranking and shape comparator. The familiar pool used the GZD-5 mixture as an allocation target with a 90% metadata cap per stratum and deterministic reallocation only on qualification exhaustion. The smaller supply led to a predeclared minimum of one object per familiar stratum. The design keeps class coverage and leaves the rarest classes too small for subgroup inference. [Locked replication configuration](configs/extensions/gzd8-fresh-replication.yaml)

The one-arcsecond screen included 17,675 Galaxy10 objects, 2,578 previous GZD-8 decisions and pilots, 732 amended GZD-5 decisions including reused initial decisions, and the recorded DR8 endpoint probe. The fresh candidate set had no additional positional matches at this radius. Prior source and pixel digests also entered image qualification. The 441 terminal decisions yielded **400 qualified and selected** objects, with 41 strong CCD-edge rejections. The final pool used 364 core and 36 extended records, all with centred crops. Sixty-five met the historical size flag, compared with 18 in the earlier 400-object GZD-5 cohort. [Frozen protocol](evidence/replication/cohort/external_protocol.json) · [Qualification dispositions](evidence/replication/prospective/qualification_decisions.parquet)

| Morphology | Unused GZD-8 metadata candidates | Initial quota | Frozen quota |
| --- | ---: | ---: | ---: |
| Disturbed | 176 | 10 | 10 |
| Merging | 362 | 10 | 10 |
| Round smooth | 399 | 130 | 131 |
| Intermediate smooth | 1,537 | 104 | 104 |
| Cigar-shaped smooth | 95 | 21 | 21 |
| Barred spiral | 14 | 12 | 11 |
| Tight unbarred spiral | 5 | 4 | 4 |
| Loose unbarred spiral | 4 | 3 | 3 |
| Edge-on without bulge | 11 | 9 | 9 |
| Edge-on with bulge | 733 | 97 | 97 |

Three of the 14 barred-spiral images failed qualification. The resulting shift of one review-pool place to round smooth occurred before detector scoring. The acquisition and evaluation JSON files record the full slot allocation, original score commit and evaluator order.

## Decision rules

At a budget of 50 with 20 withheld objects out of 400, uniform review expects 2.50 hits, with a central 95% random reference of 0–6. Original-image utility requires at least eight hits in two of three seeds and a strictly positive one-sided 95% lower bound for the seed-mean MSP gain over shape. A pass opens only JPEG 95, with the same hit floor and an upper one-sided loss bound of at most one hit. All draws preserve the declared class totals and pair the models and scores across shared objects. The 4,000 draws estimate uncertainty conditional on the three fitted seeds and this pool. [Decision design](configs/extensions/gzd8-fresh-replication.yaml)

## Original-image results and policy decision

| Score at 50 reviews | Hits at seeds 17, 43 and 101 | Mean hits | Mean precision | Mean Recall@50 |
| --- | --- | ---: | ---: | ---: |
| Uniform review expectation | 2.50 expected per queue | 2.50 | 5.00% | 12.50% |
| Shape kNN | 1, 1, 1 | 1.00 | 2.00% | 5.00% |
| Pooled CNN kNN | 7, 9, 9 | 8.33 | 16.67% | 41.67% |
| MSP | 6, 7, 7 | 6.67 | 13.33% | 33.33% |

| MSP review queue | Disturbed hits of 10 | Merging hits of 10 | Exact uniform probability of at least this many total hits |
| --- | ---: | ---: | ---: |
| Seed 17 | 3 | 3 | 2.756% |
| Seed 43 | 3 | 4 | 0.677% |
| Seed 101 | 3 | 4 | 0.677% |

All 400 exact PNG pixel controls passed. Shape features were measurable for 10,317 familiar training images and all 400 queries. MSP's mean gain over shape was **5.67 hits**, with a **3.00-hit** lower bound. Two seeds exceeded the central random range. Their seven hits still fell short of the separate eight-hit operating floor. The pooled kNN comparator had higher observed yield and reached eight hits in two seeds. That finding is descriptive because MSP was locked as primary. The only JPEG 95 comparison allowed under this protocol was conditional on the MSP gate, so there are **zero compressed score partitions** for this replication. [Scores and full ranks](evidence/replication/prospective/review_ranks.parquet) · [Withheld IDs by seed and morphology](evidence/replication/verification.json)

The earlier GZD-5 original MSP queues found 11, 11 and 9 at the same prevalence and review budget. The fresh GZD-8 cohort differs in familiar allocation and image-size mix. Lower observed GZD-8 yield leaves the contributions of morphology mixture, cutout properties and other population differences unresolved. The JPEG 95 retention and matched timing findings apply to the tested GZD-5 workflow.

**Fresh study ID** `c4501137728194431bfe01b6758473b4875b1e58f2f45f56664a3063c568c016`.

## Reproduce from the archive

Verify the replication ZIP against its sidecar. Then extract it and use the locked CPU environment to recount the frozen scores and gate without downloading images or model checkpoints. Set `$replicationZip` to the absolute path of the ZIP and `$cpuPython` to the executable in the locked CPU environment.

```powershell
& $cpuPython ./scripts/verify_course_evidence.py --archive $replicationZip
& $cpuPython ./scripts/verify_gzd8_replication.py --output artifacts/replication_recount.json
```

The replay independently sorts all nine original-image queues, recalculates the paired draws, checks per-morphology review IDs, and verifies the conditional JPEG branch. The chronology links each seed score commit to the frozen inference IDs and the evaluator. A full inference rerun uses the original DR8 cache and frozen workstation model artifacts. [Evidence index](evidence/index.json) · [Recount receipt and hit IDs](evidence/replication/verification.json)
