# GZD-5 MSP delivery timing

**26 November 2026 · Controlled workstation comparison**

JPEG 95 reached the top-50 review queue **11.32 seconds sooner at the median** than PNG on the frozen GZD-5 MSP workload. It was faster in **all 12 measured pairs** and met the decision rule locked in commit `6a16411`. The two conditions used the same 400 cutouts, three fitted Intel Arc models, batch size 32, and paced IPv4 loopback at 100 Mbps and 30 ms RTT. [Locked config](configs/extensions/gzd5-msp-transport.yaml) · [Raw timing and request traces](evidence/msp-transport/msp_transport.json)

## Workload and timing boundaries

Each pass opened one private TCP connection, requested all 400 candidate IDs in canonical order, and read and encoded the same committed RGB source on demand. The sender prepared the complete serial response before sending it. The receiver waited for the framed response, decoded batches, ran the frozen CNN and computed maximum-softmax unfamiliarity (MSP) from logits. This route uses no kNN search, reference-bank scoring or refetch. It measures request start through top-50 ranking. Listener and connection setup, checkpoint setup and audit-only payload hashes are outside the primary clock.

Each seed ran one startup pair and four measured pairs. Policy order alternated within seed. Startup pairs are retained separately, and the OS file cache was unmanaged. The rule called for median PNG-minus-JPEG gain of at least 0.50 seconds and JPEG faster in at least nine of the 12 measured pairs. All pair gains observed were between **11.08 and 11.63 seconds**. [Commit and environment receipt](evidence/msp-transport/run_manifest.json) · [Independent paired recount](evidence/msp-transport/verification.json)

| Frozen model seed | Median paired gain | Observed pair range | Faster JPEG pairs |
| --- | ---: | ---: | ---: |
| 17 | 11.30 s | 11.08–11.35 s | 4 of 4 |
| 43 | 11.32 s | 11.18–11.63 s | 4 of 4 |
| 101 | 11.38 s | 11.11–11.54 s | 4 of 4 |
| All seeds | 11.32 s | 11.08–11.63 s | 12 of 12 |

## Where the observed difference came from

| Measured median, 400 cutouts | PNG | JPEG 95 |
| --- | ---: | ---: |
| Request start through ranked queue | 16.853 s | 5.577 s |
| Request start through last byte | 12.815 s | 2.491 s |
| Sender source read, encode and frame assembly | 8.170 s | 0.815 s |
| Sender paced write | 4.614 s | 1.642 s |
| Receiver decoding | 1.942 s | 0.991 s |
| Preprocessing, CNN inference and logits transfer | 2.115 s | 2.112 s |
| MSP and finite-logit validation | 3.11 ms | 2.91 ms |
| Queue ranking | 0.60 ms | 0.54 ms |
| Connection setup | 2.91 ms | 2.40 ms |

The request-to-last-byte measurement contains sender work. The stage medians use overlapping boundaries and separate aggregation, so they do not sum to the whole-pass median. Sender read and encode was the largest measured stage difference. The nominal line-rate difference from application bytes alone was **2.97 seconds**. Inference was effectively unchanged, and including connection setup left the median paired gain at **11.317 seconds**. [Raw stages and paired comparisons](evidence/msp-transport/msp_transport.json)

| Application bytes per complete response | PNG | JPEG 95 |
| --- | ---: | ---: |
| Encoded images | 57,632,430 | 20,507,618 |
| Request and response framing | 14,403 | 14,403 |
| Application total | 57,646,833 | 20,522,021 |

The receiver retained the complete compressed response per pass. Peak allocated XPU tensor memory was **294.09 MB** in every measured pass for both codecs, with the resident model included. Process peak RSS was **1.61 GB** across the run. It is a lifetime high-water mark. The application totals exclude TCP/IP headers. [Resource and byte evidence](evidence/msp-transport/msp_transport.json)

## Ranking and evidence checks

The receiver decoded actual PNG payloads. The 400 PNG outputs matched the qualified RGB pixels, and PNG payload digests stayed identical across passes. Every received JPEG payload digest matched the corresponding prospective JPEG 95 digest. An independent replay matched **all 12,000 recorded MSP scores exactly** and independently sorted the full candidate lists to match **all 30 ordered top-50 queues**, including startup. Both codecs kept the frozen per-seed counts of **11, 11 and 9** withheld objects. [Verification receipt](evidence/msp-transport/verification.json)

These timings apply to immediate serial encoding and the tested single-host workstation link. A pre-encoded or streamed service changes the measured work, and a remote service adds contention, network variation and protocol overhead. This run measured the same prospective GZD-5 detector and cutouts as the payload study. The earlier 100 Mbps result compared JPEG 95 against preview plus refetch on GZD-8 with pooled kNN and remains unresolved. Testing retrieval on a new set of galaxies is a separate question.

## Verify the supplement

The supplement contains the committed report, config, benchmark source, raw timing and independent verification receipt. The expected source is `Lossy_Universe_Followup_Submission.zip` with SHA-256 `cdbe60031e87e7726652032ad51ae76021353f5ff25c54d713d665b658ff61c9`. Keep the supplement with its checksum sidecar. Use the locked CPU environment with PyArrow and point `$courseArchive` to that source ZIP. From the extracted supplement, use these commands to verify the ZIP and reproduce the proof.

```powershell
& $cpuPython ./scripts/verify_course_evidence.py --archive $supplementZip
& $cpuPython ./scripts/verify_gzd5_msp_transport.py --timing evidence/msp-transport/msp_transport.json --archive $courseArchive --output artifacts/verified_msp_transport.json
```

The verifier reads receipts and saved scores locally. A full new timing run uses the original workstation inputs and frozen XPU environment. Run ID `2da3adf975316d2f6379481c9bb1f4e34a0cda8eaa5defba920903cdaabe9641`.
