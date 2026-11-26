# Lossy Universe | Presentation build prompt

Give this entire file to the slide-building model. The numerical evidence is included below. To reproduce the website art and show the real image pair, also provide the repository's `site/assets/` folder or the portable `Lossy_Universe_Website.zip`. The ZIP contains the site, source receipts and evidence packages. The hosted exhibit is owner-only. Supply files directly when the presenter, model or audience has a different account.

## Brief for the slide-building model

You are the presentation designer and technical editor for a Machine Learning Systems final project. Build **Lossy Universe | The 50th Slot**, an animated 16:9 research talk for an audience that understands ML evaluation and systems benchmarking. Assume an **8–9 minute talk**, with **12 main slides** and four optional backup slides. Use the project name and course on the cover. Keep presenter and institution fields editable if those details are unavailable.

Open with one galaxy crossing a 50-slot review boundary. Use that example to introduce the experimental question, then show exactly what the tested GZD-5 policy preserved, what its delivery path saved, and where the fresh GZD-8 experiment stopped. The talk is about prioritizing candidates for human review. In this study, a withheld object has a disturbed or merging morphology that was held out of model fitting.

Deliver an editable deck, a readable still version, and speaker notes. PowerPoint is the default if you can generate and verify native click builds, shape motion and timings. Where the target tool cannot render an effect, use successive click-through still states and document the substitution in a build sheet. A runnable browser deck is an option if the presenter chooses that format. Include the SVG and PNG source assets used and a cue manifest with slide, click number, target ID, duration, easing and still-state description. Make the main presentation usable offline. Include verified links or local source filenames in notes. Put a short source label on each empirical slide.

## Website design to carry into the deck

Use the art direction from the updated exhibit. On a 1920 × 1080 canvas, start with roughly 100 px side margins, 72 px top and bottom margins and a 12-column grid. Use a narrow chrome strip for study, scorer and condition when scope matters. Leave generous space around a single central comparison. Dark observatory panels alternate with editorial lavender pages. Frames have square corners, thin inner rules, flat brass edges and a shallow, hard mauve offset shadow. Use yellow sparingly at the point of action or emphasis.

| Role | Website token | Use |
| --- | --- | --- |
| Lavender paper | `#F5EEF8` | Main slide background |
| Light mauve and mauve | `#EEDDF0`, `#E5CBE7` | Cards, chapter bands and alternate backgrounds |
| Plum ink | `#261833` | Body text, titles and labels on yellow |
| Deep mauve | `#61446B` | Rules, hard offsets and secondary text on light panels |
| Observatory night | `#1D1731`, `#241934` | Title, rank tray and stopped-gate panels |
| Night text | `#F3E8F5`, `#C9B8D4` | Primary and secondary text on dark panels |
| Warm yellow and brass | `#FFDF7D`, `#DBB45F`, `#AB751C` | Selected encoding, catalogue card, data emphasis and frame trim |
| Mint | `#A8F0C1` | Rank-50 edge, retained withheld tiles and the steady telescope glint |
| Peach | `#FFBEAD` | Outside-queue card, replacement hatching and closed-branch label |

Set display headings in **Instrument Serif**, body in **Instrument Sans**, and ranks, scopes, chart ticks and timing in **IBM Plex Mono**. Use approximately 62–84 pt for the cover, 44–56 pt for slide titles, 24–32 pt for body text and 17–22 pt for projected chart labels. Move long IDs, hashes and derivations to the notes. Bundle the supplied fonts where the format permits or verify installed equivalents on the presenting machine. Keep all chart text and numbers editable. Pair color with labels, silhouette, shape or hatching. Check text and marks against their actual light and dark backgrounds.

### Art and custom SVGs

- Reuse `site/assets/observatory.png` at its native **320 × 144** aspect ratio. It depicts a lavender night sky, warm yellow stars and moon, rose dome, mint telescope and tiny attendant. If the file is missing, redraw it on an integer pixel grid with the same composition. Scale in integer multiples with nearest-neighbour sampling where feasible. Label the hero scene “Illustrated observatory.”
- Reuse the three transparent **64 × 44** sprites `pixel-galaxy.png`, `pixel-relay.png` and `pixel-archive.png` for the real-pixels, timing and evidence chapters. Use them at 2× or 3×. A closed observatory shutter can be a separate **32 × 32** sprite, drawn from mauve slats with a small peach lock. Keep the shutter closed throughout.
- Use custom SVGs for charts, the tray, card, rank cutoff, break, lens glint, workflow and gate. Name animation targets with stable IDs. Use integer viewBoxes, opacity, translated groups and simple clip paths. Keep axes, labels and comparison text in editable slide objects above the graphics if the deck format rasterizes SVG text. Add descriptive alt text to analytical figures. Treat chapter ornaments as decorative.
- Draw `review-tray.svg` with `viewBox="0 0 640 250"`. Place **50** outline rectangles in five rows of ten, reading left to right. Use slot top-left `(12 + 56·column, 16 + 28·row)`, zero-based indices, with 48 × 20 rectangles. Slot 47 is column 6, row 4 at **(348, 128)**. Put the mint `review-cutoff` at y=155 and the labelled `rank360-anchor` at **(468, 189)**. Reserve the space below the line for a double-slash break and “Ranks 51–359 omitted.” Position a single clipped-corner `catalogue-card` group at either anchor. Use two plum strokes or an internal square glyph so the card remains recognizable after its fill changes.
- Define a separate `cutoff-glint.svg` as a 16 × 16 integer-pixel cross centered on the telescope lens. For reusable data artwork, create `method-flow.svg`, `retention-summary.svg`, `payload-bars.svg`, `paired-gains.svg` and `utility-floor.svg`. Put each bar or dot series in its own group so that each can be revealed independently. Keep the underlying SVG geometry at its final measured positions.
- Use the real cutout PNGs for the evidence slide. The canonical display assets are `site/assets/cutout/original.png`, `reconstruction.png` and `difference.png`. `measured-jpeg15.jpeg` is the exact **3,448-byte** bitstream behind the reconstruction. PNG derivatives are presentation evidence. Credit **Legacy Surveys / D. Lang (Perimeter Institute)** using the project credit in the evidence index. If the research images are missing, keep the measured labels and show matching, clearly labelled placeholders until the real files are supplied.

```svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 250"
     shape-rendering="crispEdges">
  <!-- Generate 50 outlined rectangles inside tray-slots using the grid above. -->
  <g id="tray-slots" fill="#352542" stroke="#665071"/>
  <path id="review-cutoff" d="M12 155H572" stroke="#A8F0C1" stroke-width="2"/>
  <path id="rank-break" d="M18 175L12 187M26 175L20 187" stroke="#FFBEAD" stroke-width="2"/>
  <rect id="rank360-anchor" x="468" y="189" width="48" height="20"
        fill="#352542" stroke="#FFBEAD" stroke-dasharray="3 2"/>
  <g id="catalogue-card" transform="translate(348 128)">
    <path id="card-fill" d="M1 1H42L47 6V19H1Z" fill="#FFDF7D"/>
    <path d="M11 7H36M11 12H29" stroke="#261833" stroke-width="2"/>
  </g>
</svg>
```

### Animation language

Use presenter clicks for substantive builds. On entrance, allow one brief decorative movement per chapter. Hold the sky and background steady. Avoid looping, strobing, automatic slide advance, camera zooms and motion applied to text-heavy tables. For web playback, scope all optional motion under `prefers-reduced-motion: no-preference` and offer an instant build mode. In the low-motion still deck, include persistent comparison states and label both states visibly.

| Cue | Trigger and timing | Behavior |
| --- | --- | --- |
| Catalogue card transfer | Presenter click, 460 ms, 10 steps | Move the same card from the rank-47 slot to the rank-360 pocket. Update encoding, rank, status and queue hit count atomically at click time. Display only the two measured rank values. The travel path is schematic. |
| Telescope and cutoff | Same click | A single 285 ms lens pulse in four steps, with a restrained 460 ms mint emphasis on the cutoff in five steps. |
| Chapter sprite | On arrival, once, 480 ms in six steps | Move a few integer pixels up and settle. Keep illustrations clear of labels and data. |
| Familiar replacement cue | Next click, 520 ms in five steps | Pulse only the outlined peach/hatch targets for clearly identified familiar queue replacements. Keep retained marks fixed. |
| Bar and dot reveals | Presenter click, bars 570 ms in 12 steps, dots 360 ms in five steps | Reveal shapes with a clip or opacity. Keep endpoint labels, axis and scale fixed. Put dots at measured coordinates from the start. |
| Between slides | Hard cut, or a subtle fade of up to 160 ms | Use a hard cut for the closed-gate slide and the still version. |

If wrapping the SVG in HTML, use `steps(n, end)`. In a native deck, use several discrete positions or a short click build faithful to these states. Preserve a static, readable final composition for every slide. If using click-through duplicates, treat them as builds of one logical slide in the notes and keep the reporting PDF at one page per logical slide.

## Main slide script

### 01 — Lossy Universe | The 50th Slot · 15 s

- **On slide:** “Lossy Universe” / “The 50th Slot” / “Machine Learning Systems final project.” Opening question “Where does this galaxy go when you compress the image?”
- **Visual and cue:** Yellow moon and rose dome in the original observatory sprite on a night panel, with an amber rule and mint accent. Reveal the question and give the telescope one brief glint. Leave the rank tray for slide 02.
- **Speaker note:** “We tested how image compression changes which galaxies a model sends to a human reviewer, and how much that codec choice changes delivery cost.”

### 02 — One galaxy fell from rank 47 to 360 · 50 s

- **On slide:** “Galaxy10 · p05 · seed 17 · pooled kNN · 2,327 candidates · 116 withheld · top 50.” Original RGB state **47 · In the review queue · 3 withheld hits in the top 50**. JPEG 15 state **360 · Outside the review queue · 5 withheld hits in the top 50**. Show “One candidate's rank” and “Whole queue's withheld hits” as distinct labels.
- **Visual and cue:** Place the instrument at right and the readout at left. On click use the catalogue-card transfer and lens/cutoff cues. Hold both endpoint numbers in a small static state strip beneath the tray when the build completes. The still version shows both states side by side.
- **Speaker note:** “This individual withheld candidate dropped out even as the queue's total rose. All candidates compete for the same 50 positions. The same Galaxy10 comparison moved from 8 to 2 hits for seed 101 and from 3 to 3 for seed 43.”
- **Source:** `site/data/case.json`, `galaxy10-queues.csv` and atlas case 21.

### 03 — Inspect the actual cutout · 35 s

- **On slide:** Three equal panels labelled **Original RGB · rank 47**, **JPEG 15 reconstruction · rank 360**, **Absolute RGB residual · 0–32 levels per channel**. State “Same 256 × 256 crop and display stretch.” Include the image credit and a small `Atlas case 21` source tag.
- **Visual and cue:** Place the small galaxy sprite outside the evidence panels. First show the image pair. On click reveal the residual. Optionally append matching nearest-neighbour insets centered on the same pixel coordinate, with an identical crop and magnification. Keep the zoom rectangular and synchronized between panels. For the residual, keep the existing PNG and the same fixed per-channel legend.
- **Speaker note:** “The residual shows differences in displayed red, green and blue values. The model and all candidates' scores determine rank. This image pair illustrates the input change for the candidate we just followed.” Object ID for notes `458e13f3f3e9c22c89a43da223e53eb3c1118e2356f7e08e02be6eecbe918a1b`.
- **Source:** `site/data/cutout-manifest.json` and `site/assets/cutout/`.

### 04 — Fifty reviews make ranking an operating decision · 50 s

- **On slide:** “Withheld = disturbed and merging morphologies held out of model fitting.” Show `256 × 256 RGB → encode/decode → frozen CNN → unfamiliarity score → top 50 → human review`. Include a small split in the scoring stage for **pooled kNN** and **maximum-softmax unfamiliarity (MSP)**.
- **Visual and cue:** Render the pipeline as squared SVG stages, with short click reveals for the codec stage and review boundary. Show “PNG pixel-exact control” as a small annotation, with the original decoded RGB as the scientific reference.
- **Speaker note:** “The audited Galaxy10 release contained 17,675 cutouts. CNNs trained on eight familiar morphologies at seeds 17, 43 and 101. Pooled kNN scores distances to the tenth nearest normalized familiar embedding. MSP is one minus the maximum softmax probability. A hit is a withheld object among the 50 selected. Recall@50 divides that count by the number of withheld objects in that pool. The three seeds are fitted models evaluated on the same objects within a cohort.” Scope the kNN hero to Galaxy10 and the prospective MSP gate to GZD-5 and fresh GZD-8.
- **Source:** `COURSE_REPORT.md`, data and controlled comparison, and `src/lossy_universe/detection.py`.

### 05 — JPEG 15 also reduced recall on an earlier transfer pool · 40 s

- **On slide:** **5.75% → 1.15% Recall@50** and **97.47% less encoded payload than PNG**. Label the conditions “Original RGB” and “JPEG 15” and scope the slide to **earlier GZD-8 · 2,327 candidates · 116 withheld · pooled kNN · three seeds**.
- **Visual and cue:** Use a zero-based comparison on a 0–8% axis. Reveal the JPEG 15 mark on click and then the paired loss annotation **4.60 percentage points**, with paired 95% interval **1.44–7.76 pp**. Place the payload note below the chart with its own comparison label.
- **Speaker note:** “The original hit counts were 7, 5 and 8; JPEG 15 produced 0, 2 and 2. This earlier transfer used a different pool, scorer and JPEG setting from the fresh replication presented later. The recall denominator was 116 withheld objects.”
- **Source:** `COURSE_REPORT.md`, independent GZD-8 transfer; `site/data/historical-transfer.json`.

### 06 — GZD-5 passed the original-image screening gate · 50 s

- **On slide:** **400 candidates · 20 withheld · 50 reviews**. For seeds 17, 43 and 101, show MSP hits **11, 11, 9**, mean **10.33**; shape baseline **4, 4, 4**, mean **4.00**; uniform expectation **2.50**. Annotate **+6.33 mean hits over shape** and **one-sided 95% lower bound +2.33 hits**.
- **Visual and cue:** Reveal three yellow MSP bars against labelled marks for shape and uniform expectation, then the mint **8-hit floor**. Use a common zero baseline for the seed charts on slides 06 and 10, with a range of 0–12 hits. Show the two gate conditions as compact badges after the chart.
- **Speaker note:** “The preregistered utility gate required at least eight hits in two of three seeds and a strictly positive one-sided 95% lower bound on mean gain over shape. MSP cleared both conditions, opening the JPEG 95 policy test. The uniform expectation is 50 × 20 ÷ 400.”
- **Source:** `FOLLOWUP_REVIEW.md`, prospective outcome; `site/data/gzd5-utility.json`.

### 07 — What survived · 50 s

- **On slide:** **31 / 31 original withheld hit occurrences retained** after JPEG 95. **14 disturbed · 17 merging**. Show **11 / 11 / 9** before and after at seeds **17 / 43 / 101**. Put **49 / 48 / 49 of 50** in a labelled full-queue-overlap row. Add “4 familiar replacements across the three queues.”
- **Visual and cue:** Build a large yellow 31/31 on a mauve night panel, with mint marks for retained hits and peach hatching for replacements. Reveal the retention first and cue only the familiar changes on the next click. If using actual aligned trays, join each seed's original and JPEG 95 rows by object ID from `gzd5-queues.csv`, using original rank order for aligned positions. With aggregate data alone, use a labelled count diagram and avoid positioning specific objects.
- **Speaker note:** “An occurrence is an object's inclusion in a particular fitted seed's queue. An object can recur across seeds. The JPEG queues kept the 8-hit floor in all three seeds. All 31 observed occurrences were retained, and the paired one-sided 95% upper bound was 0.33 lost hits against a one-hit margin. The paired bound is conditional on this cohort and the fitted models.”
- **Source:** `FOLLOWUP_REVIEW.md` and `site/data/gzd5-hit-membership.csv`, `gzd5-queues.csv`, `gzd5-policy.json`.

### 08 — What it cost | Encoded bytes · 35 s

- **On slide:** **64.42% fewer encoded image bytes**, with **57,632,430 PNG** versus **20,507,618 JPEG 95** and a small label “400 matched GZD-5 cutouts · one full encoded payload.”
- **Visual and cue:** Zero-based horizontal SVG bars with plum/mauve PNG and yellow JPEG 95. The JPEG bar is approximately **35.58%** of the PNG bar length. Reveal the bars in place with a stepped clip; show the measured totals as stable labels.
- **Speaker note:** “The difference is 37,124,812 encoded image bytes. Both codecs encode the same qualified RGB inputs. Each timed request also carries 14,403 bytes of application framing, reported separately in the timing receipt.”
- **Source:** `FOLLOWUP_REVIEW.md`, `MSP_SYSTEMS_REPORT.md` and `site/data/gzd5-policy.json`.

### 09 — What it cost | Time to a ranked queue · 65 s

- **On slide:** **11.32 s median paired gain** and **JPEG 95 faster in 12 / 12 measured pairs**. Below that, show separate medians **16.853 s PNG** and **5.577 s JPEG 95**. Add “400 GZD-5 cutouts · same frozen MSP models · one host · 100 Mbps · 30 ms RTT · serial encode on request.”
- **Visual and cue:** Three dot-strip rows for seeds 17, 43 and 101, with four measured dots per row. Use the timing table below and plot `PNG seconds − JPEG 95 seconds` on a labelled local axis such as 10.9–11.8 s. Add a labelled dashed median at **11.32 s**. Reveal the dots by seed and keep measured coordinates fixed. Place the pixel relay at the end of the scope line.
- **Speaker note:** “The paired gain is the median of 12 within-pair differences. The PNG and JPEG medians summarize their own runs. Gains ranged from 11.08 to 11.63 seconds. The measured path starts at the request and ends at the ranked queue, excluding connection setup. Sender read and encode showed the largest stage difference. The receiver computes MSP from CNN logits on this path. The timing is for serial on-demand encoding on one workstation.”
- **Source:** `MSP_SYSTEMS_REPORT.md`, `site/data/msp-pairs.csv` and `msp-delivery.json`.

### 10 — Where it stopped | Fresh GZD-8 · 65 s

- **On slide:** **6 / 7 / 7 original-RGB MSP hits**, seed order **17 / 43 / 101**, against an **8-hit floor in two seeds**. Include **+5.67 mean hits over shape**, a **one-sided 95% lower bound of +3.00**, and **“JPEG 95 · not run”** with **“Utility floor missed.”** Scope **fresh GZD-8 · 400 candidates · 20 withheld · 50 reviews**.
- **Visual and cue:** Dark mauve background, three original-image marks and a clearly labelled mint floor. Use the same scale as slide 06. Reveal the original marks and then emphasize the closed shutter and status. Keep the shutter closed. Show the JPEG outcome using text and the shutter only, with zero compressed data marks. In data and the cue file encode `jpeg95_hits: null`.
- **Speaker note:** “The gain-over-shape condition passed and the absolute hit floor failed. The preregistered stop therefore produced zero compressed score partitions. The GZD-8 set differed in familiar allocation and image-size mix. Those differences describe the cohorts and leave causes unresolved. The higher observed pooled-kNN comparator was descriptive because MSP was preregistered as primary.”
- **Source:** `GZD8_REPLICATION_REPORT.md`, `site/data/gzd8-utility.json` and `gzd8-stop.json`.

### 11 — Check screening utility before optimizing delivery · 35 s

- **On slide:** Three paired conclusions. **Ranking can move** — one Galaxy10 candidate went 47 → 360 at JPEG 15. **A useful queue can survive compression on a tested cohort** — GZD-5 JPEG 95 retained 31/31 hit occurrences. **Original-image utility sets the boundary** — fresh GZD-8 MSP missed the 8-hit floor. Use a short scope label on each card.
- **Visual and cue:** Three labelled cards in a mauve-to-night band. Reveal the cards one at a time with a short square wipe, then hold all three. Repeat the tray, mint retained notch and shutter motifs as small SVG icons. Keep the data labels visible.
- **Speaker note:** “Start with a useful original-image queue on the intended cohort. Then test actual retained membership, encoded bytes and the real request-to-ranking path together. The results support candidate triage within those tested conditions.”
- **Source:** `COURSE_REPORT.md`, `FOLLOWUP_REVIEW.md`, `MSP_SYSTEMS_REPORT.md` and `GZD8_REPLICATION_REPORT.md`.

### 12 — Trace the evidence · 20 s

- **On slide:** Four labelled release links **Original study and Atlas**, **Follow-up membership and payloads**, **Matched MSP delivery**, and **Fresh GZD-8 replication**. Include a link labelled “The 50th Slot exhibit” and “Questions.”
- **Visual and cue:** Pixel archive sprite, pale mauve paper and yellow links. Give the sprite one short entrance; leave the evidence links and filenames steady. Use the hosted link for the owner and source paths or the portable bundle for a classroom handoff.
- **Speaker note:** “The release archives are checksummed and include replay instructions. The research stop is recorded in the replication receipt. The full evidence index also provides the actual case images, ordered queue tables and paired timing values.”
- **Source:** `site/evidence/`, `site/data/releases.json`, `DEMO.md` and `LOSSY_UNIVERSE_WORK_LOG.md`. Exhibit `https://lossy-universe-50th-slot.purehutch128.chatgpt.site/`.

## Backup slides

### A1 — Historical Galaxy10 outcomes by seed

Use a static table. Scope **Galaxy10 p05 · pooled kNN · 2,327 candidates · 116 withheld · top 50**. The frozen central 95% uniform reference was **0–6 hits** and the mean expectation was **2.49**. Only one original-image fitted seed exceeded that range. A separate one-sided 5% exact test uses a six-hit threshold; keep the two rules separately labelled. Mean original Recall@50 was **4.02%**. Original familiar mean macro F1 was **74.59%** and JPEG 15 was **62.33%**. These two measures use different evaluation targets. Source `COURSE_REPORT.md`.

| Encoding | Seed 17 | Seed 43 | Seed 101 | Mean hits |
| --- | ---: | ---: | ---: | ---: |
| Original RGB / exact PNG control | 3 | 3 | 8 | 4.67 |
| JPEG 95 | 3 | 3 | 8 | 4.67 |
| JPEG 55 | 3 | 3 | 4 | 3.33 |
| JPEG 15 | 5 | 3 | 2 | 3.33 |

### A2 — Why the two systems comparisons have separate conclusions

Use two parallel columns with scope in the headings. **Prepared exact kNN** matched **36,855** frozen scored rows, including neighbor IDs, distances, ranks and alarms. On **256 Galaxy10 queries**, seed 17, batch 1, whole-pass median went **11.10 s → 5.11 s**, or **2.17×** using the frozen full-sort oracle and prepared exact path. **Earlier GZD-8 preview + refetch** used **256 cutouts**, pooled kNN, **22 PNG refetches**, **6 final slots**, **100 Mbps** and **30 ms RTT**. Eight matched pairs per execution mode gave median within-pair JPEG 95 minus refetch **+0.35 s serial** (observed −1.50 to +3.99 s) and **−0.15 s streamed** (−4.10 to +2.00 s). The speed ordering remained unresolved. Attribute the main-deck **11.32 s** to the separate GZD-5 MSP comparison. Keep both columns static. Sources `FOLLOWUP_REVIEW.md`, `site/data/exact-search.json`, `refetch-summary.json`.

### A3 — What was controlled and what changed across cohorts

Use a short matrix and two click reveals. First reveal the common decisions, then cohort differences. Both prospective cohorts used **400 candidates, 20 withheld, 50 review slots, 3 fitted seeds**, identical utility-gate rules and **4,000 paired class-stratified uncertainty draws**. GZD-5 JPEG 95 had a same-budget preservation condition with an upper loss bound of at most one hit. Fresh GZD-8 stopped at the original gate. Before original scoring, the GZD-5 plan changed from 520/26 to 400/20 when acquisition could no longer fill a familiar quota. The amendment kept the review budget and decision thresholds. Fresh GZD-8 combined **364 core** and **36 extended** volunteer records and screened prior positional, source and pixel matches. The historical size flag was met by **18 GZD-5** and **65 fresh GZD-8** images. The data do not identify a causal explanation for the utility gap. Sources `FOLLOWUP_REVIEW.md` and `GZD8_REPLICATION_REPORT.md`.

### A4 — Paired timing values and artifact lookup

Use the 12 timing rows as a projected 3-decimal table or two columns of six. Keep exact source precision in notes or a supplied CSV. Include the evidence revisions in speaker notes. All values are seconds and pairs are ordered by seed and pair. On slide 09 use the individual gain rows, then round the headline separately.

| Seed | Pair | PNG | JPEG 95 | Gain |
| --- | ---: | ---: | ---: | ---: |
| 17 | 1 | 16.8480096 | 5.4962551 | 11.3517545 |
| 17 | 2 | 16.838161 | 5.4954187 | 11.3427423 |
| 17 | 3 | 16.5940724 | 5.5157737 | 11.0782987 |
| 17 | 4 | 16.7843743 | 5.5175269 | 11.2668474 |
| 43 | 1 | 16.9075112 | 5.729559 | 11.1779522 |
| 43 | 2 | 17.478411 | 5.8522959 | 11.6261151 |
| 43 | 3 | 17.1752441 | 5.7732037 | 11.4020404 |
| 43 | 4 | 16.7712397 | 5.5428214 | 11.2284183 |
| 101 | 1 | 17.0575224 | 5.5846232 | 11.4728992 |
| 101 | 2 | 17.3852426 | 5.8473802 | 11.5378624 |
| 101 | 3 | 16.8042702 | 5.694451 | 11.1098192 |
| 101 | 4 | 16.8573806 | 5.5685713 | 11.2888093 |

| Release | Frozen revision | SHA-256 |
| --- | --- | --- |
| `Lossy_Universe_Final_Submission.zip` | `2183bda` | `313a6a076598bfa8311a754c4584aa9e179ffc6acbd48a697c97a643d5b8f228` |
| `Lossy_Universe_Followup_Submission.zip` | `8ed7dd8` | `cdbe60031e87e7726652032ad51ae76021353f5ff25c54d713d665b658ff61c9` |
| `Lossy_Universe_MSP_Systems_Supplement.zip` | `b54e2a2` | `ae83c41471b57f3af0a92cc2890419c2f5d4f75c01545a33caa53100ed3b73c8` |
| `Lossy_Universe_GZD8_Replication.zip` | `6c655e9` | `98888b4af0f80de567bbbcdd72e34a9a7122ef1395595ea23e3569d5c2d0baeb` |

## Build acceptance checks

1. Confirm a single persistent card passes a tray of exactly 50 slots on slide 02. The visible states are 47 with three withheld hits and 360 with five withheld hits. The still version retains both measured snapshots.
2. Validate crop, zoom, credit and residual legend against the image manifest. Preserve the original PNG evidence and measured JPEG bitstream in their supplied forms.
3. Reconcile slide 07 to **14 + 17 = 31** and overlaps **49 / 48 / 49**. Label the hit counts as repeated occurrences across fitted queues.
4. Recompute the encoded-byte ratio and 12 within-pair gains. The displayed **11.32 s** must come from the median of paired differences. Plot original utility counts and actual paired timings only.
5. Confirm the earlier GZD-8 JPEG 15 transfer and fresh GZD-8 original-MSP stop use separate cohort and codec labels. Verify fresh JPEG 95 is tagged “not run” with a null measure.
6. Render the entire deck, inspect at normal projection size, and play through every click in the target presentation app. Verify fonts, contrast, step states, defined reading order and links. Confirm still and reduced-motion views remain readable when animations are unavailable. Report any animation substitutions and source assets still needed.
