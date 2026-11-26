const motion = matchMedia("(prefers-reduced-motion: reduce)");
const select = (query) => document.querySelector(query);
const all = (query) => [...document.querySelectorAll(query)];

function make(tag, content, className) {
  const element = document.createElement(tag);
  if (content !== undefined) element.textContent = content;
  if (className) element.className = className;
  return element;
}

async function load(file) {
  const response = await fetch(new URL("../data/" + file, import.meta.url));
  if (!response.ok) throw new Error("Evidence unavailable");
  return response.json();
}

function table(caption, headers, rows) {
  const wrapper = make("div", undefined, "table-box");
  const node = make("table");
  node.append(make("caption", caption));
  const header = node.createTHead().insertRow();
  for (const value of headers) {
    const heading = make("th", value);
    heading.scope = "col";
    header.append(heading);
  }
  const body = node.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of row) {
      const cell = tr.insertCell();
      if (value instanceof Node) cell.append(value);
      else cell.textContent = value;
    }
  }
  wrapper.append(node);
  return wrapper;
}

function caseReplay(data) {
  const buttons = all("[data-encoding]");
  const card = select("#catalogue-card");
  const inside = select("#slot-47");
  const outside = select(".landing-target");
  const fallback = select(".hero-fallback");
  const cutoff = select(".cutoff-line");
  const place = {original: inside, jpeg: outside};
  const names = {original: "Original RGB", jpeg: "JPEG 15"};
  let active = "original";
  let transfer = null;
  let flash = null;
  let cutoffCue = null;
  if (data.review_slots !== 50 || data.states.original.rank !== 47 || data.states.jpeg.rank !== 360
      || data.states.original.hits !== 3 || data.states.jpeg.hits !== 5 || !data.objects?.length) {
    throw new Error("Case replay differs from the verified archive");
  }
  function stopMotion() {
    transfer?.cancel();
    flash?.cancel();
    cutoffCue?.cancel();
    transfer = null;
    flash = null;
    cutoffCue = null;
  }
  function renderQueue() {
    if (!fallback.open) return;
    const state = data.states[active];
    const content = data.objects.filter((row) => row.condition === state.condition).map((row) => [
      row.rank, make("code", row.object_id), row.morphology, row.withheld ? "Withheld" : "Familiar",
    ]);
    select("#case-queue-table").replaceChildren(table(names[active] + " · complete ordered top 50",
      ["Rank", "Frozen object ID", "Morphology", "Cohort role"], content));
  }
  function show(next) {
    if (active === next) return;
    const state = data.states[next];
    const before = card.getBoundingClientRect();
    stopMotion();
    active = next;
    const inQueue = state.rank <= data.review_slots;
    const status = inQueue ? "In the review queue" : "Outside the review queue";
    select("#hero-rank").textContent = state.rank;
    select("#hero-hits").textContent = state.hits;
    select("#hero-status-text").textContent = status;
    select("#hero-status").classList.toggle("is-out", !inQueue);
    for (const button of buttons) button.setAttribute("aria-pressed", String(button.dataset.encoding === next));
    inside.classList.toggle("slot-selected", inQueue);
    card.classList.toggle("outside-card", !inQueue);
    place[next].append(card);
    if (!motion.matches && typeof card.animate === "function") {
      const after = card.getBoundingClientRect();
      transfer = card.animate([
        {transform: "translate(" + (before.left - after.left) + "px," + (before.top - after.top) + "px)"},
        {transform: "none"},
      ], {duration: 460, easing: "steps(10, end)"});
      flash = select("#lens-glint").animate([{opacity: 0}, {opacity: 1, offset: .23}, {opacity: 0}],
        {duration: 285, easing: "steps(4, end)"});
      cutoffCue = cutoff.animate([{filter: "none"}, {filter: "drop-shadow(0 0 4px #a8f0c1)", offset: .52}, {filter: "none"}],
        {duration: 460, easing: "steps(5, end)"});
    }
    select("#encoding-announcement").textContent =
      names[next] + ". Rank " + state.rank + ". " + status + ". " + state.hits + " withheld hits in 50 reviews.";
    renderQueue();
  }
  window.addEventListener("resize", stopMotion, {passive: true});
  motion.addEventListener("change", stopMotion);
  fallback.addEventListener("toggle", renderQueue);
  for (const button of buttons) {
    button.disabled = false;
    button.addEventListener("click", () => show(button.dataset.encoding));
  }
}

function renderMembership(data) {
  const buttons = all("[data-seed]");
  const details = select("#membership-table").closest("details");
  const orderToggle = select("#rank-order");
  const trays = select("#membership-trays");
  let active = data.seeds[0];
  function mini(label, hits, rows) {
    const box = make("div");
    const legend = make("div", undefined, "mini-label");
    legend.append(make("strong", label), make("span", hits + " hits"));
    const grid = make("div", undefined, "mini-tray");
    grid.setAttribute("aria-hidden", "true");
    for (const row of rows) {
      const state = row.status !== "retained" ? "changed" : row.withheld ? "withheld" : "familiar";
      const tile = make("span", undefined, "mini-card " + state);
      tile.title = "Rank " + row.rank + ", " + row.morphology + ", " + row.status;
      grid.append(tile);
    }
    box.append(legend, grid);
    return box;
  }
  function show(animateChanges = false) {
    const rows = data.rows.filter((row) => row.seed === active.seed);
    const original = rows.filter((row) => row.condition === "original");
    const jpeg = rows.filter((row) => row.condition === "jpeg_mild");
    if (original.length !== 50 || jpeg.length !== 50) throw new Error("Partial queue");
    const jpegById = new Map(jpeg.map((row) => [row.object_id, row]));
    const gained = jpeg.filter((row) => row.status === "gained");
    let replacement = 0;
    const aligned = original.map((row) => jpegById.get(row.object_id) ?? gained[replacement++]);
    trays.classList.toggle("tray-updated", animateChanges);
    trays.replaceChildren(mini("Original RGB", active.original_hits, original),
      mini(orderToggle.checked ? "JPEG 95 · ranked" : "JPEG 95 · aligned", active.jpeg_hits, orderToggle.checked ? jpeg : aligned));
    select("#membership-summary").textContent =
      "Seed " + active.seed + " · " + active.overlap + " shared · " + active.lost + " lost · " + active.gained + " gained";
    for (const button of buttons) button.setAttribute("aria-pressed", String(Number(button.dataset.seed) === active.seed));
    if (details.open) {
      const rowEntries = (source) => source.map((r) => [r.rank, make("code", r.object_id), r.morphology, r.status]);
      const wrapper = make("div", undefined, "queue-tables");
      wrapper.append(table("Original RGB · ranked", ["Rank", "Object ID", "Morphology", "Membership"], rowEntries(original)),
        table("JPEG 95 · ranked", ["Rank", "Object ID", "Morphology", "Membership"], rowEntries(jpeg)));
      select("#membership-table").replaceChildren(wrapper);
    }
  }
  show();
  details.addEventListener("toggle", () => show());
  orderToggle.disabled = false;
  orderToggle.addEventListener("change", () => show(true));
  for (const button of buttons) {
    button.disabled = false;
    button.addEventListener("click", () => {
      const next = Number(button.dataset.seed);
      if (active.seed === next) return;
      active = data.seeds.find((row) => row.seed === next);
      show(true);
    });
  }
}

function drawTiming(data) {
  const summary = data.summary;
  const rangeMin = Math.floor(summary.min_gain_ns / 1e8) / 10 - .1;
  const rangeMax = Math.ceil(summary.max_gain_ns / 1e8) / 10 + .1;
  const place = (ns) => ((ns / 1e9 - rangeMin) / (rangeMax - rangeMin) * 100) + "%";
  const chart = make("div", undefined, "paired-chart");
  chart.setAttribute("aria-hidden", "true");
  const axis = make("div", undefined, "pair-axis");
  axis.append(make("span", rangeMin.toFixed(1) + " s"), make("span", "PNG minus JPEG 95"), make("span", rangeMax.toFixed(1) + " s"));
  chart.append(axis);
  for (const seed of [17, 43, 101]) {
    const row = make("div", undefined, "pair-row");
    const rail = make("div", undefined, "pair-track");
    const line = make("span", undefined, "pair-median");
    line.style.setProperty("--x", place(summary.median_gain_ns));
    rail.append(line);
    summary.pairs.filter((pair) => pair.seed === seed).forEach((pair, i) => {
      const dot = make("span", undefined, "pair-point");
      dot.title = "Pair " + pair.pair + " · " + (pair.gain_ns / 1e9).toFixed(3) + " s";
      dot.style.setProperty("--x", place(pair.gain_ns));
      dot.style.setProperty("--y", 4 + i * 4 + "px");
      rail.append(dot);
    });
    row.append(make("span", String(seed)), rail);
    chart.append(row);
  }
  const values = summary.pairs.map((r) => [r.seed, r.pair, (r.png / 1e9).toFixed(3),
    (r.jpeg_mild / 1e9).toFixed(3), (r.gain_ns / 1e9).toFixed(3)]);
  select("#timing-plot").replaceChildren(chart, table("All paired gains in seconds · dashed line is the overall median",
    ["Seed", "Pair", "PNG (s)", "JPEG 95 (s)", "Gain (s)"], values));
}

const zoom = select("#zoom-toggle");
zoom.disabled = false;
zoom.addEventListener("click", () => {
  const magnified = select("#cutout").classList.toggle("zoomed");
  zoom.setAttribute("aria-pressed", String(magnified));
});

load("case.json").then(caseReplay).catch(() => { select("#case-error").hidden = false; });
const observer = new IntersectionObserver((entries) => {
  if (!entries.some((entry) => entry.isIntersecting)) return;
  observer.disconnect();
  load("studies.json").then((data) => {
    renderMembership(data.gzd5);
    drawTiming(data.timing);
  }).catch(() => { select("#membership-error").hidden = false; });
}, {rootMargin: "280px"});
observer.observe(select("#results"));

const chapterMotion = new IntersectionObserver((entries, viewport) => {
  for (const {isIntersecting, target} of entries) {
    if (!isIntersecting) continue;
    target.classList.add("arrived");
    viewport.unobserve(target);
  }
}, {threshold: .18});
all("[data-pixel-arrival], [data-draw-bars]").forEach((element) => chapterMotion.observe(element));
