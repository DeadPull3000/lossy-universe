const root = new URL("../", import.meta.url);
function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function downloadLink(label, path) {
  const link = node("a", label);
  link.href = new URL(path, root);
  link.download = "";
  return link;
}

async function assemble(item, status) {
  if (!globalThis.crypto?.subtle) throw new Error("Checksum verification requires HTTPS or localhost.");
  const output = new Uint8Array(item.bytes);
  let offset = 0;
  for (const [i, part] of item.parts.entries()) {
    status.textContent = "Retrieving part " + (i + 1) + " of " + item.parts.length;
    const response = await fetch(new URL(part.file, root));
    if (!response.ok) throw new Error("A download part could not be reached.");
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (bytes.length !== part.bytes || offset + bytes.length > output.length) throw new Error("Unexpected part size.");
    output.set(bytes, offset);
    offset += bytes.length;
  }
  const sha = new Uint8Array(await crypto.subtle.digest("SHA-256", output));
  const hex = [...sha].map((n) => n.toString(16).padStart(2, "0")).join("");
  if (offset !== item.bytes || hex !== item.sha256) throw new Error("The assembled ZIP could not be verified.");
  const url = URL.createObjectURL(new Blob([output], {type: "application/zip"}));
  const link = node("a");
  link.href = url;
  link.download = item.filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
  status.textContent = "SHA-256 verified. ZIP ready.";
}

const instructions = {
  core: "Open DEMO.md. Run scripts/verify_research_completion.py from the extracted archive.",
  followup: "Open FOLLOWUP_REVIEW.md. Run scripts/audit_followup_review.py --output artifacts/followup-replay in the locked CPU environment.",
  systems: "Open MSP_SYSTEMS_REPORT.md. Run scripts/verify_gzd5_msp_transport.py with the included timing JSON and the follow-up ZIP as its source.",
  replication: "Open GZD8_REPLICATION_REPORT.md. Run scripts/verify_gzd8_replication.py --output artifacts/replication_recount.json.",
};

function releaseCard(item) {
  const article = node("article", undefined, "release-card");
  const attrs = node("dl");
  attrs.append(node("dt", "Revision"), node("dd", item.revision),
    node("dt", "SHA-256"), node("dd", item.sha256));
  const controls = node("div", undefined, "download-line");
  const status = node("p", "");
  status.setAttribute("role", "status");
  if (item.parts.length === 1) {
    const link = downloadLink("Download ZIP", item.parts[0].file);
    link.className = "solid-link";
    controls.append(link);
  } else if (item.parts.length > 1) {
    const button = node("button", "Download verified ZIP", "solid-link");
    button.type = "button";
    button.addEventListener("click", async () => {
      button.disabled = true;
      try {
        await assemble(item, status);
      } catch (error) {
        status.textContent = error.message + " Individual parts are listed under Replay and file parts.";
      } finally {
        button.disabled = false;
      }
    });
    controls.append(button);
  } else {
    status.textContent = "ZIP files are unavailable in this copy of the exhibit.";
  }
  controls.append(downloadLink("Checksum", item.checksum),
    node("span", (item.bytes / 1e6).toFixed(1) + " MB", "small"));
  const details = node("details");
  details.append(node("summary", "Replay and file parts"), node("p", instructions[item.key]));
  if (item.parts.length > 1) {
    const links = node("div", undefined, "parts-list");
    for (const [i, part] of item.parts.entries()) links.append(downloadLink("Part " + (i + 1), part.file));
    details.append(links);
    details.append(node("p", "Run this with Python 3 in the folder containing the downloaded parts."),
      node("pre", `python -c "from pathlib import Path; name='${item.filename}'; Path(name).write_bytes(b''.join(Path(name + '.' + str(i).zfill(3)).read_bytes() for i in range(1, ${item.parts.length + 1})))"`, "evidence-code"));
  }
  article.append(node("h3", item.title), node("p", item.description), attrs, controls, status, details);
  return article;
}

try {
  const response = await fetch(new URL("data/releases.json", root));
  if (!response.ok) throw new Error("Release manifest unavailable");
  const items = await response.json();
  document.querySelector("#release-grid").replaceChildren(...items.map(releaseCard));
} catch {
  document.querySelector("#release-error").hidden = false;
}
