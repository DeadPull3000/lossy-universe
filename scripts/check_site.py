"""Check the static exhibit and optionally create a portable reviewer package."""

import argparse
import json
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


START_HERE = """# Lossy Universe | The 50th Slot

Extract the entire archive. From this directory, run the following with Python 3.

```
python -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open <http://127.0.0.1:8000/>. The exhibit and evidence downloads run locally.
Press Ctrl+C in the terminal to stop the preview.

Open **Evidence** to access methods, data, the four ZIPs, and their SHA-256 checksums.
The two larger ZIPs are stored in numbered parts. The evidence page can assemble
and verify them or give you a command to assemble downloaded parts.
"""


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.links = []
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            if attrs["id"] in self.ids:
                raise ValueError(f"Duplicate HTML ID {attrs['id']}")
            self.ids.add(attrs["id"])
        self.links.extend(attrs[name] for name in ("href", "src") if attrs.get(name))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_site(site):
    pages = {path: Page(path) for path in site.rglob("*.html")}
    require(len(pages) == 2, "Expected the exhibit and evidence index")
    for page, content in pages.items():
        for link in content.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (page.parent / unquote(url.path)).resolve() if url.path else page
            if target.is_dir():
                target /= "index.html"
            require(target.is_relative_to(site) and target.is_file(), f"Missing {link} on {page.name}")
            if target in pages and url.fragment:
                require(unquote(url.fragment) in pages[target].ids, f"Missing anchor {link}")

    def data(name):
        return json.loads((site / "data" / name).read_text(encoding="utf-8"))

    case = data("case.json")["states"]
    require([(case[key]["rank"], case[key]["hits"]) for key in ("original", "jpeg")] == [(47, 3), (360, 5)],
            "Unexpected hero replay")
    research = data("studies.json")
    fresh = research["gzd8"]
    require(fresh["status"] == "not_run_utility_floor_missed" and fresh["jpeg95_hits"] is None,
            "The unopened JPEG branch must have a null result")
    require(len(research["timing"]["summary"]["pairs"]) == 12, "Incomplete timing pairs")

    releases = data("releases.json")
    require(len(releases) == 4, "Expected four evidence releases")
    for item in releases:
        digest = sha256()
        total = 0
        for part in item["parts"]:
            content = (site / part["file"]).read_bytes()
            require(len(content) == part["bytes"], f"Unexpected part size for {part['file']}")
            digest.update(content)
            total += len(content)
        receipt, filename = (site / item["checksum"]).read_text(encoding="ascii").split()
        require(filename == item["filename"] and total == item["bytes"]
                and digest.hexdigest() == receipt == item["sha256"], f"Checksum mismatch for {filename}")

    first_view = [site / name for name in ("index.html", "css/site.css", "js/exhibit.js", "assets/observatory.png",
                                          "assets/favicon.png", "data/case.json")]
    first_view.extend(path for path in (site / "assets/fonts").iterdir() if path.suffix in {".css", ".woff2"})
    size = sum(path.stat().st_size for path in first_view)
    require(size <= 500_000, f"First-view base files exceed 500 KB ({size:,} bytes)")
    return size


def package_site(site, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.with_suffix(".zip.tmp")
    try:
        with ZipFile(staged, "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
            bundle.writestr("START_HERE.md", START_HERE)
            for path in sorted(site.rglob("*")):
                if path.is_file():
                    compression = ZIP_STORED if path.parent == site / "downloads" else ZIP_DEFLATED
                    bundle.write(path, Path("site") / path.relative_to(site), compress_type=compression)
        with ZipFile(staged) as verified:
            require(verified.testzip() is None, "Corrupt website package")
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    with output.open("rb") as stream:
        receipt = sha256()
        while chunk := stream.read(1024 * 1024):
            receipt.update(chunk)
    output.with_suffix(".zip.sha256").write_text(f"{receipt.hexdigest()}  {output.name}\n", encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=Path("site"))
    parser.add_argument("--package", type=Path, help="Output path for the optional reviewer ZIP")
    args = parser.parse_args()
    site = args.site.resolve()
    size = check_site(site)
    print("Verified local links, four evidence archives, the stopped JPEG branch and 12 timing pairs.")
    print(f"First-view base files, including all font subsets: {size:,} bytes.")
    if args.package:
        output = args.package.resolve()
        require(not output.is_relative_to(site) and output.suffix == ".zip", "Package must be a ZIP outside the site")
        package_site(site, output)
        print(f"Verified portable ZIP at {output}")


if __name__ == "__main__":
    main()
