"""Check inline links to local Markdown pages and their GitHub heading anchors."""

from collections import Counter
from pathlib import Path
import re
import subprocess
import sys
import unicodedata
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$")
LINK = re.compile(r"(?<!!)\[[^\]\n]+\]\(\s*(?:<([^>]+)>|([^\s)]+))")
HTML_ANCHOR = re.compile(r'<a\s+(?:id|name)=[\'\"]([^\'\"]+)[\'\"]')


def prose_lines(text):
    fence = None
    for line_no, line in enumerate(text.splitlines(), start=1):
        marker = FENCE.match(line)
        if fence is None:
            if marker:
                fence = marker[1]
            else:
                yield line_no, line
        elif marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
            fence = None


def page_anchors(lines):
    seen = Counter()
    anchors = set()
    for _, line in lines:
        anchors.update(HTML_ANCHOR.findall(line))
        heading = HEADING.match(line)
        if heading is None:
            continue
        title = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", heading[1])
        slug = "".join(
            char for char in title.lower().replace(" ", "-")
            if char in "-_" or unicodedata.category(char)[0] in "LMN"
        )
        anchor = slug if not seen[slug] else f"{slug}-{seen[slug]}"
        while anchor in anchors:
            seen[slug] += 1
            anchor = f"{slug}-{seen[slug]}"
        anchors.add(anchor)
        seen[slug] += 1
    return anchors


def main():
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "*.md"], cwd=ROOT).decode("utf-8")
    pages = {
        ROOT / name: list(prose_lines((ROOT / name).read_text(encoding="utf-8")))
        for name in tracked.split("\0") if name and (ROOT / name).is_file()
    }
    anchors = {path: page_anchors(lines) for path, lines in pages.items()}
    checked = 0
    errors = []
    for path, lines in pages.items():
        for line_no, line in lines:
            for match in LINK.finditer(line):
                link = match[1] or match[2]
                url = urlsplit(link)
                if url.scheme or url.netloc or (url.path and not url.path.lower().endswith(".md")):
                    continue
                if url.path.startswith("/"):
                    destination = (ROOT / unquote(url.path).lstrip("/")).resolve()
                else:
                    destination = (path.parent / unquote(url.path)).resolve() if url.path else path
                checked += 1
                if destination not in anchors:
                    errors.append(f"{path.relative_to(ROOT)}:{line_no}: missing tracked page {link}")
                elif url.fragment and unquote(url.fragment) not in anchors[destination]:
                    errors.append(f"{path.relative_to(ROOT)}:{line_no}: missing heading anchor {link}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Checked {checked} links across {len(pages)} Markdown pages.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
