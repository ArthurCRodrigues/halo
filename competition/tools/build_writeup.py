# /// script
# requires-python = ">=3.12"
# dependencies = ["markdown>=3.6", "requests>=2.32"]
# ///
"""Render competition/writeup.md as the Hugging Face Space's page, and upload it with the figures it shows.

    uv run competition/tools/build_writeup.py --out /tmp/writeup            # render only
    uv run competition/tools/build_writeup.py --out /tmp/writeup --upload   # and commit it to the Space

The upload reads the token from HF_TOKEN or the Hugging Face CLI's token file.
"""

import argparse
import base64
import json
import os
import re
from pathlib import Path

import markdown
import requests

COMPETITION = Path(__file__).resolve().parents[1]
SPACE = "ArthurCRodrigues/halo-writeup"
FIGURE_URL = f"https://huggingface.co/spaces/{SPACE}/resolve/main/"
PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ font: 17px/1.6 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color: #191919; margin: 0; }}
main {{ max-width: 760px; margin: 0 auto; padding: 48px 20px 80px; }}
h1 {{ font-size: 32px; line-height: 1.2; }}
h2 {{ font-size: 23px; margin-top: 44px; }}
img {{ max-width: 100%; }}
table {{ border-collapse: collapse; margin: 16px 0; font-size: 15px; }}
th, td {{ border-bottom: 1px solid #e7e7e7; padding: 6px 10px; text-align: left; }}
code {{ font-size: 14px; background: #f4f4f4; padding: 1px 4px; border-radius: 3px; }}
pre {{ background: #f4f4f4; padding: 14px; overflow-x: auto; border-radius: 6px; }}
pre code {{ padding: 0; }}
blockquote {{ border-left: 3px solid #f47230; margin: 16px 0; padding: 0 16px; color: #666666; }}
</style>
</head>
<body><main>
{body}
</main></body>
</html>
"""


def render(source: str) -> tuple[str, list[Path]]:
    """The Space's page for a writeup's markdown, and the figures it links."""
    text = re.sub(r"<!--.*?-->", "", source, flags=re.DOTALL)
    title = next(line[2:].strip() for line in text.splitlines() if line.startswith("# "))
    figures = [
        COMPETITION / "project" / "figures" / name for name in re.findall(re.escape(FIGURE_URL) + r"([\w.-]+)", text)
    ]
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    return PAGE.format(title=title, body=body), figures


def upload(files: dict[str, bytes]) -> str:
    token = os.environ.get("HF_TOKEN") or (Path.home() / ".cache" / "huggingface" / "token").read_text().strip()
    lines = [{"key": "header", "value": {"summary": "Update the writeup"}}]
    lines += [
        {"key": "file", "value": {"path": path, "encoding": "base64", "content": base64.b64encode(data).decode()}}
        for path, data in files.items()
    ]
    response = requests.post(
        f"https://huggingface.co/api/spaces/{SPACE}/commit/main",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/x-ndjson"},
        data="\n".join(json.dumps(line) for line in lines),
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["commitOid"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    page, figures = render((COMPETITION / "writeup.md").read_text())
    missing = [figure for figure in figures if not figure.is_file()]
    if missing:
        raise FileNotFoundError(f"figures the writeup links are not in competition/project/figures: {missing}")
    files = {"index.html": page.encode(), **{figure.name: figure.read_bytes() for figure in figures}}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.out / name).write_bytes(data)
    print(f"rendered {', '.join(files)} into {args.out}")  # noqa: T201
    if args.upload:
        print(f"committed {upload(files)} to the Space {SPACE}")  # noqa: T201


if __name__ == "__main__":
    main()
