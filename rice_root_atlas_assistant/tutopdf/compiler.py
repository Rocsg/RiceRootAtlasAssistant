"""Rebuild the guide from the Markdown and screenshots in this directory."""

from pathlib import Path

import markdown
from weasyprint import CSS, HTML


def main():
    folder = Path(__file__).resolve().parent
    source = (folder / "tutoriel.md").read_text(encoding="utf-8")
    body = markdown.markdown(source, extensions=["attr_list", "fenced_code"])
    html = HTML(
        string=f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Analyzing a root system · Rice Root Atlas Assistant</title>
</head><body>{body}</body></html>""",
        base_url=folder.as_uri() + "/",
    )
    html.write_pdf(
        folder / "tutoriel.pdf",
        stylesheets=[CSS(filename=folder / "impression.css")],
    )


if __name__ == "__main__":
    main()
