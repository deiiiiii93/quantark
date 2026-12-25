# QuantArk wiki

Start with [Home](Home.md). The chapters are the Markdown files in this folder.

To build the HTML version, with search and a full API reference:

```bash
python wiki/build_html.py
```

Then open `wiki/index.html`. The build takes a few seconds, needs no extra packages, and the result works offline. It stops if a chapter names a class, function or path that the code does not have. The HTML is not committed.
