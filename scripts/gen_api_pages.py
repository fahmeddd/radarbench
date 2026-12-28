"""Generate the API-reference pages of the docs site from the package itself.

Run automatically by the ``gen-files`` plugin during ``mkdocs build`` / ``mkdocs serve``
(see mkdocs.yml); nothing is written to disk in docs/.

Why generate instead of hand-writing: every public module gets a page whose text
comes straight from its docstrings (via mkdocstrings), so the reference can never
fall out of date with the code. Adding a new module adds a page automatically.

For each module ``pkg/a/b.py`` it writes a virtual page ``api/a/b.md`` containing
``::: pkg.a.b`` (the mkdocstrings directive "render this object's documentation"),
and a ``api/SUMMARY.md`` that the literate-nav plugin turns into the sidebar.
"""

from __future__ import annotations

from pathlib import Path

import mkdocs_gen_files

PKG = "radarbench"
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / PKG

# Modules that are entry-point plumbing rather than API a user calls.
WINDOW = ("app", "chain_panel", "layout", "open_dialog", "present", "views", "worker")  # Studio's window, not an API
SKIP = {f"{PKG}.studio.{m}" for m in ("__main__", *WINDOW)}

nav = mkdocs_gen_files.Nav()

for path in sorted(SRC.rglob("*.py")):
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__main__" and ".".join(parts) in SKIP:
        continue
    if any(p.startswith("_") and p != "__init__" for p in parts):
        continue  # private modules
    if parts[-1] == "__init__":
        parts = parts[:-1]
    ident = ".".join(parts)
    if ident in SKIP:
        continue

    # Page path inside the site: api/<pkg>.md for the package, api/<sub>/<mod>.md otherwise.
    doc_rel = Path("api", *parts[1:]) if len(parts) > 1 else Path("api", "index")
    if (SRC / Path(*parts[1:]) / "__init__.py").exists() and len(parts) > 1:
        doc_rel = doc_rel / "index"
    doc_path = doc_rel.with_suffix(".md")

    nav_key = tuple(parts[1:]) if len(parts) > 1 else ("Package overview",)
    nav[nav_key] = doc_path.relative_to("api").as_posix()

    with mkdocs_gen_files.open(doc_path, "w") as fh:
        fh.write(f"# `{ident}`\n\n::: {ident}\n")
    # "Edit this page" should point at the Python source, not at a page that does not exist.
    mkdocs_gen_files.set_edit_path(doc_path, path.relative_to(ROOT))

with mkdocs_gen_files.open("api/SUMMARY.md", "w") as fh:
    fh.writelines(nav.build_literate_nav())
