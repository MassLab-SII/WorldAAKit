"""Publish existing repository guides and resolve their links for the docs site.

Markdown in the repository keeps its original relative links. Only the rendered
site maps shared guides to locale pages and source/example links to GitHub.
"""
import posixpath
import re
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from mkdocs.plugins import CombinedEvent, event_priority
from mkdocs.structure.files import File

PROJECT = Path(__file__).resolve().parents[1]
LOCALES = ("en", "zh")
SHARED = {
    "en/examples.md": PROJECT / "examples/README.md",
    "zh/examples.md": PROJECT / "examples/README_zh-CN.md",
}
LINK = re.compile(r"(?P<start>\]\()(?P<target>[^\s)]+)(?P<end>\))")


def _register_files(files, config):
    # The folder-based i18n plugin only selects pages rooted in docs_dir.
    for destination, source in SHARED.items():
        if source.is_file():
            files.append(File(destination, config.docs_dir, config.site_dir, config.use_directory_urls))
    assets_dir = PROJECT / "assets"
    if assets_dir.is_dir():
        for asset in sorted(assets_dir.rglob("*")):
            if not asset.is_file():
                continue
            rel = asset.relative_to(assets_dir).as_posix()
            files.append(File.generated(config, f"en/assets/{rel}", abs_src_path=str(asset)))
    return files


@event_priority(-110)
def _bind_shared_sources(files, config):
    # i18n rebuilds File objects at priority -100. Bind the selected page to its README afterwards.
    for file in files:
        source = SHARED.get(file.src_uri)
        if source is not None:
            file.abs_src_path = str(source)
            file.edit_uri = f"edit/main/{source.relative_to(PROJECT).as_posix()}"
    return files


on_files = CombinedEvent(_register_files, _bind_shared_sources)


def on_nav(nav, config, files):
    """Resolve sidebar links to sections of a shared guide under any site prefix."""
    pending = list(nav.items)
    while pending:
        item = pending.pop()
        if item.is_section:
            pending.extend(item.children)
        elif item.is_link and item.url.startswith("/") and ".md#" in item.url:
            source, anchor = item.url[1:].split("#", 1)
            page = files.get_file_from_path(source)
            if page is None:
                raise ValueError(f"Unknown navigation page: {source}")
            item.url = f"{page.url}#{anchor}"
    return nav


def _strip_locale_prefix(uri: str) -> str:
    for loc in LOCALES:
        prefix = f"{loc}/"
        if uri.startswith(prefix):
            return uri[len(prefix):]
    return uri


def on_page_markdown(markdown, page, config, files):
    src_uri = page.file.src_uri
    page_rel_uri = _strip_locale_prefix(src_uri)
    source = Path(page.file.abs_src_path or PROJECT / "docs" / src_uri)

    def replace(match):
        target = urlsplit(match["target"])
        if target.scheme or target.netloc or not target.path:
            return match[0]
        path = (source.parent / unquote(target.path)).resolve()
        if not path.exists():
            return match[0]  # MkDocs reports broken links with the owning page.
        if path in SHARED.values():
            uri = "examples.md"
        elif path.is_relative_to(PROJECT / "assets"):
            uri = f"assets/{path.relative_to(PROJECT / 'assets').as_posix()}"
        elif any(path.is_relative_to(PROJECT / "docs" / loc) for loc in LOCALES):
            for loc in LOCALES:
                loc_root = PROJECT / "docs" / loc
                if path.is_relative_to(loc_root):
                    uri = path.relative_to(loc_root).as_posix()
                    break
        else:
            kind = "tree" if path.is_dir() else "blob"
            relative = quote(path.relative_to(PROJECT).as_posix())
            uri = f"{config.repo_url}/{kind}/main/{relative}"
        if not uri.startswith("https://"):
            uri = posixpath.relpath(uri, posixpath.dirname(page_rel_uri) or ".")
        suffix = (f"?{target.query}" if target.query else "") + (f"#{target.fragment}" if target.fragment else "")
        return f"{match['start']}{uri}{suffix}{match['end']}"

    return LINK.sub(replace, markdown)
