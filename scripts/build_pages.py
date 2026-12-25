"""
Convert Build and Learn AI markdown drafts into clean, semantic HTML pages
for GitHub Pages and Medium's 'Import a story' (https://medium.com/p/import).
Zero external dependencies.
"""

import html
import os
import re

BASE_URL = "https://anilmittal86.github.io/BuildandLearnAI"
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ARTICLES = [
    {
        "dir": "articles/00_Welcome_to_AI",
        "md": "article_0_welcome_to_build_and_learn_ai.md",
        "part": "Part 0",
    },
    {
        "dir": "articles/01_training_data_and_tokens",
        "md": "article_1.md",
        "part": "Part 1",
    },
    {
        "dir": "articles/02_bpe",
        "md": "article_2.md",
        "part": "Part 2",
    },
    {
        "dir": "articles/03a_using_embeddings",
        "md": "article_3a.md",
        "part": "Part 3A",
    },
    {
        "dir": "articles/03b_building_embeddings",
        "md": "article_3b.md",
        "part": "Part 3B",
    },
    {
        "dir": "articles/04_positional_encodings",
        "md": "article_4_v1.md",
        "part": "Part 4",
    },
    {
        "dir": "articles/05_attention",
        "md": "article_5_v1.md",
        "part": "Part 5",
    },
    {
        "dir": "articles/06_qkv",
        "md": "article_6_v1.md",
        "part": "Part 6",
    },
    {
        "dir": "articles/07_multi_head_attention",
        "md": "article_7_v1.md",
        "part": "Part 7",
    },
]


ARTICLES_V1 = [
    {
        "dir": "articles/00_Welcome_to_AI",
        "md": "article_0_v1.md",
        "part": "Part 0",
    },
    {
        "dir": "articles/01_training_data_and_tokens",
        "md": "article_1_v1.md",
        "part": "Part 1",
    },
    {
        "dir": "articles/02_bpe",
        "md": "article_2_v1.md",
        "part": "Part 2",
    },
    {
        "dir": "articles/03a_using_embeddings",
        "md": "article_3a_v1.md",
        "part": "Part 3A",
    },
    {
        "dir": "articles/03b_building_embeddings",
        "md": "article_3b_v1.md",
        "part": "Part 3B",
    },
    {
        "dir": "articles/04_positional_encodings",
        "md": "article_4_v1.md",
        "part": "Part 4",
    },
    {
        "dir": "articles/05_attention",
        "md": "article_5_v1.md",
        "part": "Part 5",
    },
    {
        "dir": "articles/06_qkv",
        "md": "article_6_v1.md",
        "part": "Part 6",
    },
    {
        "dir": "articles/07_multi_head_attention",
        "md": "article_7_v1.md",
        "part": "Part 7",
    },
]


def resolve_url(url: str, article_rel_dir: str, md_target_page: str = "") -> str:
    """Turn relative article or asset paths into absolute GitHub Pages URLs."""
    if url.startswith(("http://", "https://", "#")):
        return url
    joined = os.path.normpath(os.path.join(article_rel_dir, url)).replace("\\", "/")
    if joined.endswith(".md"):
        # Point article links to the folder's GitHub Pages page
        folder = os.path.dirname(joined)
        return f"{BASE_URL}/{folder}/{md_target_page}"
    return f"{BASE_URL}/{joined}"


def format_inline(text: str, article_rel_dir: str, md_target_page: str = "") -> str:
    """Convert inline markdown links, bold, italics, and inline code to HTML."""
    # Protect inline code spans first
    code_tokens = []

    def stash_code(m):
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(code_tokens) - 1}\x00"

    text = re.sub(r"`([^`]+)`", stash_code, text)

    # Convert markdown links [label](url)
    link_tokens = []

    def stash_link(m):
        label = format_inline_styles(html.escape(m.group(1)))
        href = html.escape(resolve_url(m.group(2).strip(), article_rel_dir, md_target_page), quote=True)
        link_tokens.append(f'<a href="{href}">{label}</a>')
        return f"\x00LINK{len(link_tokens) - 1}\x00"

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", stash_link, text)
    text = html.escape(text)
    text = format_inline_styles(text)

    for idx, val in enumerate(link_tokens):
        text = text.replace(f"\x00LINK{idx}\x00", val)
    for idx, val in enumerate(code_tokens):
        text = text.replace(f"\x00CODE{idx}\x00", val)
    return text


def format_inline_styles(escaped_text: str) -> str:
    escaped_text = re.sub(r"\*\*([^*]+?)\*([^*]+?)\*\*\*", r"<strong>\1<em>\2</em></strong>", escaped_text)
    escaped_text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped_text)
    escaped_text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", escaped_text)
    return escaped_text


def md_to_html(md_text: str, article_rel_dir: str, md_target_page: str = ""):
    """Parse article markdown into clean semantic HTML + extract title and first image."""
    # Remove HTML comments like <!-- AUTHOR ANECDOTE ... -->
    cleaned = re.sub(r"<!--.*?-->", "", md_text, flags=re.S)
    lines = cleaned.splitlines()

    out = []
    title = "Build and Learn AI"
    first_image = ""
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code block (```python ... ``` or ```text ... ```)
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i].rstrip("\r\n"))
                i += 1
            i += 1  # skip closing ```
            cls_attr = f' class="language-{html.escape(lang, quote=True)}"' if lang else ""
            out.append(f"<pre><code{cls_attr}>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # Horizontal rule
        if stripped == "---":
            out.append("<hr>")
            i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            out.append(f"<h1>{format_inline(title, article_rel_dir, md_target_page)}</h1>")
            i += 1
            continue
        if stripped.startswith("## "):
            out.append(f"<h2>{format_inline(stripped[3:].strip(), article_rel_dir, md_target_page)}</h2>")
            i += 1
            continue
        if stripped.startswith("### "):
            out.append(f"<h3>{format_inline(stripped[4:].strip(), article_rel_dir, md_target_page)}</h3>")
            i += 1
            continue

        # Image + optional *Caption: ...* line
        img_match = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if img_match:
            alt = html.escape(img_match.group(1), quote=True)
            src = resolve_url(img_match.group(2).strip(), article_rel_dir, md_target_page)
            if not first_image:
                first_image = src
            caption_html = ""
            if i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                cap_match = re.match(r"^\*(?:Caption:\s*)?(.*)\*$", next_line)
                if cap_match:
                    caption_html = f"<figcaption>{format_inline(cap_match.group(1), article_rel_dir, md_target_page)}</figcaption>"
                    i += 1
            out.append(f'<figure><img src="{html.escape(src, quote=True)}" alt="{alt}">{caption_html}</figure>')
            i += 1
            continue

        # Unordered list
        if stripped.startswith("* "):
            items = []
            while i < len(lines) and lines[i].strip().startswith("* "):
                items.append(f"<li>{format_inline(lines[i].strip()[2:].strip(), article_rel_dir, md_target_page)}</li>")
                i += 1
            out.append("<ul>\n" + "\n".join(items) + "\n</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i].strip()):
                item_text = re.sub(r"^\d+\.\s+", "", lines[i].strip())
                items.append(f"<li>{format_inline(item_text, article_rel_dir, md_target_page)}</li>")
                i += 1
            out.append("<ol>\n" + "\n".join(items) + "\n</ol>")
            continue

        # Blockquote
        if stripped.startswith("> "):
            quote_lines = []
            while i < len(lines) and lines[i].strip().startswith("> "):
                quote_lines.append(format_inline(lines[i].strip()[2:].strip(), article_rel_dir, md_target_page))
                i += 1
            out.append("<blockquote><p>" + "<br>\n".join(quote_lines) + "</p></blockquote>")
            continue

        # Kicker line (BUILD AND LEARN AI · PART X)
        if stripped.startswith("BUILD AND LEARN AI"):
            out.append(f'<p class="kicker"><strong>{html.escape(stripped)}</strong></p>')
            i += 1
            continue

        # Standard paragraph
        out.append(f"<p>{format_inline(stripped, article_rel_dir, md_target_page)}</p>")
        i += 1

    return title, first_image, "\n".join(out)


def render_page(title: str, canonical_url: str, og_image: str, body_html: str) -> str:
    og_img_tag = f'<meta property="og:image" content="{html.escape(og_image, quote=True)}">' if og_image else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)} — Build and Learn AI</title>
  <link rel="canonical" href="{html.escape(canonical_url, quote=True)}">
  <meta property="og:type" content="article">
  <meta property="og:title" content="{html.escape(title, quote=True)}">
  {og_img_tag}
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Georgia, serif;
      max-width: 720px;
      margin: 48px auto;
      padding: 0 20px;
      color: #0F172A;
      background: #FFFFFF;
      line-height: 1.7;
      font-size: 18px;
    }}
    .kicker {{
      font-size: 13px;
      letter-spacing: 0.08em;
      color: #0284C7;
      text-transform: uppercase;
      margin-bottom: 6px;
    }}
    h1 {{ font-size: 2.1em; line-height: 1.2; margin-top: 0; }}
    h2 {{ font-size: 1.45em; margin-top: 2em; }}
    figure {{ margin: 28px 0; text-align: center; }}
    figure img {{ max-width: 100%; height: auto; border-radius: 8px; border: 1px solid #E2E8F0; }}
    figcaption {{ font-size: 14px; color: #64748B; margin-top: 8px; }}
    blockquote {{ border-left: 3px solid #0EA5E9; margin: 24px 0; padding: 8px 18px; color: #334155; background: #F8FAFC; }}
    code {{ background: #F1F5F9; padding: 2px 6px; border-radius: 4px; font-size: 0.9em; }}
    pre {{ background: #0F172A; color: #F8FAFC; padding: 16px 20px; border-radius: 8px; overflow-x: auto; font-size: 14px; line-height: 1.5; margin: 22px 0; }}
    pre code {{ background: none; padding: 0; color: inherit; font-size: inherit; }}
    hr {{ border: 0; border-top: 1px solid #E2E8F0; margin: 32px 0; }}
    a {{ color: #0284C7; }}
  </style>
</head>
<body>
  <article>
{body_html}
  </article>
</body>
</html>
"""


def build_set(article_list, out_filename="index.html", md_target_page="", root_filename="index.html", heading_suffix=""):
    index_items = []
    for item in article_list:
        rel_dir = item["dir"]
        md_path = os.path.join(ROOT_DIR, rel_dir, item["md"])
        with open(md_path, encoding="utf-8") as f:
            md_text = f.read()

        title, first_img, body_html = md_to_html(md_text, rel_dir, md_target_page)
        canonical = f"{BASE_URL}/{rel_dir}/{md_target_page}"
        full_html = render_page(title, canonical, first_img, body_html)

        out_path = os.path.join(ROOT_DIR, rel_dir, out_filename)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(full_html)
        print(f"Built {out_path} -> {canonical}")
        href = f"{rel_dir}/{md_target_page}"
        entry = html.escape(title) if title.startswith("Article ") else f'<strong>{html.escape(item["part"])}:</strong> {html.escape(title)}'
        index_items.append(f'<li><a href="{href}">{entry}</a></li>')

    landing_body = (
        '<p class="kicker"><strong>BUILD AND LEARN AI</strong></p>\n'
        f"<h1>Build and Learn AI — Article Index{heading_suffix}</h1>\n"
        "<p>Plain-English AI intuitions, Colab notebooks, and Medium-ready articles.</p>\n"
        "<ul>\n" + "\n".join(index_items) + "\n</ul>\n"
        '<p><a href="https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4">Read the full series on Medium &rarr;</a></p>'
    )
    root_out = render_page(f"Build and Learn AI{heading_suffix}", f"{BASE_URL}/{'' if root_filename == 'index.html' else root_filename}", f"{BASE_URL}/build_and_learn_ai_logo.jpg", landing_body)
    with open(os.path.join(ROOT_DIR, root_filename), "w", encoding="utf-8") as f:
        f.write(root_out)
    print(f"Built root {root_filename}")


def main():
    build_set(ARTICLES, out_filename="index.html", md_target_page="", root_filename="index.html")
    build_set(ARTICLES_V1, out_filename="v1.html", md_target_page="v1.html", root_filename="index_v1.html", heading_suffix=" (V1)")


if __name__ == "__main__":
    main()
