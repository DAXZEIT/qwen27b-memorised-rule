#!/usr/bin/env python3
"""Convert the blog article HTML to GitHub markdown.

Usage: article_html_to_md.py ARTICLE.html OUT.md [FIG1_PNG_NAME]

Covers the elements the article uses: headings, paragraphs, lists, tables
(caption, sub-headers, numeric columns), the study blocks, the specimen, the
chain, the triptych, figure 1 (replaced by an image reference, its caption and
its data table), methodology and references. Site chrome (header, nav, script,
style, interactive SVG) is dropped.
"""
import html
import re
import sys
from html.parser import HTMLParser

VOID = {'br', 'meta', 'link', 'img', 'hr', 'input', 'line', 'rect', 'polyline'}


class Node:
    def __init__(self, tag, attrs, parent=None):
        self.tag, self.attrs, self.parent, self.kids = tag, dict(attrs), parent, []

    @property
    def cls(self):
        return self.attrs.get('class', '').split()


class Tree(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = self.cur = Node('root', [])

    def handle_starttag(self, tag, attrs):
        n = Node(tag, attrs, self.cur)
        self.cur.kids.append(n)
        if tag not in VOID:
            self.cur = n

    def handle_startendtag(self, tag, attrs):
        self.cur.kids.append(Node(tag, attrs, self.cur))

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        n = self.cur
        while n is not None and n.tag != tag:
            n = n.parent
        if n is not None and n.parent is not None:
            self.cur = n.parent

    def handle_data(self, data):
        self.cur.kids.append(data)


def find(n, pred):
    if isinstance(n, str):
        return None
    if pred(n):
        return n
    for k in n.kids:
        r = find(k, pred)
        if r is not None:
            return r
    return None


def inline(n):
    if isinstance(n, str):
        return re.sub(r'\s+', ' ', n)
    t = n.tag
    if t in ('script', 'style', 'svg'):
        return ''
    if t == 'br':
        return '\n'
    inner = ''.join(inline(k) for k in n.kids)
    if t in ('strong', 'b'):
        return f'**{inner.strip()}**' if inner.strip() else ''
    if t in ('em', 'i'):
        return f'*{inner.strip()}*' if inner.strip() else ''
    if t == 'code':
        return f'`{inner}`'
    if t == 'a':
        return f'[{inner.strip()}]({n.attrs.get("href", "")})'
    return inner


def text(n):
    s = inline(n)
    s = '\n'.join(re.sub(r' +', ' ', line).strip() for line in s.split('\n'))
    return s.strip()


def para(n):
    # a <br> inside a paragraph is a hard line break
    return text(n).replace('\n', '  \n')


def cell(n):
    main = [k for k in n.kids if not (isinstance(k, Node) and 'th-sub' in k.cls)]
    sub = [k for k in n.kids if isinstance(k, Node) and 'th-sub' in k.cls]
    m = re.sub(r'\s+', ' ', ''.join(inline(k) for k in main)).strip()
    s = ' '.join(text(k) for k in sub).strip()
    out = f'{m}: {s}' if m and s else (m or s)
    return out.replace('|', '\\|')


def table(n):
    out = []
    cap = find(n, lambda x: x.tag == 'caption')
    if cap is not None:
        out.append(f'*{text(cap)}*\n')
    rows = []
    def collect(x):
        for k in x.kids:
            if isinstance(k, Node):
                if k.tag == 'tr':
                    rows.append(k)
                elif k.tag != 'caption':
                    collect(k)
    collect(n)
    first = True
    for r in rows:
        cells = [k for k in r.kids if isinstance(k, Node) and k.tag in ('td', 'th')]
        out.append('| ' + ' | '.join(cell(c) for c in cells) + ' |')
        if first:
            out.append('|' + '|'.join('---:' if 'num' in c.cls else '---' for c in cells) + '|')
            first = False
    return '\n'.join(out)


def items(n):
    return [k for k in n.kids if isinstance(k, Node)]


def block(n, fig_png):
    """Return a list of markdown blocks for node n."""
    if isinstance(n, str):
        return [] if not n.strip() else [n.strip()]
    t, c = n.tag, n.cls
    if t in ('script', 'style', 'header', 'nav', 'head', 'title') or 'series-nav' in c:
        return []
    if t == 'h1':
        return ['# ' + text(n)]
    if t == 'h2':
        return ['## ' + text(n)]
    if t == 'h3':
        return ['### ' + text(n).title() if text(n).isupper() else '### ' + text(n)]
    if t == 'p':
        return [para(n)]
    if t == 'ul':
        return ['\n'.join('- ' + text(li).replace('\n', ' ') for li in items(n) if li.tag == 'li')]
    if t == 'ol':
        return ['\n'.join(f'{i}. ' + text(li) for i, li in enumerate(
            [li for li in items(n) if li.tag == 'li'], 1))]
    if t == 'table':
        return [table(n)]
    if 'subtitle' in c:
        return ['*' + text(n) + '*']
    if 'article-meta' in c:
        return [text(n)]
    if 'study-block' in c or 'methodology' in c:
        title = next((k for k in items(n) if {'study-title', 'methodology-title'} & set(k.cls)), None)
        body = [b for k in items(n) if k is not title for b in block(k, fig_png)]
        if 'methodology' in c:
            return ['## ' + text(title)] + body
        quoted = ['**' + text(title) + '.** ' + body[0]] + body[1:] if title else body
        return ['\n>\n'.join('> ' + b.replace('\n', '\n> ') for b in quoted)]
    if 'references' in c:
        out = []
        for k in items(n):
            if k.tag == 'h3':
                out.append('## ' + text(k).capitalize())
            else:
                out += block(k, fig_png)
        return out
    if 'chain' in c:
        return ['\n'.join(f'{i}. ' + text(k) for i, k in enumerate(items(n), 1))]
    if 'triptyque' in c:
        lines = []
        for it in items(n):
            label = next(k for k in items(it) if 'triptyque-label' in k.cls)
            rest = ' '.join(text(k) for k in items(it) if k is not label)
            lines.append(f'- **{text(label)}.** {rest}')
        return ['\n'.join(lines)]
    if 'specimen' in c:
        label = next(k for k in items(n) if 'specimen-label' in k.cls)
        raw = ''.join(k if isinstance(k, str) else '' for k in n.kids)
        lines = [l.strip() for l in raw.strip().split('\n') if l.strip()]
        return [f'*{text(label)}:*', '\n'.join('> ' + l + ('  ' if i < len(lines) - 1 else '')
                                               for i, l in enumerate(lines))]
    if 'closing-line' in c:
        return ['> *' + text(n).replace('\n', '*  \n> *') + '*']
    if t == 'figure':
        cap = find(n, lambda x: x.tag == 'figcaption')
        det = find(n, lambda x: x.tag == 'details')
        alt = 'Figure 1: activation patching, layer by layer, French and English pairs'
        out = [f'![{alt}]({fig_png})', '*' + text(cap) + '*']
        if det is not None:
            summ = find(det, lambda x: x.tag == 'summary')
            tab = find(det, lambda x: x.tag == 'table')
            out.append(f'<details><summary>{text(summ)}</summary>\n\n{table(tab)}\n\n</details>')
        return out
    out = []
    for k in n.kids:
        out += block(k, fig_png)
    return out


def main():
    src, dst = sys.argv[1], sys.argv[2]
    fig_png = sys.argv[3] if len(sys.argv) > 3 else 'figure1-patching.png'
    tree = Tree()
    tree.feed(open(src, encoding='utf-8').read())
    art = find(tree.root, lambda x: x.tag == 'article')
    blocks = [b for b in block(art, fig_png) if b.strip()]
    # title, then subtitle, then the byline
    if blocks[0].startswith('November') and blocks[1].startswith('# '):
        blocks[0], blocks[1], blocks[2] = blocks[1], blocks[2], blocks[0]
    md = '\n\n'.join(blocks) + '\n'
    md = html.unescape(md)
    open(dst, 'w', encoding='utf-8').write(md)
    print(dst, len(md.encode()), 'bytes', len(blocks), 'blocks')


if __name__ == '__main__':
    main()
