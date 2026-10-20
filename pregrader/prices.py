"""Optional PriceCharting lookup (Grade 9 and PSA 10). Fails quietly when offline."""
import html
import re
import os
import socket
import ssl
import urllib.parse
import urllib.request

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
BASE = "https://www.pricecharting.com"


def online(timeout=2.0):
    try:
        socket.create_connection(("www.pricecharting.com", 443), timeout=timeout).close()
        return True
    except OSError:
        return False


def _ctx():
    ctx = ssl.create_default_context()
    for ca in ("/etc/ssl/cert.pem", "/private/etc/ssl/cert.pem"):  # macOS system roots (bundled Python may lack its own)
        if os.path.exists(ca):
            try:
                ctx.load_verify_locations(ca); break
            except Exception:
                pass
    return ctx


def _get(url, timeout=10):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "en-US"})
    with urllib.request.urlopen(req, timeout=timeout, context=_ctx()) as r:
        return r.geturl(), r.read().decode("utf-8", "replace")


def _text(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def parse_product(url, page):
    m = re.search(r"<title>([^<]*)", page)
    parts = [p.strip() for p in html.unescape(m.group(1)).split("|")] if m else [url]
    title = parts[0].replace(" Prices", "")
    if len(parts) > 1 and parts[1]:
        title += " (" + parts[1] + ")"
    i = page.find('id="full-prices"')
    out = dict(title=title, url=url)
    if i < 0:
        return out
    t = _text(page[i:i + 6000])
    for key, label in (("ungraded", "Ungraded"), ("grade9", "Grade 9"), ("psa10", "PSA 10"), ("cgc10", "CGC 10"), ("grade95", "Grade 9.5")):
        m = re.search(r"(?<![\w.])" + re.escape(label) + r" (\$[\d,]+\.\d\d|-)", t)
        if m:
            out[key] = m.group(1)
    return out


def lookup(query, max_results=4):
    """Returns list of dicts: title, url, ungraded, grade9, psa10.  [] when offline / nothing found."""
    if not query.strip() or not online():
        return None
    q = urllib.parse.quote_plus(query.strip())
    try:
        url, page = _get("%s/search-products?q=%s&type=prices" % (BASE, q))
    except Exception:
        return None
    if "/game/" in url:
        return [parse_product(url, page)]
    links = []
    for m in re.finditer(r'<td class="title">\s*<a href="(https://www\.pricecharting\.com/game/[^"]+)"', page):
        if m.group(1) not in links:
            links.append(m.group(1))
    res = []
    for link in links[:max_results]:
        try:
            u, p = _get(link)
            res.append(parse_product(u, p))
        except Exception:
            continue
    return res
