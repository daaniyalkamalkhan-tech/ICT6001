"""Known link-shortening services.

A shortened link hides its real destination, and finding that destination
needs a network request, which this tool never makes. Links on these
services therefore always get the "Unsure" verdict (FR6).
"""

SHORTENER_DOMAINS = frozenset(
    {
        "bit.ly", "bitly.com", "tinyurl.com", "t.co", "goo.gl", "ow.ly",
        "is.gd", "v.gd", "buff.ly", "cutt.ly", "rebrand.ly", "rb.gy",
        "t.ly", "tiny.cc", "shorturl.at", "s.id", "lnkd.in", "qrco.de",
        "bit.do", "shorte.st", "adf.ly", "tr.im", "x.co", "soo.gd",
        "short.io", "shor.by", "linktr.ee", "u.to", "clck.ru", "urlz.fr",
        "2u.pm", "rotf.lol", "bl.ink", "t2m.io", "spoo.me", "tinu.be",
        "dub.sh", "l.ead.me", "surl.li", "shorturl.asia", "gg.gg",
        "trib.al", "urlr.me", "1url.com", "kutt.it", "ulvis.net",
    }
)
