import base64
import html
import re
from typing import Tuple
from urllib.parse import parse_qs, unquote, urlparse

import httpx
import trafilatura


CLICKBAIT_PATTERNS = [
    r"\b(gawat|parah|anjlok|terjun bebas|meledak|mengerikan|heboh|geger|bikin kaget|waspada)\b",
    r"\b(ternyata|begini nasib|siap-siap|tak disangka|meroket|cuan gede|auto kaya)\b",
    r"[!?]{2,}",
]

TOPIC_KEYWORDS = {
    "MONETER": ["bi-rate", "bi rate", "suku bunga", "bank indonesia", "rupiah", "kurs", "moneter", "srbi", "the fed"],
    "FISKAL": ["apbn", "pajak", "ppn", "cukai", "kemenkeu", "sri mulyani", "purbaya", "subsidi", "defisit", "fiskal"],
    "PASAR_MODAL": ["ihsg", "bursa", "saham", "lq45", "idx", "bei", "investor asing", "net buy", "net sell", "obligasi"],
    "SEKTOR_RIIL": ["inflasi", "ihk", "bps", "daya beli", "pangan", "beras", "bbm", "ekspor", "impor", "phk", "umkm"],
}

PUBLISHER_DOMAIN_MAP = {
    "bank indonesia": "bi.go.id",
    "bi.go.id": "bi.go.id",
    "badan pusat statistik": "bps.go.id",
    "bps": "bps.go.id",
    "kementerian keuangan": "kemenkeu.go.id",
    "kemenkeu": "kemenkeu.go.id",
    "ojk": "ojk.go.id",
    "cnbc indonesia": "cnbcindonesia.com",
    "kontan": "kontan.co.id",
    "kontan.co.id": "kontan.co.id",
    "bisnis.com": "bisnis.com",
    "bisnis indonesia": "bisnis.com",
    "investor daily": "investor.id",
    "investor.id": "investor.id",
    "bloomberg technoz": "bloombergtechnoz.com",
    "katadata": "katadata.co.id",
    "katadata.co.id": "katadata.co.id",
    "antara": "antaranews.com",
    "antara news": "antaranews.com",
    "kompas.com": "kompas.com",
    "tempo.co": "tempo.co",
    "detikfinance": "finance.detik.com",
    "detik finance": "finance.detik.com",
    "detikcom": "detik.com",
    "cnn indonesia": "cnnindonesia.com",
    "liputan6.com": "liputan6.com",
    "kumparan": "kumparan.com",
    "okezone": "okezone.com",
    "sindonews": "sindonews.com",
    "idn times": "idntimes.com",
    "idx channel": "idxchannel.com",
    "idxchannel": "idxchannel.com",
    "investing.com": "id.investing.com",
}


def clean_html_text(text: str) -> str:
    """Membersihkan tag HTML, entitas &nbsp;/&amp;, dan spasi berlebih."""
    if not text:
        return ""
    unescaped = html.unescape(text)
    no_tags = re.sub(r"<[^>]+>", " ", unescaped)
    normalized = re.sub(r"[\xa0\s]+", " ", no_tags).strip()
    return normalized


def _extract_domain_from_title(raw_title: str) -> str:
    """Mengekstrak domain penerbit dari akhiran judul agregator RSS (misal: '... - CNBC Indonesia')."""
    if " - " not in raw_title:
        return ""
    publisher_part = raw_title.rsplit(" - ", 1)[-1].strip().lower()
    if publisher_part in PUBLISHER_DOMAIN_MAP:
        return PUBLISHER_DOMAIN_MAP[publisher_part]
    for key, domain in PUBLISHER_DOMAIN_MAP.items():
        if key in publisher_part:
            return domain
    # Jika berbentuk nama domain langsung (misal 'ekonomi.bisnis.com')
    if "." in publisher_part and " " not in publisher_part:
        return publisher_part.replace("www.", "")
    return ""


def resolve_actual_source(raw_url: str, raw_title: str = "") -> Tuple[str, str]:
    """Mengurai URL redirect Bing/Google News dan memetakan domain penerbit aslinya."""
    parsed = urlparse(raw_url)
    target_url = raw_url

    # 1. Decode parameter Bing News redirect (?url=... atau ?u=a1...)
    if "bing.com" in parsed.netloc:
        qs = parse_qs(parsed.query)
        if "url" in qs and qs["url"]:
            target_url = unquote(qs["url"][0])
        elif "u" in qs and qs["u"]:
            encoded = qs["u"][0]
            if encoded.startswith("a1"):
                try:
                    padded = encoded[2:] + "=" * (-len(encoded[2:]) % 4)
                    target_url = base64.urlsafe_b64decode(padded).decode("utf-8", errors="ignore")
                except Exception:
                    pass

    # 2. Ikuti HTTP redirect ringan jika masih berupa agregator
    if "news.google.com" in urlparse(target_url).netloc or "bing.com" in urlparse(target_url).netloc:
        try:
            with httpx.Client(follow_redirects=True, timeout=6.0, headers={"User-Agent": "Mozilla/5.0"}) as client:
                resp = client.head(target_url)
                if resp.url and "google.com" not in resp.url.host and "bing.com" not in resp.url.host:
                    target_url = str(resp.url)
        except Exception:
            pass

    clean_parsed = urlparse(target_url)
    domain = clean_parsed.netloc.lower().replace("www.", "").strip()

    # 3. Fallback cerdas dari metadata judul RSS jika URL terenkripsi Google News
    if not domain or "bing.com" in domain or "google.com" in domain:
        title_domain = _extract_domain_from_title(clean_html_text(raw_title))
        domain = title_domain if title_domain else "default_unknown"

    return target_url, domain


def extract_clean_article(url: str, fallback_summary: str = "") -> str:
    """Mengekstrak isi bersih artikel berita tanpa teks iklan/navigasi HTML menggunakan Trafilatura."""
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            extracted = trafilatura.extract(
                downloaded,
                include_comments=False,
                include_tables=False,
                no_fallback=False,
            )
            if extracted and len(extracted.strip()) >= 50:
                paragraphs = [clean_html_text(p) for p in extracted.split("\n") if len(p.strip()) > 30]
                lead_text = " ".join(paragraphs[:3]) if paragraphs else clean_html_text(extracted)
                return lead_text[:1200]
    except Exception:
        pass

    return clean_html_text(fallback_summary)[:1200]


def classify_macro_topic(text: str) -> str:
    """Memetakan artikel ke 4 sub-isu makroekonomi pada dim_macro_topic."""
    lowered = text.lower()
    scores = {topic: 0 for topic in TOPIC_KEYWORDS}
    for topic, keywords in TOPIC_KEYWORDS.items():
        for kw in keywords:
            if kw in lowered:
                scores[topic] += 1
    best_topic = max(scores, key=scores.get)
    return best_topic if scores[best_topic] > 0 else "PASAR_MODAL"


def calculate_clickbait_index(title: str, lead_paragraph: str) -> Tuple[float, bool]:
    """Menghitung Sensationalism / Clickbait Index (0.000 - 1.000) berdasarkan pola judul provokatif."""
    title_lower = title.lower()
    hits = 0
    for pattern in CLICKBAIT_PATTERNS:
        if re.search(pattern, title_lower):
            hits += 1

    words = [w for w in title.split() if len(w) > 2]
    caps_ratio = (sum(1 for w in words if w.isupper()) / len(words)) if words else 0.0

    lead_has_data = bool(re.search(r"\b(\d+[,.]?\d*\s*(%|persen|triliun|miliar|poin|bps))\b", lead_paragraph.lower()))
    penalty_no_data = 0.20 if (hits > 0 and not lead_has_data) else 0.0

    raw_score = min(1.0, (hits * 0.28) + (caps_ratio * 0.40) + penalty_no_data)
    score = round(raw_score, 3)
    return score, (score >= 0.55)