import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlparse

from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from bs4 import BeautifulSoup


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class FeatureRow:
    """One crawled page -> one ML feature row (plus a blank label column)."""
    url: str
    final_url: str = ""
    # URL features
    url_length: int = 0
    domain_length: int = 0
    is_ip_address: int = 0
    uses_https: int = 0
    cross_domain_redirect: int = 0
    num_subdomains: int = 0
    num_digits_in_url: int = 0
    num_special_chars: int = 0
    suspicious_tld: int = 0
    # HTML/DOM features
    scripts_count: int = 0
    external_scripts_count: int = 0
    iframes_count: int = 0
    hidden_iframes_count: int = 0
    forms_count: int = 0
    password_forms_external_action: int = 0
    links_count: int = 0
    external_links_ratio: float = 0.0
    meta_refresh_redirect: int = 0
    risky_download_links_count: int = 0
    # JS / obfuscation features
    js_length: int = 0
    js_entropy: float = 0.0
    has_eval: int = 0
    has_atob: int = 0
    has_from_char_code: int = 0
    has_document_write: int = 0
    has_unescape: int = 0
    has_hex_encoding: int = 0
    has_redirect_logic: int = 0
    # Target placeholder
    label: str = ""  # 0 = safe, 1 = risky (fill externally)
    # Bookkeeping
    error: str = ""  # non-empty if the fetch failed


# Column order used for the CSV header (kept in one place).
FEATURE_COLUMNS = [
    "url", "final_url",
    "url_length", "domain_length", "is_ip_address", "uses_https",
    "cross_domain_redirect", "num_subdomains", "num_digits_in_url",
    "num_special_chars", "suspicious_tld",
    "scripts_count", "external_scripts_count", "iframes_count",
    "hidden_iframes_count", "forms_count", "password_forms_external_action",
    "links_count", "external_links_ratio", "meta_refresh_redirect",
    "risky_download_links_count",
    "js_length", "js_entropy", "has_eval", "has_atob",
    "has_from_char_code", "has_document_write", "has_unescape",
    "has_hex_encoding", "has_redirect_logic",
    "label",
    "error",
]


# ---------------------------------------------------------------------------
# Feature extraction (pure, stateless)
# ---------------------------------------------------------------------------

class FeatureExtractor:
    """Turns a fetched page into a FeatureRow. No scoring, no verdicts."""

    SUSPICIOUS_TLDS = (".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".zip")
    RISKY_DOWNLOAD_EXTS = (
        ".exe", ".scr", ".bat", ".cmd", ".vbs", ".js", ".jar",
        ".apk", ".msi", ".ps1", ".zip",
    )

    @staticmethod
    def shannon_entropy(text: str) -> float:
        if not text:
            return 0.0
        freq = {ch: text.count(ch) / len(text) for ch in set(text)}
        return -sum(p * math.log2(p) for p in freq.values())

    @staticmethod
    def _is_ip(hostname: str) -> bool:
        return bool(re.match(r"^\d{1,3}(\.\d{1,3}){3}$", hostname or ""))

    def extract(
        self,
        start_url: str,
        final_url: str,
        soup: BeautifulSoup,
        links: list[str],
    ) -> FeatureRow:
        row = FeatureRow(url=start_url, final_url=final_url)
        parsed_final = urlparse(final_url)
        hostname = parsed_final.hostname or ""

        # ---------------- URL features ----------------
        row.url_length = len(final_url)
        row.domain_length = len(hostname)
        row.is_ip_address = int(self._is_ip(hostname))
        row.uses_https = int(parsed_final.scheme == "https")
        row.cross_domain_redirect = int(
            urlparse(start_url).netloc != urlparse(final_url).netloc
        )
        # subdomains: "a.b.example.com" -> 2 (exclude the registrable domain part)
        parts = [p for p in hostname.split(".") if p]
        row.num_subdomains = max(len(parts) - 2, 0)
        row.num_digits_in_url = sum(ch.isdigit() for ch in final_url)
        # special chars = anything not alphanumeric and not a URL structural char
        row.num_special_chars = sum(
            1 for ch in final_url
            if not ch.isalnum() and ch not in ":/.-_?&=%#"
        )
        row.suspicious_tld = int(any(hostname.endswith(t) for t in self.SUSPICIOUS_TLDS))

        # ---------------- HTML/DOM features ----------------
        scripts = soup.find_all("script")
        iframes = soup.find_all("iframe")
        forms = soup.find_all("form")

        row.scripts_count = len(scripts)
        row.external_scripts_count = sum(
            1 for s in scripts
            if s.get("src") and urlparse(urljoin(final_url, s["src"])).netloc
            and urlparse(urljoin(final_url, s["src"])).netloc != parsed_final.netloc
        )
        row.iframes_count = len(iframes)
        row.hidden_iframes_count = self._count_hidden_iframes(iframes)
        row.forms_count = len(forms)
        row.password_forms_external_action = self._count_external_pw_forms(
            forms, final_url, parsed_final.netloc
        )
        row.links_count = len(links)
        external_links = [
            l for l in links if urlparse(l).netloc and urlparse(l).netloc != parsed_final.netloc
        ]
        row.external_links_ratio = (
            len(external_links) / len(links) if links else 0.0
        )
        row.meta_refresh_redirect = int(
            self._has_meta_refresh(soup)
        )
        row.risky_download_links_count = sum(
            1 for l in links
            if urlparse(l).path.lower().endswith(self.RISKY_DOWNLOAD_EXTS)
        )

        # ---------------- JS / obfuscation features ----------------
        combined_js = "\n".join(s.get_text(" ", strip=True) for s in scripts)
        row.js_length = len(combined_js)
        row.js_entropy = self.shannon_entropy(combined_js)
        row.has_eval = int(bool(re.search(r"eval\s*\(", combined_js, re.I)))
        row.has_atob = int(bool(re.search(r"atob\s*\(", combined_js, re.I)))
        row.has_from_char_code = int(
            bool(re.search(r"fromCharCode\s*\(", combined_js, re.I))
        )
        row.has_document_write = int(
            bool(re.search(r"document\.write\s*\(", combined_js, re.I))
        )
        row.has_unescape = int(bool(re.search(r"unescape\s*\(", combined_js, re.I)))
        row.has_hex_encoding = int(
            bool(re.search(r"(?:\\x[0-9a-fA-F]{2}){5,}", combined_js))
        )
        row.has_redirect_logic = int(self._has_redirect_logic(combined_js))

        return row

    @staticmethod
    def _count_hidden_iframes(iframes) -> int:
        count = 0
        for frame in iframes:
            style = (frame.get("style") or "").replace(" ", "").lower()
            if (
                frame.has_attr("hidden")
                or frame.get("width") in ("0", "1")
                or frame.get("height") in ("0", "1")
                or "display:none" in style
                or "visibility:hidden" in style
            ):
                count += 1
        return count

    @staticmethod
    def _count_external_pw_forms(forms, final_url: str, site_netloc: str) -> int:
        count = 0
        for form in forms:
            has_pw = form.find(
                "input", attrs={"type": re.compile("^password$", re.I)}
            ) is not None
            if not has_pw:
                continue
            action_host = urlparse(urljoin(final_url, form.get("action") or "")).netloc
            if action_host and action_host != site_netloc:
                count += 1
        return count

    @staticmethod
    def _has_meta_refresh(soup: BeautifulSoup) -> bool:
        meta = soup.find("meta", attrs={"http-equiv": re.compile("^refresh$", re.I)})
        return bool(meta and "url=" in (meta.get("content") or "").lower())

    @staticmethod
    def _has_redirect_logic(js: str) -> bool:
        patterns = [
            r"window\.location\s*=",
            r"location\.replace\s*\(",
            r"location\.href\s*=",
            r"setTimeout\s*\([^)]*location",
        ]
        return any(re.search(p, js, re.I) for p in patterns)


# ---------------------------------------------------------------------------
# Crawler (data collection only)
# ---------------------------------------------------------------------------

class FeatureCrawler:
    """Breadth-first crawler that emits FeatureRows. No scoring/verdicts."""

    def __init__(
        self,
        max_depth: int = 0,
        max_pages: int = 200,
        timeout: int = 8,
        delay: float = 0.0,
    ) -> None:
        self.max_depth = max_depth
        self.max_pages = max_pages
        self.timeout = timeout
        self.delay = delay
        self.extractor = FeatureExtractor()
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "MLFeatureCrawler/1.0"})

    def _extract_links(self, base_url: str, soup: BeautifulSoup) -> list[str]:
        found: list[str] = []
        for tag, attr in [
            ("a", "href"), ("script", "src"), ("iframe", "src"), ("link", "href"),
        ]:
            for el in soup.find_all(tag):
                raw = el.get(attr)
                if not raw:
                    continue
                resolved = urljoin(base_url, raw.strip())
                parsed = urlparse(resolved)
                if parsed.scheme in ("http", "https"):
                    found.append(resolved)
        return list(dict.fromkeys(found))

    def _fetch_one(self, url: str) -> FeatureRow:
        try:
            response = requests.get(
                url,
                timeout=self.timeout,
                allow_redirects=True,
                headers={"User-Agent": "MLFeatureCrawler/1.0"},
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            return FeatureRow(url=url, final_url=url, error=str(exc))

        soup = BeautifulSoup(response.text, "html.parser")
        links = self._extract_links(response.url, soup)
        return self.extractor.extract(
            start_url=url,
            final_url=response.url,
            soup=soup,
            links=links,
        )

    def crawl(self, seed_urls: list[str]) -> list[FeatureRow]:
        rows: list[FeatureRow] = []
        with ThreadPoolExecutor(max_workers=20) as ex:
            futures = [
                ex.submit(self._fetch_one, url)
                for url in seed_urls[:self.max_pages]
            ]
            for fut in as_completed(futures):
                rows.append(fut.result())
        return rows

    def close(self) -> None:
        self.session.close()


# ---------------------------------------------------------------------------
# URL input helpers
# ---------------------------------------------------------------------------

def load_urls_from_text(path: str) -> list[str]:
    """Read one URL per line; skip blanks/comments; dedupe."""
    urls: list[str] = []
    seen: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            if not raw.startswith(("http://", "https://")):
                raw = "http://" + raw
            if not urlparse(raw).netloc:
                continue
            if raw not in seen:
                seen.add(raw)
                urls.append(raw)
    return urls


def load_urls_from_csv(
    path: str, url_col_index: int = 1, has_header: bool = False
) -> list[str]:
    """CSV reader (column 0 = numbering, column 1 = URL by default)."""
    urls: list[str] = []
    seen: set[str] = set()
    with open(path, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.reader(f), start=1):
            if i == 1 and has_header:
                continue
            if len(row) <= url_col_index:
                continue
            raw = row[url_col_index].strip()
            if not raw:
                continue
            if not raw.startswith(("http://", "https://")):
                raw = "http://" + raw
            if not urlparse(raw).netloc:
                continue
            if raw not in seen:
                seen.add(raw)
                urls.append(raw)
    return urls


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def export_csv(rows: list[FeatureRow], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FEATURE_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({col: getattr(r, col) for col in FEATURE_COLUMNS})
    print(f"[export] wrote {len(rows)} rows to {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent

    # clean_urls.csv has a single "url" column + header
    seeds = load_urls_from_csv(
        str(base_dir / "clean_urls.csv"),
        url_col_index=0,
        has_header=True,
    )

    MAX_DEPTH = 0
    MAX_PAGES = 200
    TIMEOUT = 8
    seeds = seeds[:MAX_PAGES]

    crawler = FeatureCrawler(max_depth=MAX_DEPTH, max_pages=MAX_PAGES, timeout=TIMEOUT)
    try:
        rows = crawler.crawl(seeds)
        export_csv(rows, str(base_dir / "extracted_features.csv"))
    finally:
        crawler.close()