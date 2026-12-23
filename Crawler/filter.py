import csv
import re
from pathlib import Path
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# Infrastructure / CDN / DNS apex domains that are never real websites.
# ---------------------------------------------------------------------------

INFRA_SUFFIXES = (
    # Akamai
    ".akamai.net", ".akamaiedge.net", ".akadns.net", ".akamaihd.net",
    ".akamaized.net", ".edgekey.net", ".edgesuite.net", ".edgekey1.net",
    # CloudFront / AWS
    ".cloudfront.net", ".amazonaws.com", ".aws.dev", ".awsstatic.com",
    # Azure / Microsoft
    ".azurefd.net", ".azurewebsites.net", ".trafficmanager.net",
    ".msedge.net", ".microsoftonline.com", ".windows.net", ".office.net",
    ".office365.com", ".sharepoint.com", ".static.microsoft",
    ".spo-msedge.net", ".spov-msedge.net", ".ax-msedge.net",
    ".tm-azurefd.net", ".cloud.microsoft",
    # Google
    ".googleapis.com", ".gstatic.com", ".googlevideo.com", ".gvt1.com",
    ".gvt2.com", ".googleusercontent.com", ".googlesyndication.com",
    ".googletagmanager.com", ".googledomains.com", ".2mdn.net",
    ".doubleclick.net", ".youtube-nocookie.com", ".ytimg.com",
    # Facebook / Meta
    ".fbcdn.net", ".cdninstagram.com",
    # Netflix
    ".nflxso.net", ".nflximg.com", ".nflxvideo.net",
    # Apple
    ".aaplimg.com", ".apple-dns.net",
    # Cloudflare
    ".cloudflare.net", ".cloudflare-dns.com", ".workers.dev", ".pages.dev",
    # Fastly
    ".fastly.net", ".fastly-edge.com",
    # DNS / registry infrastructure
    ".gtld-servers.net", ".root-servers.net", ".domaincontrol.com",
    ".dns-parking.com", ".dnsowl.com", ".registrar-servers.com",
    ".jomodns.com", ".nic.ru", ".reg.ru",
    # Misc CDN
    ".h264.io", ".pv-cdn.net", ".trbcdn.net", ".ksyuncdn.com",
    ".okcdn.ru", ".tbcache.com",
)

# Bare apex domains known to be infra / parking / redirect-only.
INFRA_EXACT = {
    "akamai.net", "akamaiedge.net", "akadns.net", "cloudfront.net",
    "googleapis.com", "gstatic.com", "googletagmanager.com",
    "trafficmanager.net", "gtld-servers.net", "apple-dns.net",
    "domaincontrol.com", "dns-parking.com", "azurewebsites.net",
    "static.microsoft", "aws.dev", "amazon.dev", "cloudflare.net",
    "fastly-edge.com", "root-servers.net", "spov-msedge.net",
    "ax-msedge.net", "nflxso.net", "nflximg.com", "ytimg.com",
    "cdninstagram.com", "office.net", "sharepoint.com",
    "amazon-adsystem.com", "goo.gl", "forms.gle",
}

# Legit sites that routinely block scrapers. Kept by default; flip
# drop_blocked=True to remove them too.
BLOCKED_HOSTS = {
    "twitter.com", "x.com", "tiktok.com", "tiktokcdn.com", "tiktokv.com",
    "baidu.com", "qq.com", "nytimes.com", "webex.com", "epicgames.com",
    "amazon.com", "office365.com", "appsflyersdk.com", "okcdn.ru",
    "mybluehost.me", "nih.gov",
}

INFRA_LABEL_RE = re.compile(
    r"^(?:cdn|edge|static|img|assets?|media|s3|ec2|elb|dns|ns\d*|"
    r"mx\d*|mail|smtp|pop|imap|vpn|proxy|gw|lb|api-gw)[.-]",
    re.I,
)


def normalize_host(raw_url: str) -> str:
    if not raw_url.startswith(("http://", "https://")):
        raw_url = "https://" + raw_url
    return (urlparse(raw_url).hostname or "").lower().rstrip(".")


def is_infrastructure(host: str) -> tuple[bool, str]:
    if not host:
        return True, "empty host"
    if host in INFRA_EXACT:
        return True, "known infra apex"
    for suffix in INFRA_SUFFIXES:
        if host.endswith(suffix):
            return True, f"infra suffix {suffix}"
    if INFRA_LABEL_RE.match(host):
        return True, "infra-style subdomain label"
    return False, ""


def is_apex_without_path(raw_url: str, host: str) -> bool:
    parsed = urlparse(
        raw_url if raw_url.startswith(("http://", "https://")) else "https://" + raw_url
    )
    path = parsed.path or "/"
    if path not in ("/", ""):
        return False
    if host.startswith("www."):
        return False
    labels = [p for p in host.split(".") if p]
    return len(labels) == 2


def load_and_filter(
    in_path: str,
    out_clean_csv: str,
    out_report_csv: str,
    drop_blocked: bool = False,
    url_col_index: int = 1,
    has_header: bool = False,
) -> None:
    kept: list[str] = []
    dropped: list[tuple[str, str]] = []
    seen: set[str] = set()

    with open(in_path, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.reader(f), start=1):
            if i == 1 and has_header:
                continue
            if len(row) <= url_col_index:
                dropped.append((str(row), "too few columns"))
                continue

            raw = row[url_col_index].strip()
            if not raw:
                dropped.append((raw, "empty"))
                continue

            host = normalize_host(raw)
            drop, reason = is_infrastructure(host)
            if drop:
                dropped.append((raw, reason))
                continue

            if is_apex_without_path(raw, host):
                dropped.append((raw, "bare apex, no www/path"))
                continue

            if drop_blocked and host in BLOCKED_HOSTS:
                dropped.append((raw, "known scraper-blocked host"))
                continue

            if raw in seen:
                continue
            seen.add(raw)
            kept.append(raw)

    # ---- write clean URLs as CSV (this is what the crawler consumes) ----
    with open(out_clean_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["url"])          # single column header
        for u in kept:
            w.writerow([u])

    # ---- drop report (for auditing / tuning) ----
    with open(out_report_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["url", "drop_reason"])
        w.writerows(dropped)

    total = len(kept) + len(dropped)
    print(f"[filter] input rows : {total}")
    print(f"[filter] kept       : {len(kept)} ({len(kept)/total:.1%})")
    print(f"[filter] dropped    : {len(dropped)} ({len(dropped)/total:.1%})")
    print(f"[filter] clean CSV  -> {out_clean_csv}")
    print(f"[filter] drop report-> {out_report_csv}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent

    load_and_filter(
        in_path=str(base / "top-1m.csv"),
        out_clean_csv=str(base / "clean_urls.csv"),
        out_report_csv=str(base / "filtered_out.csv"),
        drop_blocked=False,
        url_col_index=1,
        has_header=False,
    )