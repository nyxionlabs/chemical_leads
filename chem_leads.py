#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
chem_leads.py

Find US companies that likely USE (not just supply) your chemicals.
- Discovery via SerpAPI (US-biased, supplier-filtered) or MANUAL mode.
- Optional contact enrichment via Hunter (full | search_only | off).
- SerpAPI email fallback and alias generation when Hunter is off/limited.
- Outputs include company_url so you know exactly which company the contact belongs to.

Usage examples:
  # SerpAPI + NO Hunter (avoids Hunter limits)
  python chem_leads.py --input chemicals.csv --output leads.csv --mode serpapi --hunter_mode off --serpapi_key $SERPAPI_KEY

  # MANUAL discovery (no APIs needed): writes discovery_queries.csv only
  python chem_leads.py --input chemicals.csv --output leads.csv --mode manual

  # SerpAPI with Hunter search-only (saves Hunter credits)
  python chem_leads.py --input chemicals.csv --output leads.csv --mode serpapi --hunter_mode search_only --serpapi_key $SERPAPI_KEY --hunter_key $HUNTER_KEY

Dependencies:
  pip install requests pandas jinja2 python-dotenv
"""

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests
from jinja2 import Template

EMAIL_DIR = "emails"
CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True, parents=True)

HUNTER_DOMAIN_CACHE = CACHE_DIR / "hunter_domain.jsonl"
HUNTER_VERIFY_CACHE = CACHE_DIR / "hunter_verify.jsonl"
DISCOVERY_QUERIES_CSV = "discovery_queries.csv"

EMAIL_TEMPLATE = """Subject: We can supply {{ chemical }} - California Chemical

Hi {{ contact_name }},

I came across {{ company_name }} while researching companies working with {{ chemical }} ({{ discovery_hint }}).
We supply high-purity {{ chemical }} for use in {{ typical_uses }} and can share COA/MSDS and a sample.

Quick details:
- Product: {{ chemical }}
- Typical purity/grade: {{ purity }}
- Lead time: {{ lead_time }}

Would a quick 15-minute call next week be useful to review specs and pricing? If you are not the right person,
could you point me to the best contact for purchasing or R&D?

Thanks,
Zain - California Chemical
zeke.e@californiachemical.com
"""

# ----------------- Utilities -----------------

def safe_domain(url_or_domain: str) -> str:
    if not url_or_domain:
        return ""
    u = url_or_domain.strip()
    u = re.sub(r"^https?://", "", u, flags=re.I)
    u = u.split("/")[0].split("?")[0]
    if u.lower().startswith("www."):
        u = u[4:]
    return u.lower()

def to_company_url(domain: str, link: str) -> str:
    d = safe_domain(domain)
    if link and link.startswith("http"):
        return link
    return f"https://{d}" if d else ""

BLOCKLIST_DOMAINS = set([
    "en.wikipedia.org", "wikipedia.org", "pubchem.ncbi.nlm.nih.gov", "nih.gov",
    "drugbank.com", "sciencedirect.com", "researchgate.net", "linkedin.com",
    "facebook.com", "twitter.com", "x.com", "youtube.com", "reddit.com",
    "patents.google.com", "google.com", "bing.com", "yahoo.com", "thomasnet.com",
    "amazon.com", "ebay.com", "alibaba.com", "aliexpress.com",
    "pubmed.ncbi.nlm.nih.gov", "cdc.gov", "epa.gov", "osha.gov",
])

NON_US_CCTLD_SUFFIXES = tuple([
    ".uk", ".co.uk", ".de", ".fr", ".it", ".es", ".nl", ".se", ".no", ".dk",
    ".fi", ".pl", ".cz", ".sk", ".hu", ".ro", ".bg", ".gr", ".pt", ".ie",
    ".ru", ".ua", ".tr",
    ".cn", ".hk", ".tw", ".jp", ".kr", ".sg", ".my", ".th", ".vn", ".ph", ".id",
    ".au", ".nz",
    ".br", ".ar", ".mx", ".cl", ".co",
    ".za", ".ng", ".eg", ".ma"
])

COMPANY_TLDS = (".com", ".co", ".io", ".us", ".net", ".biz", ".org")

INTERESTING_TITLE_WORDS = [
    "coating", "adhesive", "sealant", "polymer", "resin", "paint", "ink",
    "pharma", "cosmetic", "food", "flavor", "fragrance", "electroplating",
    "battery", "lithium", "anode", "cathode", "lubricant", "additive",
    "surfactant", "detergent", "cleaner", "degreaser", "formulation",
    "manufacturer", "formulator", "blending", "compound", "converter",
    "automotive", "aerospace", "electronics", "packaging", "household",
    "application", "used in", "production", "plant"
]

SUPPLIER_NEGATIVE_TERMS = [
    "supplier", "suppliers", "distributor", "distributors", "wholesale", "wholesaler",
    "vendor", "vendors", "reseller", "trader", "trading", "marketplace", "catalog",
    "stockist", "importer", "exporter", "lab supply", "reagent supplier"
]

def look_like_company_domain(domain: str) -> bool:
    if not domain or domain in BLOCKLIST_DOMAINS:
        return False
    if domain.endswith(NON_US_CCTLD_SUFFIXES):
        return False
    if not domain.endswith(COMPANY_TLDS) and "." not in domain:
        return False
    common_bad = ("wikipedia", "google", "bing", "yahoo", "facebook", "linkedin", "youtube", "reddit", "thomasnet")
    if any(b in domain for b in common_bad):
        return False
    return True

def looks_like_supplier(domain: str, title: str) -> bool:
    text = f"{domain} {title}".lower()
    return any(term in text for term in SUPPLIER_NEGATIVE_TERMS)

def guess_company_from_domain_or_title(domain: str, title: str) -> str:
    if title:
        parts = re.split(r"[\-|–|—]|·|\|", title)
        if parts:
            t = parts[0].strip()
            if 2 <= len(t) <= 80:
                return t
    root = domain.split(".")[0]
    return root.capitalize()

# ----------------- SerpAPI discovery (US bias + anti-supplier) -----------------

def build_serp_queries(chemical: str) -> List[str]:
    c = chemical.strip()
    neg = "-supplier -suppliers -distributor -distributors -wholesale -vendor -vendors -trader -trading -marketplace -catalog -stockist -importer -exporter -thomasnet"
    base_industries = '("coatings" OR "adhesives" OR "resin" OR "polymer" OR "paint" OR "ink" OR "cosmetics" OR "pharma" OR "food" OR "beverage" OR "battery" OR "electronics" OR "automotive")'
    return [
        f'"{c}" ("used in" OR "application" OR "formulation" OR "process") {base_industries} {neg}',
        f'"{c}" ("manufacturer" OR "formulator" OR "plant" OR "production") {base_industries} {neg}',
        f'"{c}" ("technical data sheet" OR "TDS") {base_industries} {neg}',
        f'"{c}" site:.us {neg}',
        f'"{c}" site:.com {neg}',
    ]

def serpapi_search(q: str, serp_key: str, num: int = 10) -> Dict:
    url = "https://serpapi.com/search.json"
    params = {
        "engine": "google",
        "q": q,
        "num": num,
        "location": "United States",
        "gl": "us",
        "hl": "en",
        "google_domain": "google.com",
        "api_key": serp_key
    }
    r = requests.get(url, params=params, timeout=30)
    if r.status_code != 200:
        try:
            print(f"[SerpAPI] HTTP {r.status_code} for query: {q}")
            print(f"[SerpAPI] Body: {r.text[:400]}")
        except Exception:
            pass
        raise RuntimeError(f"serpapi_http_{r.status_code}")
    return r.json()

def discover_companies_via_serpapi(chemical: str, serp_key: str, per_query: int = 10, max_domains: int = 20, sleep_s: float = 1.0) -> List[Dict]:
    queries = build_serp_queries(chemical)
    seen = set()
    results: List[Dict] = []
    for q in queries:
        data = serpapi_search(q, serp_key, num=per_query)
        blocks = []
        if "organic_results" in data:
            blocks.extend(data.get("organic_results", []))
        if "news_results" in data:
            blocks.extend(data.get("news_results", []))
        for item in blocks:
            title = item.get("title") or ""
            link = item.get("link") or item.get("news_url") or ""
            display_link = item.get("displayed_link") or ""
            domain = safe_domain(link or display_link)
            if not look_like_company_domain(domain):
                continue
            if looks_like_supplier(domain, title):
                continue
            if domain in seen:
                continue
            results.append({
                "domain": domain,
                "company_name": guess_company_from_domain_or_title(domain, title),
                "title": title,
                "link": link,
                "reason": f"US-biased match for '{chemical}': {title}"
            })
            seen.add(domain)
            if len(results) >= max_domains:
                break
        if len(results) >= max_domains:
            break
        time.sleep(sleep_s)
    return results

# ----------------- Manual discovery (no API) -----------------

def build_manual_queries(chemical: str) -> List[str]:
    c = chemical.strip()
    neg = "-supplier -suppliers -distributor -distributors -wholesale -vendor -vendors -trader -trading -marketplace -catalog -stockist -importer -exporter -thomasnet"
    base_industries = '("coatings" OR "adhesives" OR "resin" OR "polymer" OR "paint" OR "ink" OR "cosmetics" OR "pharma" OR "food" OR "beverage" OR "battery" OR "electronics" OR "automotive")'
    return [
        f'site:.us "{c}" ("used in" OR "application" OR "formulation" OR "process") {base_industries} {neg}',
        f'site:.com "{c}" ("manufacturer" OR "formulator" OR "plant" OR "production") {base_industries} {neg}',
        f'"{c}" "technical data sheet" "TDS" {base_industries} {neg}',
        f'"{c}" SDS "application" {base_industries} {neg}',
        f'"{c}" "case study" {base_industries} {neg}'
    ]

def write_discovery_queries(chemicals: List[str]) -> None:
    rows = []
    for chem in chemicals:
        for q in build_manual_queries(chem):
            rows.append({"chemical": chem, "google_query": q})
    pd.DataFrame(rows).to_csv(DISCOVERY_QUERIES_CSV, index=False)
    print(f"[manual] Wrote {DISCOVERY_QUERIES_CSV} with Google-ready queries.")

# ----------------- SerpAPI email fallback (no Hunter needed) -----------------

EMAIL_REGEX = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I)

def serpapi_emails_from_domain(domain: str, serp_key: str, per_query: int = 10, sleep_s: float = 0.8) -> List[str]:
    domain = safe_domain(domain)
    queries = [
        f'site:{domain} "@{domain}"',
        f'site:{domain} (email OR contact OR procurement OR purchasing OR sourcing OR "R&D" OR lab)',
        f'site:{domain} ("mailto:" OR "@{domain}")'
    ]
    found = set()
    for q in queries:
        try:
            data = serpapi_search(q, serp_key, num=per_query)
        except Exception as e:
            print(f"[SerpAPI email] query error {domain}: {e}")
            continue
        blocks = data.get("organic_results", [])
        for item in blocks:
            snippet = " ".join([
                item.get("snippet") or "",
                item.get("title") or "",
                item.get("displayed_link") or ""
            ])
            for m in EMAIL_REGEX.findall(snippet):
                m2 = m.lower()
                if m2.endswith("@" + domain) or m2.split("@")[-1] == domain:
                    found.add(m2)
        time.sleep(sleep_s)
    return sorted(found)

GENERIC_ALIASES = [
    "purchasing", "procurement", "sourcing", "buying", "supplierquality",
    "supplychain", "materials", "rd", "r&d", "lab", "quality", "qa", "qc",
    "engineering", "plant", "operations", "info", "contact"
]

def generate_alias_emails(domain: str) -> List[str]:
    d = safe_domain(domain)
    return [f"{alias}@{d}" for alias in GENERIC_ALIASES]

# ----------------- Hunter (with caching and modes) -----------------

def _read_cache(path: Path) -> Dict:
    if not path.exists():
        return {}
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                out[obj["key"]] = obj["value"]
            except Exception:
                continue
    return out

def _append_cache(path: Path, key: str, value: Dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "value": value}) + "\n")

def hunter_domain_search(domain: str, hunter_key: str, limit: int = 10) -> Dict:
    limit = max(1, min(int(limit or 10), 10))
    cache_key = f"{domain}:{limit}"
    cache = _read_cache(HUNTER_DOMAIN_CACHE)
    if cache_key in cache:
        return cache[cache_key]
    url = "https://api.hunter.io/v2/domain-search"
    params = {"domain": domain, "api_key": hunter_key, "limit": limit}
    try:
        r = requests.get(url, params=params, timeout=30)
    except requests.RequestException as e:
        print(f"[Hunter] request error for {domain}: {e}")
        return {"error": {"type": "network_error", "message": str(e)}}
    if r.status_code != 200:
        try:
            err = r.json()
        except Exception:
            err = {"raw": r.text}
        print(f"[Hunter] domain-search {r.status_code} for {domain}: {err}")
        if r.status_code in (400, 402, 403, 429):
            return {"error": {"type": "plan_or_limit", "status": r.status_code, "payload": err}}
        return {"error": {"type": "http_error", "status": r.status_code, "payload": err}}
    data = r.json()
    _append_cache(HUNTER_DOMAIN_CACHE, cache_key, data)
    return data

def hunter_verify(email: str, hunter_key: str) -> Dict:
    cache_key = email.lower()
    cache = _read_cache(HUNTER_VERIFY_CACHE)
    if cache_key in cache:
        return cache[cache_key]
    url = "https://api.hunter.io/v2/email-verifier"
    params = {"email": email, "api_key": hunter_key}
    try:
        r = requests.get(url, params=params, timeout=30)
    except requests.RequestException as e:
        return {"error": {"type": "network_error", "message": str(e)}}
    if r.status_code != 200:
        try:
            err = r.json()
        except Exception:
            err = {"raw": r.text}
        if r.status_code in (400, 402, 403, 429):
            return {"error": {"type": "plan_or_limit", "status": r.status_code, "payload": err}}
        return {"error": {"type": "http_error", "status": r.status_code, "payload": err}}
    data = r.json()
    _append_cache(HUNTER_VERIFY_CACHE, cache_key, data)
    return data

TARGET_TITLES = [
    "purchasing", "procurement", "sourcing", "buyer", "category manager",
    "supply", "supply chain", "rd", "r&d", "research", "chemist", "formulation",
    "lab", "engineering", "plant manager", "production", "manufacturing"
]

def score_contact(email_obj: Dict) -> int:
    score = 0
    position = (email_obj.get("position") or "").lower()
    seniority = (email_obj.get("seniority") or "").lower()
    department = (email_obj.get("department") or "").lower()
    if any(t in position for t in TARGET_TITLES):
        score += 5
    if "procure" in position or "purchas" in position or "sourc" in position:
        score += 3
    if "rd" in position or "r&d" in position or "chemist" in position:
        score += 3
    if seniority in ("manager", "director", "head", "vp", "cxo", "owner", "lead"):
        score += 2
    if department in ("operations", "production", "engineering", "purchasing"):
        score += 1
    return score

def enrich_with_hunter(domain: str, hunter_key: str, max_contacts: int, verify: bool) -> List[Dict]:
    data = hunter_domain_search(domain, hunter_key, limit=min(max_contacts * 3, 10))
    if "error" in data:
        return []
    emails = data.get("data", {}).get("emails", []) if isinstance(data, dict) else []
    scored = sorted(emails, key=score_contact, reverse=True)
    picked: List[Dict] = []
    for e in scored:
        email = e.get("value")
        if not email:
            continue
        contact = {
            "contact_name": (f"{(e.get('first_name') or '').strip()} {(e.get('last_name') or '').strip()}".strip()) or email,
            "role": e.get("position"),
            "email": email,
            "phone": e.get("phone_number"),
            "confidence": e.get("confidence"),
            "verification_status": None,
        }
        if verify:
            v = hunter_verify(email, hunter_key)
            if "error" in v:
                contact["verification_status"] = "unknown"
            else:
                contact["verification_status"] = v.get("data", {}).get("result")
            time.sleep(1.0)
        picked.append(contact)
        if len(picked) >= max_contacts:
            break
    return picked

# ----------------- Pipeline -----------------

def ensure_dirs() -> None:
    Path(EMAIL_DIR).mkdir(parents=True, exist_ok=True)

def pandas_read_any(path: str) -> pd.DataFrame:
    ext = Path(path).suffix.lower()
    if ext in [".csv", ".txt"]:
        return pd.read_csv(path, header=None)
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path, header=None)
    return pd.read_csv(path, header=None)

def load_chemicals(input_csv: str) -> List[str]:
    df = pandas_read_any(input_csv)
    if df.shape[1] == 1:
        df.columns = ["chemical"]
    else:
        if "chemical" not in [c.lower() for c in df.columns]:
            df = df.iloc[:, [0]]
            df.columns = ["chemical"]
    return df["chemical"].dropna().astype(str).str.strip().tolist()

def render_email(context: Dict) -> str:
    return Template(EMAIL_TEMPLATE).render(**context)

def run_pipeline(input_csv: str,
                 output_csv: str,
                 mode: str,
                 serpapi_key: Optional[str],
                 hunter_key: Optional[str],
                 hunter_mode: str,
                 max_domains_per_chem: int,
                 max_contacts_per_domain: int) -> None:
    ensure_dirs()
    chemicals = load_chemicals(input_csv)
    rows: List[Dict] = []
    manual_rows: List[Dict] = []

    for chem in chemicals:
        print(f"[+] Discovering US companies (non-suppliers) for: {chem}")

        domains_info: List[Dict] = []
        serpapi_ok = False

        if mode == "manual":
            for q in build_manual_queries(chem):
                manual_rows.append({"chemical": chem, "google_query": q})
            continue

        if mode == "serpapi":
            if not serpapi_key:
                print("[!] Missing SerpAPI key. Falling back to manual queries for this chemical.")
            else:
                try:
                    domains_info = discover_companies_via_serpapi(
                        chem, serpapi_key, per_query=10, max_domains=max_domains_per_chem
                    )
                    serpapi_ok = True
                except Exception as e:
                    print(f"[!] SerpAPI unavailable for '{chem}' ({e}). Falling back to manual queries.")
            if not serpapi_ok:
                for q in build_manual_queries(chem):
                    manual_rows.append({"chemical": chem, "google_query": q})
                continue
        else:
            raise ValueError("Unsupported mode. Use --mode serpapi or --mode manual")

        if not domains_info:
            print(f"[!] No domains found for {chem}")
            for q in build_manual_queries(chem):
                manual_rows.append({"chemical": chem, "google_query": q})
            continue

        for info in domains_info:
            domain = info.get("domain")
            link = info.get("link") or ""
            if not domain:
                continue

            contacts: List[Dict] = []

            # 1) Hunter (optional)
            if hunter_mode in ("full", "search_only") and hunter_key:
                verify_flag = hunter_mode == "full"
                contacts = enrich_with_hunter(domain, hunter_key, max_contacts_per_domain, verify_flag)

            # 2) SerpAPI email fallback / aliases
            if not contacts and serpapi_ok and serpapi_key:
                print(f"    [fallback] Searching visible emails on {domain} with SerpAPI ...")
                emails = serpapi_emails_from_domain(domain, serpapi_key)
                if not emails:
                    emails = generate_alias_emails(domain)
                for em in emails[:max_contacts_per_domain]:
                    local = em.split("@")[0]
                    contact_name = local.replace(".", " ").replace("_", " ").title()
                    contacts.append({
                        "contact_name": contact_name,
                        "role": "",
                        "email": em,
                        "phone": "",
                        "confidence": "",
                        "verification_status": "unknown"
                    })

            # 3) Record rows (even if no contact found)
            if not contacts:
                rows.append({
                    "chemical": chem,
                    "company_name": info.get("company_name"),
                    "company_domain": domain,
                    "company_url": to_company_url(domain, link),
                    "company_link": link,
                    "match_reason": info.get("reason"),
                    "contact_name": "",
                    "contact_role": "",
                    "contact_email": "",
                    "contact_phone": "",
                    "hunter_confidence": "",
                    "verification_status": "",
                })
                continue

            for c in contacts:
                rows.append({
                    "chemical": chem,
                    "company_name": info.get("company_name"),
                    "company_domain": domain,
                    "company_url": to_company_url(domain, link),
                    "company_link": link,
                    "match_reason": info.get("reason"),
                    "contact_name": c.get("contact_name") or "",
                    "contact_role": c.get("role") or "",
                    "contact_email": c.get("email") or "",
                    "contact_phone": c.get("phone") or "",
                    "hunter_confidence": c.get("confidence") or "",
                    "verification_status": c.get("verification_status") or "",
                })

                # Draft email
                ctx = {
                    "chemical": chem,
                    "contact_name": (c.get("contact_name") or "there").split(" ")[0],
                    "company_name": info.get("company_name"),
                    "discovery_hint": info.get("title") or info.get("reason") or domain,
                    "typical_uses": "coatings, adhesives, specialty formulations",
                    "purity": "industrial/technical (specs on request)",
                    "lead_time": "2-4 weeks"
                }
                email_text = render_email(ctx)
                fname = f"{EMAIL_DIR}/{chem.replace(' ','_')}_{domain.replace('.','_')}_{(c.get('contact_name') or 'contact').replace(' ','_')}.txt"
                with open(fname.replace("/", "_"), "w", encoding="utf-8") as f:
                    f.write(email_text)
                print(f"    - Draft: {fname}")

        time.sleep(0.6)

    # Write outputs
    if rows:
        out_df = pd.DataFrame(rows, columns=[
            "chemical",
            "company_name",
            "company_domain",
            "company_url",
            "company_link",
            "match_reason",
            "contact_name",
            "contact_role",
            "contact_email",
            "contact_phone",
            "hunter_confidence",
            "verification_status",
        ])
        out_df.to_csv(output_csv, index=False)
        print(f"[+] Wrote {output_csv}. Emails in ./{EMAIL_DIR}/")

    if manual_rows:
        pd.DataFrame(manual_rows, columns=["chemical", "google_query"]).to_csv(DISCOVERY_QUERIES_CSV, index=False)
        print(f"[manual] Wrote {DISCOVERY_QUERIES_CSV} with Google-ready queries.")

# ----------------- CLI -----------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Find US companies USING chemicals (not suppliers) and enrich contacts.")
    parser.add_argument("--input", required=True, help="CSV/XLSX with one chemical per line (no header).")
    parser.add_argument("--output", required=True, help="Output CSV for leads.")
    parser.add_argument("--mode", choices=["serpapi", "manual"], default="serpapi")
    parser.add_argument("--serpapi_key", default=None, help="SerpAPI key (or env SERPAPI_KEY).")
    parser.add_argument("--hunter_key", default=None, help="Hunter.io key (or env HUNTER_KEY).")
    parser.add_argument("--hunter_mode", choices=["full", "search_only", "off"], default="off",
                        help="full=Hunter search+verify, search_only=search emails only, off=no Hunter calls.")
    parser.add_argument("--max_domains_per_chem", type=int, default=15)
    parser.add_argument("--max_contacts_per_domain", type=int, default=4)
    args = parser.parse_args()

    serpapi_key = args.serpapi_key or os.environ.get("SERPAPI_KEY")
    hunter_key = args.hunter_key or os.environ.get("HUNTER_KEY")

    if args.mode == "serpapi" and not serpapi_key:
        raise SystemExit("Missing SERPAPI key. Set --serpapi_key or SERPAPI_KEY, or use --mode manual")

    run_pipeline(
        input_csv=args.input,
        output_csv=args.output,
        mode=args.mode,
        serpapi_key=serpapi_key,
        hunter_key=hunter_key,
        hunter_mode=args.hunter_mode,
        max_domains_per_chem=args.max_domains_per_chem,
        max_contacts_per_domain=args.max_contacts_per_domain,
    )

if __name__ == "__main__":
    main()
