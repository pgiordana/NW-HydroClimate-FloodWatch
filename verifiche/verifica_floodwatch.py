"""Verifica in sola lettura i due siti e, se configurato, il Worker Cloudflare."""
import csv
import hashlib
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SCOPE = ROOT / "metadata/receptor_static_model_scope_registry_v1_1.csv"
SITES = ("https://nwfloodwatch.it", "https://nw-floodwatch.pages.dev")
HEALTH = os.environ.get("NWF_WORKER_HEALTH_URL")
ROME = ZoneInfo("Europe/Rome")


def get(url):
    request = Request(url, headers={"Cache-Control": "no-cache", "User-Agent": "NW-FloodWatch-Verification"})
    with urlopen(request, timeout=30) as resp:
        return resp.read()


def verify():
    now = datetime.now(ROME)
    day = now.date()
    query = f"?verify={int(time.time())}"
    with SCOPE.open() as f:
        ids = {x["receptor_id"] for x in csv.DictReader(f) if x["supervised_model_scope"] == "IN_PRIMARY_SUPERVISED_MODEL"}
    payloads = [json.loads(get(site + "/data/latest.json" + query)) for site in SITES]
    data = payloads[0]
    run = day.strftime("%Y%m%dT00Z")
    expected = f"/downloads/NW_FloodWatch_Bollettino_{run}.pdf"
    rows = data.get("receptors", [])
    values = [r.get(f"probability_{h}h") for r in rows for h in (24, 48, 72)]
    valid = sum(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1 for v in values)
    print("Bollettino", data.get("issue_date"), data.get("bulletin_mode"), "valori validi", valid, "/ 60")
    checks = {
        "sincronizzazione_json": data == payloads[1],
        "data": data.get("issue_date") == day.isoformat() and data.get("run_id") == run,
        "bacini": len(rows) == len(ids) == 20 and {r["receptor_id"] for r in rows} == ids,
        "sperimentale": data.get("experimental") is True and data.get("official_warning_use_allowed") is False,
        "pdf_datato": data.get("bulletin_pdf") == expected.lstrip("/"),
    }
    if day.month >= 9:
        checks["modello"] = (
            data.get("in_core_season") is True
            and data.get("scientific_beta_interpretation") is True
            and data.get("model_inference_performed") is True
            and data.get("prospective_beta_allowed") is True
            and data.get("bulletin_mode") == "EXPERIMENTAL_PROSPECTIVE_BETA"
        )
        checks["probabilita"] = valid == 60 and all(r.get("overall_semaphore") in {"GREEN", "YELLOW", "RED"} for r in rows)
    else:
        checks["fuori_stagione"] = data.get("in_core_season") is False and data.get("scientific_beta_interpretation") is False
    if checks["pdf_datato"]:
        pdfs = [get(site + expected + query) for site in SITES]
        checks["pdf_coincidente"] = pdfs[0] == pdfs[1] and pdfs[0].startswith(b"%PDF-") and len(pdfs[0]) > 1024
        print("PDF SHA256", hashlib.sha256(pdfs[0]).hexdigest())
    if HEALTH:
        state = json.loads(get(HEALTH))
        checks["autenticazione_github"] = state.get("github_auth") == "ok"
        checks["quattro_orari"] = state.get("target_local_times") == ["10:17", "11:00", "12:30", "14:00"]
        checks["sito_aggiornato_per_worker"] = state.get("site_current") is True
    else:
        print("Verifica del Worker omessa perché NWF_WORKER_HEALTH_URL non è impostata.")
    print("Verifica", now.isoformat(timespec="seconds"))
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    verify()
