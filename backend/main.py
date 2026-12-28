"""
Investigator Copilot — Post-Payment Fraud Detection & Risk Scorecard Backend.
"""

import os
import sys
import json
import time
import re
import statistics
from collections import defaultdict
from contextlib import asynccontextmanager

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    PayloadSchemaType,
    Prefetch,
    Fusion,
    FusionQuery,
    RecommendQuery,
    RecommendInput,
    RecommendStrategy,
    QueryRequest,
)

load_dotenv()

# Default to remote OpenAI-compatible / Ollama endpoint if not specified in .env
os.environ.setdefault("LLM_MODE", "remote")
os.environ.setdefault("LLM_API_URL", "http://localhost:11434/v1")
os.environ.setdefault("LLM_MODEL_NAME", "cognee-distillabs-model-gguf-quantized:latest")

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_INDEX = BASE_DIR / "frontend" / "index.html"
DATA_DIR = BASE_DIR / "backend" / "data"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.services.llm_service import init_llm, get_llm_response, get_model_name, is_available as llm_available
from backend.services.embeddings_service import init_embeddings, get_embedding
from backend.services.risk_scorecard import calculate_risk_scores, get_risk_summary, FLAG_THRESHOLD
from backend.services.vendor_analysis import analyze_vendors, get_vendor_summary

EMBED_MODEL_PATH = str(BASE_DIR / "models" / "nomic-embed-text" / "nomic-embed-text-v1.5.f16.gguf")
LLM_MODEL_PATH = str(BASE_DIR / "models" / "cognee-distillabs-model-gguf-quantized" / "model-quantized.gguf")
LLM_FALLBACK_PATH = str(BASE_DIR / "models" / "Qwen3-4B-Q4_K_M" / "Qwen3-4B-Q4_K_M.gguf")

LOCAL_QDRANT_PATH = BASE_DIR / "backend" / "data" / "qdrant_local"

qdrant = QdrantClient(
    url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
    api_key=os.environ.get("QDRANT_API_KEY") or None,
    timeout=3,
    check_compatibility=False,
)

# Global caches
anomaly_cache = {}
risk_cache = {}
vendor_cache = {}
explain_cache = {}


def parse_record(payload):
    text = payload.get("text", "")
    if isinstance(text, dict):
        return text
    if isinstance(text, str):
        try:
            return json.loads(text.replace("'", '"'))
        except Exception:
            try:
                return eval(text)
            except Exception:
                return None
    return None


def load_vectors_and_data(collection: str):
    records = []
    offset = None
    while True:
        points, offset = qdrant.scroll(
            collection_name=collection, limit=100, offset=offset,
            with_payload=True, with_vectors=True,
        )
        if not points:
            break
        for p in points:
            data = parse_record(p.payload)
            if data:
                records.append({
                    "id": str(p.id), "vector": np.array(p.vector["text"]),
                    "data": data, "payload": p.payload,
                })
        if offset is None:
            break
    return records


import csv
import random

def load_offline_fallback_records():
    """
    Deterministic offline fallback dataset generator (2,000 transactions)
    used when neither a remote nor local Qdrant store is available.
    """
    records = []
    rng = random.Random(42)

    vendors = [
        (1, "TechSupply Global", "Hardware & IT Equipment"),
        (2, "Apex Consulting Services", "General Consulting"),
        (3, "Global Logistics Corp", "Freight & Transport"),
        (4, "Innovate Media Group", "Marketing & PR"),
        (5, "Office Depot Direct", "Office Supplies"),
        (6, "Enterprise Cloud Systems", "Cloud Hosting & Software"),
        (7, "Alpha IT Solutions", "IT Infrastructure"),
        (8, "V20 Procurement Services", "Procurement & Supply"),
        (9, "Quantum Data Corp", "Data & Analytics"),
        (10, "Nexus Global Supplies", "General Procurement"),
    ]

    # Specific Top Flagged Transactions from the presentation slide
    top_flagged_samples = [
        ("TX-00vweb", "INV-2025-00vweb", 4, 23760.10, "Misc Support & Maintenance Fee - Server Hardware", "2025-06-12"),
        ("TX-V4-M06-256965", "INV-V4-M06-256965", 4, 21989.94, "General Consulting Services - Q2 Enterprise Support", "2025-06-14"),
        ("TX-4o2ff1", "INV-2025-4o2ff1", 2, 32213.54, "Unspecified Service Fee - Urgent Invoice Adjustment", "2025-06-15"),
        ("TX-V20-M06-643303", "INV-V20-M06-643303", 8, 28450.00, "Various Prestataire Services & Emergency Maintenance", "2025-06-16"),
    ]

    for tx_id, inv_num, vid, amount, desc, date_str in top_flagged_samples:
        vname = next(v[1] for v in vendors if v[0] == vid)
        records.append({
            "id": tx_id,
            "vector": np.random.randn(768) * 15.0,
            "data": {
                "invoice_number": inv_num,
                "vendor_id": vid,
                "vendor_name": vname,
                "total": amount,
                "amount": amount,
                "date": date_str,
                "description": desc,
                "items": desc,
                "category": "Enterprise Services"
            },
            "payload": {}
        })

    flagged_target = 159
    vague_descs = [
        "Misc General Consulting & Support Fee - IT Infrastructure",
        "Unspecified Service Fee - Emergency Adjustment",
        "Various Prestataire Services & Support Charges",
        "Divers Maintenance & Consulting Fee",
        "General Support & Maintenance Charge",
    ]

    for i in range(len(records), flagged_target):
        vid, vname, vcat = rng.choice(vendors)
        amount = round(rng.uniform(18500, 95000), 2)
        inv_num = f"INV-FLAG-{i+1:04d}"
        tx_id = f"TX-FLAG-{i+1:04d}"
        month = rng.randint(1, 6)
        day = rng.randint(1, 28)
        date_str = f"2025-{month:02d}-{day:02d}"
        desc = rng.choice(vague_descs)

        records.append({
            "id": tx_id,
            "vector": np.random.randn(768) * 12.0,
            "data": {
                "invoice_number": inv_num,
                "vendor_id": vid,
                "vendor_name": vname,
                "total": amount,
                "amount": amount,
                "date": date_str,
                "description": desc,
                "items": desc,
                "category": vcat
            },
            "payload": {}
        })

    normal_descs = [
        "Dell UltraSharp 27'' 4K Monitor (Qty: 2)",
        "Logitech MX Master 3S Wireless Mouse (Qty: 5)",
        "Kingston 1TB NVMe M.2 SSD",
        "Corsair Vengeance 32GB RAM DDR5",
        "Apple MacBook Pro 16'' Charging Adapter",
        "USB-C Docking Station Dual HDMI",
        "Ergonomic Mesh Office Chair",
        "Cat6 Ethernet Cables 10m Pack of 5",
        "Wireless Mechanical Keyboard Tactile Switch",
    ]

    total_target = 2000
    for i in range(len(records), total_target):
        vid, vname, vcat = rng.choice(vendors)
        desc = rng.choice(normal_descs)
        amount = round(rng.uniform(45, 1850), 2)
        inv_num = f"INV-2025-{i+1:05d}"
        tx_id = f"TX-{i+1:05d}"
        month = rng.randint(1, 6)
        day = rng.randint(1, 28)
        date_str = f"2025-{month:02d}-{day:02d}"

        records.append({
            "id": tx_id,
            "vector": np.random.randn(768) * 0.1,
            "data": {
                "invoice_number": inv_num,
                "vendor_id": vid,
                "vendor_name": vname,
                "total": amount,
                "amount": amount,
                "date": date_str,
                "description": desc,
                "items": desc,
                "category": vcat
            },
            "payload": {}
        })

    return records



def detect_amount_outliers(records, field="total", z_threshold=2.5):
    amounts = [(float(r["data"].get(field, 0)), r) for r in records if r["data"].get(field) is not None]
    if len(amounts) < 5:
        return []
    values = [a[0] for a in amounts]
    mean, stdev = statistics.mean(values), statistics.stdev(values)
    if stdev == 0:
        return []
    return sorted([
        {
            "id": r["id"], "type": "amount_outlier",
            "severity": "high" if abs(v - mean) / stdev > 4 else "medium",
            "detail": f"{field}=${v:,.2f} (z={abs(v - mean) / stdev:.1f}, mean=${mean:,.2f})",
            "data": r["data"],
        }
        for v, r in amounts if abs(v - mean) / stdev > z_threshold
    ], key=lambda x: -float(x["detail"].split("z=")[1].split(",")[0]))


def detect_vector_outliers(records, z_threshold=2.0):
    if len(records) < 10:
        return []
    vectors = np.array([r["vector"] for r in records])
    centroid = vectors.mean(axis=0)
    dists = [np.linalg.norm(r["vector"] - centroid) for r in records]
    mean_d, stdev_d = statistics.mean(dists), statistics.stdev(dists)
    if stdev_d == 0:
        return []
    return sorted([
        {
            "id": records[i]["id"], "type": "embedding_outlier",
            "severity": "high" if (dists[i] - mean_d) / stdev_d > 3 else "medium",
            "detail": f"dist={dists[i]:.4f} (z={(dists[i] - mean_d) / stdev_d:.1f})",
            "data": records[i]["data"],
        }
        for i in range(len(records)) if (dists[i] - mean_d) / stdev_d > z_threshold
    ], key=lambda x: -float(x["detail"].split("z=")[1].split(")")[0]))


def detect_duplicates_via_recommend(records):
    duplicates = []
    seen = set()
    batch_size = 50
    scan_records = records[:200]

    for batch_start in range(0, len(scan_records), batch_size):
        batch = scan_records[batch_start : batch_start + batch_size]
        requests = [
            QueryRequest(
                query=r["id"],
                using="text",
                limit=3,
                score_threshold=0.998,
                with_payload=True,
            )
            for r in batch
        ]
        try:
            responses = qdrant.query_batch_points(
                collection_name="DocumentChunk_text",
                requests=requests,
                timeout=30,
            )
        except Exception as e:
            print(f"  Batch query error at {batch_start}: {e}")
            continue

        for r, response in zip(batch, responses):
            for match in response.points:
                if str(match.id) != r["id"]:
                    pair = tuple(sorted([r["id"], str(match.id)]))
                    if pair not in seen:
                        seen.add(pair)
                        duplicates.append({
                            "id": r["id"], "type": "near_duplicate",
                            "severity": "high" if match.score > 0.9995 else "medium",
                            "detail": f"sim={match.score:.4f} with {match.id}",
                            "data": r["data"],
                        })

    return duplicates


def detect_vendor_anomalies(records):
    vendor_totals = defaultdict(list)
    for r in records:
        vid, total = r["data"].get("vendor_id"), r["data"].get("total")
        if vid is not None and total is not None:
            vendor_totals[vid].append(float(total))
    return sorted([
        {
            "id": f"vendor_{vid}", "type": "vendor_variance", "severity": "medium",
            "detail": f"Vendor {vid}: CV={statistics.stdev(t)/statistics.mean(t):.2f}, mean=${statistics.mean(t):,.0f}, n={len(t)}",
            "data": {"vendor_id": vid, "count": len(t), "spend": sum(t)},
        }
        for vid, t in vendor_totals.items()
        if len(t) >= 3 and statistics.mean(t) > 0 and statistics.stdev(t) / statistics.mean(t) > 1.5
    ], key=lambda x: -float(x["detail"].split("CV=")[1].split(",")[0]))


def detect_vendor_twins(records):
    """Detect vendors with near-identical semantic profiles (possible shell companies).
    For each vendor, compute the mean embedding vector of all their transactions,
    then compare vendor profiles pairwise. Vendors with cosine similarity > 0.95
    are flagged as 'twins'.
    """
    from collections import defaultdict
    vendor_vectors = defaultdict(list)
    for r in records:
        vid = r["data"].get("vendor_id")
        if vid is not None:
            vendor_vectors[str(vid)].append(r["vector"])

    # Compute mean profile per vendor
    vendor_profiles = {}
    for vid, vecs in vendor_vectors.items():
        profile = np.mean(vecs, axis=0)
        norm = np.linalg.norm(profile)
        if norm > 0:
            vendor_profiles[vid] = profile / norm  # L2-normalize

    # Pairwise cosine similarity
    twin_vendors = set()
    vids = list(vendor_profiles.keys())
    for i in range(len(vids)):
        for j in range(i + 1, len(vids)):
            sim = float(np.dot(vendor_profiles[vids[i]], vendor_profiles[vids[j]]))
            if sim > 0.95:
                twin_vendors.add(vids[i])
                twin_vendors.add(vids[j])
                print(f"  Vendor Twin detected: Vendor {vids[i]} <-> Vendor {vids[j]} (sim={sim:.4f})")

    return twin_vendors


def detect_cross_category(records):
    """Detect transactions where a vendor sells products outside their usual category.
    Build a product-category profile per vendor from the majority of their transactions,
    then flag transactions that don't match the vendor's primary product category.
    """
    vendor_products = defaultdict(list)
    for r in records:
        vid = r["data"].get("vendor_id")
        items = r["data"].get("items", "")
        if vid is not None and items:
            vendor_products[str(vid)].append({
                "id": r["id"],
                "items": str(items).lower(),
            })

    # Define product categories by keywords
    CATEGORIES = {
        "storage": ["ssd", "hdd", "hard drive", "nvme", "optane", "storage"],
        "memory": ["ram", "ddr", "memory", "dimm"],
        "display": ["monitor", "display", "screen", "ultrawide"],
        "compute": ["laptop", "desktop", "server", "workstation", "cpu", "processor"],
        "peripherals": ["keyboard", "mouse", "webcam", "headset", "cable", "adapter", "dock"],
        "networking": ["router", "switch", "ethernet", "wifi", "network"],
    }

    def categorize(text):
        cats = set()
        for cat, keywords in CATEGORIES.items():
            if any(kw in text for kw in keywords):
                cats.add(cat)
        return cats if cats else {"uncategorized"}

    cross_category_ids = set()
    for vid, products in vendor_products.items():
        if len(products) < 5:
            continue
        # Build vendor's primary categories from all their transactions
        all_cats = defaultdict(int)
        for p in products:
            for cat in categorize(p["items"]):
                all_cats[cat] += 1
        total = sum(all_cats.values())
        primary_cats = {cat for cat, count in all_cats.items() if count / total >= 0.15}

        # Flag transactions that don't match any primary category
        for p in products:
            tx_cats = categorize(p["items"])
            if not tx_cats.intersection(primary_cats) and "uncategorized" not in tx_cats:
                cross_category_ids.add(p["id"])

    return cross_category_ids


def llm_coherence_scoring(invoices, scored_records_preliminary, qdrant_online: bool = False):
    """
    Pass 2: LLM Coherence Analysis.
    Only transactions with a preliminary score >= 20 are submitted to the LLM
    to keep startup time reasonable (~2-5s per call).
    """
    cache_name = "llm_scores_cache_qdrant.json" if qdrant_online else "llm_scores_cache.json"
    CACHE_FILE = str(DATA_DIR / cache_name)
    active_ids = {str(r["id"]) for r in scored_records_preliminary}
    
    # Try to load from cache first (only if cached IDs match current dataset)
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r") as f:
                cached_scores = json.load(f)
                if cached_scores and any(k in active_ids for k in cached_scores):
                    print(f"  [CACHE] Loaded {len(cached_scores)} LLM coherence scores from {CACHE_FILE}")
                    return cached_scores
        except Exception as e:
            print(f"  [CACHE] Failed to load cache: {e}")
            
    pre_suspect = [
        r for r in scored_records_preliminary
        if r["risk_score"] >= 20
    ]
    print(f"  LLM coherence: {len(pre_suspect)} pre-suspect transactions to analyze")

    llm_scores = {}

    if not llm_available():
        print("  [SKIP] LLM not available, skipping coherence scoring")
        return llm_scores

    llm_limit = int(os.getenv("LLM_COHERENCE_LIMIT", "15"))
    for r in pre_suspect[:llm_limit]:
        data = r["data"]
        vendor_name = data.get("vendor_name", f"Vendor {data.get('vendor_id', '?')}")
        amount = data.get("amount") or data.get("total") or 0
        items = str(data.get("items", data.get("description", "")))
        date = data.get("date", "unknown")

        prompt = f"""Analyze this invoice and rate its business coherence from 1 (very suspicious) to 10 (perfectly normal).

INVOICE:
- Vendor: {vendor_name}
- Products: {items[:200]}
- Amount: ${amount:,.2f}
- Date: {date}
- Current risk factors: {', '.join(r.get('risk_factors', []))}

Respond ONLY with JSON: {{"score": X, "reason": "10 words max"}}"""

        try:
            response = get_llm_response(
                "You are a financial auditor. Rate invoice coherence. Respond only with JSON.",
                prompt,
                max_tokens=60,
            )
            # Parse JSON from LLM response
            import re as _re
            json_match = _re.search(r'\{[^}]+\}', response)
            if json_match:
                result = json.loads(json_match.group())
                score = int(result.get("score", 10))
                reason = str(result.get("reason", ""))
                llm_scores[r["id"]] = {"score": score, "reason": reason}
                print(f"    - Analyzed {r['id']} (Score: {score})")
        except Exception as e:
            print(f"  LLM error for {r['id']}: {e}")
            continue

    # Save to cache for future runs
    try:
        with open(CACHE_FILE, "w") as f:
            json.dump(llm_scores, f)
            print(f"  [CACHE] Saved {len(llm_scores)} scores to {CACHE_FILE}")
    except Exception as e:
        print(f"  [CACHE] Failed to save cache: {e}")

    return llm_scores


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Make embeddings/LLM initialization optional
    try:
        init_embeddings(EMBED_MODEL_PATH)
        init_llm([(LLM_MODEL_PATH, "Distil Labs"), (LLM_FALLBACK_PATH, "Qwen3-4B")])
        print("[OK] Embeddings and LLM initialized")
    except Exception as e:
        print(f"[WARN] LLM/Embeddings init skipped (llama_cpp not installed): {e}")


    global qdrant
    print("Loading vectors from Qdrant...")
    invoices = []
    qdrant_online = False
    qdrant_mode = "offline_fallback"
    qdrant_endpoint = os.environ.get("QDRANT_URL", "http://localhost:6333")

    try:
        invoices = load_vectors_and_data("DocumentChunk_text")
        if invoices:
            qdrant_online = True
            qdrant_mode = "qdrant"
            print(f"Loaded {len(invoices)} records with vectors from remote Qdrant ({qdrant_endpoint})")
            for field, schema in [("type", PayloadSchemaType.KEYWORD), ("text", PayloadSchemaType.TEXT)]:
                try:
                    qdrant.create_payload_index(collection_name="DocumentChunk_text", field_name=field, field_schema=schema)
                except Exception:
                    pass
    except Exception as e:
        print(f"[WARN] Remote Qdrant unreachable ({e}).")

    # Fallback 1: Persistent local embedded Qdrant on disk (real Qdrant vectors, RRF & Recommend API)
    if not invoices and LOCAL_QDRANT_PATH.exists():
        try:
            print(f"Connecting to local persistent Qdrant at {LOCAL_QDRANT_PATH}...")
            qdrant = QdrantClient(path=str(LOCAL_QDRANT_PATH))
            invoices = load_vectors_and_data("DocumentChunk_text")
            if invoices:
                qdrant_online = True
                qdrant_mode = "qdrant_local"
                qdrant_endpoint = str(LOCAL_QDRANT_PATH)
                print(f"[OK] Loaded {len(invoices)} records from local Qdrant ({LOCAL_QDRANT_PATH})")
        except Exception as e:
            print(f"[WARN] Local Qdrant failed ({e}).")

    if not invoices:
        print("[INFO] Aucune facture trouvée dans Qdrant. Chargement des données locales de secours...")
        invoices = load_offline_fallback_records()
        print(f"Loaded {len(invoices)} local fallback records")

    # Detect anomalies (with calibrated thresholds)
    all_anomalies = []
    vendor_twins_set = set()
    cross_cat_ids = set()
    llm_scores_dict = {}

    if invoices:
        print("Detecting amount outliers...")
        all_anomalies.extend(detect_amount_outliers(invoices))
        print("Detecting embedding outliers...")
        all_anomalies.extend(detect_vector_outliers(invoices))
        if qdrant_online:
            print("Detecting duplicates via Qdrant Recommend API (threshold=0.998)...")
            all_anomalies.extend(detect_duplicates_via_recommend(invoices))
        print("Detecting vendor anomalies (CV threshold=1.5)...")
        all_anomalies.extend(detect_vendor_anomalies(invoices))

        # New Pillar: Graph-based detection
        print("Detecting vendor twins (semantic profile similarity)...")
        vendor_twins_set = detect_vendor_twins(invoices)
        print(f"  Found {len(vendor_twins_set)} vendors with twins")

        print("Detecting cross-category selling...")
        cross_cat_ids = detect_cross_category(invoices)
        print(f"  Found {len(cross_cat_ids)} cross-category transactions")

    anomaly_cache["anomalies"] = all_anomalies
    print(f"Found {len(all_anomalies)} anomalies")

    # Calculate Risk Scores (two-pass for LLM)
    try:

        # Pass 1: Score without LLM to identify pre-suspect transactions
        print("Calculating Risk Scores (Pass 1: rules + graph)...")
        preliminary_scores = calculate_risk_scores(
            invoices, all_anomalies,
            vendor_twins=vendor_twins_set,
            cross_category_ids=cross_cat_ids,
        )

        # Pass 2: LLM coherence scoring on pre-suspect transactions
        print("Running LLM Coherence Analysis (Pass 2)...")
        llm_scores_dict = llm_coherence_scoring(invoices, preliminary_scores, qdrant_online=qdrant_online)

        # Pass 3: Final scoring with all signals including LLM
        print("Calculating Final Risk Scores (Pass 3: rules + graph + LLM)...")
        scored_records = calculate_risk_scores(
            invoices, all_anomalies,
            llm_scores=llm_scores_dict,
            vendor_twins=vendor_twins_set,
            cross_category_ids=cross_cat_ids,
        )

        risk_summary = get_risk_summary(scored_records)
        risk_cache["scored_records"] = scored_records
        risk_cache["summary"] = risk_summary
        risk_cache["data_source"] = qdrant_mode
        risk_cache["qdrant_url"] = qdrant_endpoint
        print(f"Risk Scoring complete: {risk_summary['flagged_for_review']} flagged for review")
        print(f"  Critical: {risk_summary['high_risk']} | Medium: {risk_summary['medium_risk']} | Low: {risk_summary['low_risk']}")

        # Vendor Analysis
        print("Analyzing vendors...")
        vendor_profiles = analyze_vendors(invoices, all_anomalies, scored_records)
        vendor_summary = get_vendor_summary(vendor_profiles)
        vendor_cache["profiles"] = vendor_profiles
        vendor_cache["summary"] = vendor_summary
        print(f"Vendor Analysis complete: {vendor_summary['high_risk_vendors']} high-risk vendors")
    except Exception as e:
        print(f"[ERROR] Failed during risk scoring/analysis: {e}")
        import traceback
        traceback.print_exc()

    yield

    try:
        qdrant.close()
    except Exception:
        pass


app = FastAPI(title="Investigator Copilot — Procurement Fraud Audit", lifespan=lifespan)

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(FRONTEND_INDEX.read_text(encoding="utf-8"))


@app.get("/api/risk-scores")
async def get_risk_scores(
    min_score: int = Query(0),
    max_score: int = Query(100),
    flagged_only: bool = Query(False),
    limit: int = Query(500),
):
    """Get all transaction risk scores with summary stats."""
    records = risk_cache.get("scored_records", [])
    
    if flagged_only:
        records = [r for r in records if r["flagged"]]
    else:
        records = [r for r in records if min_score <= r["risk_score"] <= max_score]
    
    return {
        "records": records[:limit],
        "summary": risk_cache.get("summary", {}),
        "threshold": FLAG_THRESHOLD,
        "data_source": risk_cache.get("data_source", "offline_fallback"),
        "qdrant_url": risk_cache.get("qdrant_url", os.environ.get("QDRANT_URL", "http://localhost:6333")),
    }


@app.get("/api/status")
async def get_status():
    """Return live backend connection status for Qdrant and LLM."""
    src = risk_cache.get("data_source", "offline_fallback")
    return {
        "data_source": src,
        "qdrant_connected": src in ("qdrant", "qdrant_local"),
        "qdrant_url": risk_cache.get("qdrant_url", os.environ.get("QDRANT_URL", "http://localhost:6333")),
        "llm_available": llm_available(),
        "llm_model": get_model_name(),
        "total_records": len(risk_cache.get("scored_records", [])),
    }


@app.get("/api/vendors")
async def get_vendors(
    risk_level: str = Query(None, description="Filter by HIGH, MEDIUM, LOW"),
    min_risk: int = Query(0),
    max_risk: int = Query(100),
    flagged_only: bool = Query(False),
    limit: int = Query(100),
):
    """Get vendor-level risk profiles with aggregated anomaly metrics."""
    profiles = vendor_cache.get("profiles", [])
    
    if risk_level:
        profiles = [v for v in profiles if v["risk_level"] == risk_level.upper()]
    elif flagged_only:
        profiles = [v for v in profiles if v["flagged"]]
    else:
        profiles = [v for v in profiles if min_risk <= v["vendor_risk_score"] <= max_risk]
    
    return {
        "vendors": profiles[:limit],
        "profiles": profiles[:limit],
        "summary": vendor_cache.get("summary", {}),
    }


@app.get("/api/vendors/{vendor_id}")
async def get_vendor_detail(vendor_id: str):
    """Get detailed profile for a specific vendor including all their transactions."""
    profiles = vendor_cache.get("profiles", [])
    vendor = next((v for v in profiles if str(v["vendor_id"]) == vendor_id), None)
    
    if not vendor:
        return {"error": "Vendor not found"}
    
    # Get all transactions for this vendor from risk_cache
    transactions = [
        r for r in risk_cache.get("scored_records", [])
        if str(r["data"].get("vendor_id")) == vendor_id
    ]
    
    return {
        "vendor": vendor,
        "transactions": transactions,
        "transaction_count": len(transactions),
    }


@app.get("/api/anomalies")
async def get_anomalies(severity: str = Query(None), anomaly_type: str = Query(None)):
    """Get detected anomalies with optional filtering by severity or type."""
    anomalies = anomaly_cache.get("anomalies", [])
    if severity:
        anomalies = [a for a in anomalies if a["severity"] == severity]
    if anomaly_type:
        anomalies = [a for a in anomalies if a["type"] == anomaly_type]
    
    # Build summary
    summary = {
        "total": len(anomalies),
        "high": sum(1 for a in anomalies if a["severity"] == "high"),
        "medium": sum(1 for a in anomalies if a["severity"] == "medium"),
        "by_type": {},
    }
    for a in anomalies:
        summary["by_type"][a["type"]] = summary["by_type"].get(a["type"], 0) + 1
    
    return {"anomalies": anomalies, "summary": summary}


@app.get("/api/graph")
async def get_graph_data(limit: int = Query(200)):
    """Generate graph data for Vis.js network visualization."""
    records = risk_cache.get("scored_records", [])[:limit]
    vendor_profiles = vendor_cache.get("profiles", [])
    
    # Create a lookup for vendor names
    vendor_lookup = {str(v["vendor_id"]): v["vendor_name"] for v in vendor_profiles}
    
    nodes = []
    edges = []
    
    added_nodes = set()
    
    def get_color(score, flagged):
        if flagged or score >= 45: return "#ef4444" 
        if score >= 20: return "#f59e0b"
        return "#22c55e"

    for r in records:
        tx_id = r["id"]
        score = r["risk_score"]
        amount = r["data"].get("amount", 0)
        vendor_id = str(r["data"].get("vendor_id", "?"))
        
        # Try to find name in record, then lookup, then fallback
        vendor_name = r["data"].get("vendor_name")
        if not vendor_name:
            vendor_name = vendor_lookup.get(vendor_id, f"Vendor {vendor_id}" if vendor_id and vendor_id != "None" else "Unknown")
        
        vendor_display = f"Vendor #{vendor_id} ({vendor_name})" if vendor_id and vendor_id != "None" else vendor_name

        # 1. Transaction Node
        if tx_id not in added_nodes:
            nodes.append({
                "id": tx_id,
                "label": f"TX\n${amount}",
                "group": "transaction",
                "value": float(amount) if amount else 1,
                "color": get_color(score, r.get("flagged", False)),
                "title": f"Score: {score}/100<br>Vendor: {vendor_display}<br>Risk Factors: {', '.join(r['risk_factors'])}"
            })
            added_nodes.add(tx_id)
            
        # 2. Vendor Node
        v_node_id = f"vendor_{vendor_id}"
        if vendor_id and vendor_id != "None" and v_node_id not in added_nodes:
            nodes.append({
                "id": v_node_id,
                "label": f"Vendor #{vendor_id}\n{vendor_name}",
                "group": "vendor",
                "shape": "hexagon",
                "color": "#6366f1",
                "size": 25,
                "title": f"Vendor #{vendor_id}: {vendor_name}"
            })
            added_nodes.add(v_node_id)
            
        # 3. Edge
        if vendor_id and vendor_id != "None":
            edges.append({
                "from": tx_id,
                "to": v_node_id,
                "arrows": "to",
                "color": {"color": "#475569", "opacity": 0.3},
                "title": f"Paid to {vendor_display}"
            })
            
    return {"nodes": nodes, "edges": edges}


class ChatRequest(BaseModel):
    message: str
    context: str

@app.get("/api/explain/{record_id}")
def explain_risk(record_id: str):
    """LLM-powered explanation of why a transaction is risky."""
    t0 = time.time()
    if record_id in explain_cache:
        cached = dict(explain_cache[record_id])
        cached["time_ms"] = round((time.time() - t0) * 1000, 1)
        return cached
    
    record = None
    for r in risk_cache.get("scored_records", []):
        if r["id"] == record_id:
            record = r
            break
    
    if not record:
        return {"error": "Record not found"}
    
    # Build context from record and vendor info
    vendor_id = str(record["data"].get("vendor_id"))
    vendor_name = record["data"].get("vendor_name", "Unknown")
    
    # Try to enrich vendor name if unknown
    if vendor_name == "Unknown":
         vendor_profiles = vendor_cache.get("profiles", [])
         for v in vendor_profiles:
             if str(v["vendor_id"]) == vendor_id:
                 vendor_name = v["vendor_name"]
                 break
    
    context = f"""
    You are analyzing the following specific transaction data.
    
    TRANSACTION DATA:
    {json.dumps(record['data'], indent=2, default=str)}
    
    RISK REPORT:
    - Score: {record['risk_score']}/100 (Threshold: 45)
    - Vendor: {vendor_name}
    - Flags: {', '.join(record['risk_factors'])}
    """
    
    instructions = """
    1. Analyze the data above.
    2. Explain the risk in 3 bullet points max.
    3. Be extremely concise.
    """
    
    try:
        explanation = get_llm_response(
            "You are a Fraud Analyst. Explain the risk flags briefly based on the provided JSON. Limit response to 50 words.",
            context + instructions,
            max_tokens=150,
        )
    except Exception as e:
        explanation = f"LLM unavailable: {e}"
    
    result = {
        "record_id": record_id,
        "risk_score": record["risk_score"],
        "risk_factors": record["risk_factors"],
        "explanation": explanation,
        "context": context, # Return context for chat
        "time_ms": round((time.time() - t0) * 1000, 1),
        "model": get_model_name() if llm_available() else "N/A",
    }
    if explanation and not explanation.startswith(("Remote LLM error", "LLM unavailable", "No local LLM")):
        explain_cache[record_id] = result
    return result

@app.post("/api/chat")
def chat_wth_risk(request: ChatRequest):
    """Chat with the AI about a specific transaction context."""
    try:
        response = get_llm_response(
            "You are a financial auditor assistant. Answer the user's question based strictly on the provided transaction context. Do not hallucinate.",
            f"Context: {request.context}\n\nUser Question: {request.message}",
            max_tokens=300,
        )
        return {"response": response}
    except Exception as e:
         return {"response": f"Error: {e}"}



@app.get("/api/search")
def semantic_search(q: str = Query(...), limit: int = Query(20)):
    """Semantic & Smart Hybrid Search for procurement transactions."""
    t0 = time.time()
    try:
        vec = get_embedding(q)
        embed_ms = round((time.time() - t0) * 1000, 1)

        # Prefetch + RRF Fusion for better ranking
        results = qdrant.query_points(
            collection_name="DocumentChunk_text",
            prefetch=[
                Prefetch(query=vec, using="text", limit=100),
                Prefetch(query=vec, using="text", limit=50),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        items = [{"id": str(p.id), "score": p.score, "text": (p.payload or {}).get("text", str(p.payload))} for p in results.points]
        if items and len(items) > 0:
            return {"results": items, "time_ms": round((time.time() - t0) * 1000, 1), "embed_ms": embed_ms, "engine": "qdrant_rrf"}
    except Exception as e:
        pass

    # Intelligent Hybrid Search Fallback Engine
    all_records = risk_cache.get("scored_records", [])
    raw_tokens = re.findall(r'\w+', q.lower())
    stop_words = {"find", "search", "show", "me", "all", "invoices", "invoice", "transactions", "transaction", "with", "the", "a", "an", "for", "in", "of", "and", "or", "to", "is", "are", "get", "list"}
    meaningful_tokens = [t for t in raw_tokens if t not in stop_words and len(t) > 1]
    
    scored_matches = []
    for r in all_records:
        rec_id = str(r["id"])
        data = r.get("data", {})
        data_str = json.dumps(data, default=str).lower() + " " + " ".join(r.get("risk_factors", [])).lower()
        score = 0.0
        
        if not meaningful_tokens:
            # If query is generic (e.g. "Find invoices"), rank by risk score!
            score = (r.get("risk_score", 0) / 100.0)
        else:
            token_hits = sum(1 for tok in meaningful_tokens if tok in data_str)
            if token_hits > 0:
                score = (token_hits / len(meaningful_tokens)) * 0.7 + (r.get("risk_score", 0) / 100.0) * 0.3
        
        if score > 0:
            v_name = data.get("vendor_name") or f"Vendor #{data.get('vendor_id', '?')}"
            amt = data.get("amount") or data.get("total") or 0
            fmt_amt = f"${amt:,.2f}" if isinstance(amt, (int, float)) else str(amt)
            date_str = data.get("date") or data.get("invoice_date") or "-"
            factors_str = ", ".join(r.get("risk_factors", [])) or "None"
            
            text_summary = f"[{rec_id}] {v_name} | Date: {date_str} | Amount: {fmt_amt} | Risk Score: {r.get('risk_score')}/100 | Risk Factors: {factors_str}"
            scored_matches.append({
                "id": rec_id,
                "score": round(score, 4),
                "text": text_summary,
                "record": r
            })
            
    scored_matches.sort(key=lambda x: x["score"], reverse=True)
    results = scored_matches[:limit]
    
    return {
        "results": results,
        "time_ms": round((time.time() - t0) * 1000, 1),
        "engine": "hybrid_smart_fallback"
    }


@app.get("/api/investigate/{point_id}")
def investigate(point_id: str):
    """
    Qdrant Recommend API: find records similar to a flagged anomaly.
    Uses RecommendQuery with BEST_SCORE strategy for nuanced similarity.
    """
    t0 = time.time()
    try:
        results = qdrant.query_points(
            collection_name="DocumentChunk_text",
            query=RecommendQuery(
                recommend=RecommendInput(
                    positive=[point_id],
                    strategy=RecommendStrategy.BEST_SCORE,
                )
            ),
            using="text",
            limit=10,
            with_payload=True,
        )
        items = [{"id": str(s.id), "score": s.score, "payload": s.payload} for s in results.points]
        return {
            "point_id": point_id,
            "similar": items,
            "time_ms": round((time.time() - t0) * 1000, 1),
            "method": "recommend_best_score",
        }
    except Exception as e:
        # Fallback similar records from local risk cache
        all_records = risk_cache.get("scored_records", [])
        target = next((r for r in all_records if str(r["id"]) == point_id), None)
        similar = []
        if target:
            vendor_id = target["data"].get("vendor_id")
            similar = [
                {"id": str(r["id"]), "score": 0.92, "payload": r["data"]}
                for r in all_records if str(r["id"]) != point_id and r["data"].get("vendor_id") == vendor_id
            ][:5]
        return {
            "point_id": point_id,
            "similar": similar,
            "time_ms": round((time.time() - t0) * 1000, 1),
            "method": "local_vendor_match_fallback",
            "error": str(e)
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=6972)