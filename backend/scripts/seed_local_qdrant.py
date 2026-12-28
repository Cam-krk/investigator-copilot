"""
Seed a persistent local Qdrant database (backend/data/qdrant_local)
with 2,000 realistic procurement invoices embedded via Ollama nomic-embed-text.

Usage:
    python backend/scripts/seed_local_qdrant.py
"""

import json
import os
import random
import shutil
import uuid
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent.parent
LOCAL_QDRANT_PATH = BASE_DIR / "backend" / "data" / "qdrant_local"
COLLECTION_NAME = "DocumentChunk_text"
OLLAMA_BASE = os.getenv("EMBED_API_URL", "http://localhost:11434/v1").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL_NAME", "nomic-embed-text:latest")


def embed_texts_ollama(texts: list[str]) -> dict[str, list[float]]:
    """Batch-embed unique descriptions using local Ollama /v1/embeddings."""
    unique = list(dict.fromkeys(texts))
    url = f"{OLLAMA_BASE}/embeddings"
    result: dict[str, list[float]] = {}
    print(f"Embedding {len(unique)} unique invoice descriptions via {EMBED_MODEL}...")
    for idx, txt in enumerate(unique):
        resp = requests.post(
            url,
            json={"model": EMBED_MODEL, "input": f"search_document: {txt}"},
            timeout=30,
        )
        resp.raise_for_status()
        result[txt] = resp.json()["data"][0]["embedding"]
        if (idx + 1) % 10 == 0 or idx + 1 == len(unique):
            print(f"  Embedded {idx + 1}/{len(unique)}")
    return result


def build_dataset():
    rng = random.Random(42)

    # Vendors split across realistic risk tiers: HIGH (3), MEDIUM (3), LOW (4)
    vendors = [
        # High-risk suppliers
        (1, "Apex Consulting Services", "Consulting", "HIGH"),
        (2, "V20 Procurement Services", "Procurement", "HIGH"),
        (3, "Innovate Media Group", "Marketing & PR", "HIGH"),
        # Medium-risk suppliers
        (4, "Quantum Data Corp", "Data & Analytics", "MEDIUM"),
        (5, "Alpha IT Solutions", "IT Infrastructure", "MEDIUM"),
        (6, "Nexus Global Supplies", "General Supply", "MEDIUM"),
        # Clean / Low-risk suppliers
        (7, "TechSupply Global", "Hardware", "LOW"),
        (8, "Enterprise Cloud Systems", "Cloud & Software", "LOW"),
        (9, "Office Depot Direct", "Office Supplies", "LOW"),
        (10, "Global Logistics Corp", "Freight & Transport", "LOW"),
    ]

    vague_descs = [
        "Misc General Consulting & Support Fee - Urgent Adjustment",
        "Unspecified Service Fee - Emergency Maintenance Charge",
        "Various Prestataire Services & Support Charges",
        "Divers Consulting & General Maintenance Fee",
        "General Support & Unspecified Service Charge",
    ]

    medium_descs = [
        "Quarterly IT Consulting & System Audit Support",
        "Annual Server Maintenance & Support Service",
        "Custom Analytics Setup & Advisory Fee",
        "Network Infrastructure Review & Maintenance",
    ]

    normal_descs_by_vendor = {
        7: [
            "Dell UltraSharp 27-inch 4K USB-C Monitor (Qty: 2)",
            "Kingston 1TB NVMe M.2 PCIe 4.0 SSD (Qty: 4)",
            "Corsair Vengeance 32GB DDR5 RAM Kit (Qty: 2)",
            "Logitech MX Master 3S Wireless Mouse (Qty: 5)",
        ],
        8: [
            "Enterprise Cloud Compute Cluster - Monthly Reserved Instances",
            "Managed PostgreSQL Production Backup & Storage Tier",
            "Annual SSL Wildcard Certificates & DNS Routing Renewal",
            "CI/CD Build Runner Seat Licenses (25 Developers)",
        ],
        9: [
            "Ergonomic Mesh Task Chair - Adjustable Lumbar (Qty: 3)",
            "HP LaserJet Pro High-Yield Toner Cartridge Pack (Qty: 4)",
            "Dual-Monitor Articulating Desk Mount Arms (Qty: 6)",
            "A4 Recycled Copy Paper 80gsm - 10 Ream Carton",
        ],
        10: [
            "Dedicated Pallet Freight Delivery - Warehouse East to HQ",
            "Express Air Courier Shipment - Hardware Replacement Parts",
            "Customs Brokerage & Import Handling Fee - Batch #402",
            "Temperature-Controlled Ground Transport - Lab Equipment",
        ],
    }

    default_normal_descs = [
        "USB-C Docking Station Dual 4K HDMI (Qty: 3)",
        "Cat6A Shielded Ethernet Patch Cables 10m Pack",
        "Lenovo ThinkPad 65W USB-C Power Adapter (Qty: 5)",
        "Cisco Catalyst Managed 24-Port Gigabit Switch",
        "Samsung 990 Pro 2TB NVMe Internal SSD",
        "Apple Studio Display Standard Glass",
    ]

    records = []
    idx_counter = 1

    def make_uuid(n: int) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"investigator-copilot-tx-{n}"))

    # 1. Near-duplicate suspicious pairs (8 pairs = 16 invoices) on high-risk vendors
    for p in range(8):
        vid, vname, vcat, _ = vendors[p % 3]
        amt = round(rng.uniform(22000, 48000), 2)
        desc = vague_descs[p % len(vague_descs)]
        date_str = f"2025-0{(p % 6) + 1}-{10 + p:02d}"
        for dup in range(2):
            pid = make_uuid(idx_counter)
            records.append({
                "id": pid,
                "kind": "duplicate_high",
                "dup_group": p,
                "data": {
                    "invoice_number": f"INV-2025-DUP{p+1:02d}-{dup+1}",
                    "vendor_id": vid,
                    "vendor_name": vname,
                    "amount": amt,
                    "total": amt,
                    "date": date_str,
                    "description": desc,
                    "items": desc,
                    "category": vcat,
                },
            })
            idx_counter += 1

    # 2. High-risk anomalies (120 invoices across high-risk vendors)
    for _ in range(120):
        vid, vname, vcat, _ = rng.choice(vendors[:3])
        amt = round(rng.uniform(19000, 88000), 2)
        desc = rng.choice(vague_descs)
        month = rng.randint(1, 6)
        day = rng.randint(1, 28)
        pid = make_uuid(idx_counter)
        records.append({
            "id": pid,
            "kind": "high",
            "data": {
                "invoice_number": f"INV-2025-{idx_counter:05d}",
                "vendor_id": vid,
                "vendor_name": vname,
                "amount": amt,
                "total": amt,
                "date": f"2025-{month:02d}-{day:02d}",
                "description": desc,
                "items": desc,
                "category": vcat,
            },
        })
        idx_counter += 1

    # 3. Medium-risk invoices (220 invoices: vague or elevated on medium-risk vendors)
    for _ in range(220):
        vid, vname, vcat, _ = rng.choice(vendors[3:6])
        amt = round(rng.uniform(2400, 9800), 2)
        desc = rng.choice(medium_descs + vague_descs[:2])
        month = rng.randint(1, 6)
        day = rng.randint(1, 28)
        pid = make_uuid(idx_counter)
        records.append({
            "id": pid,
            "kind": "medium",
            "data": {
                "invoice_number": f"INV-2025-{idx_counter:05d}",
                "vendor_id": vid,
                "vendor_name": vname,
                "amount": amt,
                "total": amt,
                "date": f"2025-{month:02d}-{day:02d}",
                "description": desc,
                "items": desc,
                "category": vcat,
            },
        })
        idx_counter += 1

    # 4. Normal / low-risk invoices up to 2,000 total
    while len(records) < 2000:
        # Bias normal volume across clean & medium vendors (plus some normal tx for high vendors)
        v = rng.choices(vendors, weights=[4, 4, 4, 10, 10, 10, 18, 16, 14, 14], k=1)[0]
        vid, vname, vcat, _ = v
        pool = normal_descs_by_vendor.get(vid, default_normal_descs)
        desc = rng.choice(pool)
        amt = round(rng.uniform(120, 2600), 2)
        month = rng.randint(1, 6)
        day = rng.randint(1, 28)
        pid = make_uuid(idx_counter)
        records.append({
            "id": pid,
            "kind": "normal",
            "data": {
                "invoice_number": f"INV-2025-{idx_counter:05d}",
                "vendor_id": vid,
                "vendor_name": vname,
                "amount": amt,
                "total": amt,
                "date": f"2025-{month:02d}-{day:02d}",
                "description": desc,
                "items": desc,
                "category": vcat,
            },
        })
        idx_counter += 1

    return records


def main():
    records = build_dataset()
    descs = [r["data"]["description"] for r in records]
    embed_map = embed_texts_ollama(descs)
    dim = len(next(iter(embed_map.values())))
    print(f"Embedding dimension: {dim}")

    if LOCAL_QDRANT_PATH.exists():
        shutil.rmtree(LOCAL_QDRANT_PATH)
    LOCAL_QDRANT_PATH.mkdir(parents=True, exist_ok=True)

    client = QdrantClient(path=str(LOCAL_QDRANT_PATH))
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={"text": VectorParams(size=dim, distance=Distance.COSINE)},
    )

    rng = np.random.default_rng(42)
    dup_base_vectors = {}
    points = []

    for r in records:
        base_vec = np.array(embed_map[r["data"]["description"]], dtype=np.float32)
        if r["kind"] == "duplicate_high":
            g = r["dup_group"]
            if g not in dup_base_vectors:
                # Near-identical pair (> 0.999 cosine) + slightly shifted to stand out
                dup_base_vectors[g] = base_vec + rng.normal(0, 0.02, size=dim).astype(np.float32)
            vec = dup_base_vectors[g] + rng.normal(0, 0.0004, size=dim).astype(np.float32)
        elif r["kind"] == "high":
            # Add semantic outlier offset for a subset of high-risk invoices
            vec = base_vec + rng.normal(0, 0.08, size=dim).astype(np.float32)
        else:
            vec = base_vec + rng.normal(0, 0.006, size=dim).astype(np.float32)

        points.append(
            PointStruct(
                id=r["id"],
                vector={"text": vec.tolist()},
                payload={
                    "type": "invoice",
                    "text": json.dumps(r["data"]),
                },
            )
        )

    batch_size = 250
    for i in range(0, len(points), batch_size):
        client.upsert(collection_name=COLLECTION_NAME, points=points[i : i + batch_size])
    count = client.count(collection_name=COLLECTION_NAME).count
    client.close()
    print(f"Seeded {count} points into local Qdrant at {LOCAL_QDRANT_PATH}")


if __name__ == "__main__":
    main()
