"""
Risk Signal Calibration Analysis
=================================

Analyzes the distribution of each risk signal across all 2,000 real transactions
in the Qdrant database to derive data-driven scoring weights.

This script produces:
  1. Signal frequency analysis (how many transactions trigger each signal)
  2. IDF-based weight recommendations (rarer signals = higher weight)
  3. Jaccard correlation matrix (detect redundant signal pairs)
  4. Amount statistics (mean, median, stdev, min, max)
  5. Vendor distribution (transaction count and average spend per vendor)

Usage:
  python backend/scripts/calibrate_weights.py

Requires: Qdrant running on localhost:6333 with the DocumentChunk_text collection.
"""

import os
import sys
import json
import math
import statistics
from collections import defaultdict

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from qdrant_client import QdrantClient
from qdrant_client.models import QueryRequest
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")

# Current scoring weights (from risk_scorecard_ck.py) for comparison
CURRENT_WEIGHTS = {
    "New Vendor": 15,
    "High Amount": 30,
    "Vague Description": 20,
    "Vector Outlier": 30,
    "Near Duplicate": 25,
    "Vendor Variance": 15,
}

# Vague description keywords (same list as risk_scorecard_ck.py)
VAGUE_TERMS = [
    "service", "services", "misc", "miscellaneous", "payment", "various",
    "divers", "autres", "general", "consulting", "conseil", "prestation",
    "support", "maintenance", "fee", "fees", "charge", "charges",
]

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def parse_record(payload):
    """Parse the 'text' field from a Qdrant point payload into a Python dict."""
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


def load_all_records():
    """Scroll through the entire DocumentChunk_text collection."""
    records = []
    offset = None
    while True:
        points, offset = qdrant.scroll(
            collection_name="DocumentChunk_text", limit=100, offset=offset,
            with_payload=True, with_vectors=True,
        )
        if not points:
            break
        for p in points:
            data = parse_record(p.payload)
            if data:
                records.append({
                    "id": str(p.id),
                    "vector": np.array(p.vector["text"]),
                    "data": data,
                })
        if offset is None:
            break
    return records


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

print("=" * 70)
print("  RISK SIGNAL CALIBRATION ANALYSIS")
print("  Connecting to Qdrant and loading all transaction vectors...")
print("=" * 70)

records = load_all_records()
N = len(records)
print(f"\n  Loaded {N} records from DocumentChunk_text\n")

# ------- SIGNAL 1: New Vendor (vendor with <= 1 transaction) -------
vendor_counts = defaultdict(int)
for r in records:
    vid = r["data"].get("vendor_id")
    if vid is not None:
        vendor_counts[str(vid)] += 1

new_vendor_count = sum(
    1 for r in records
    if vendor_counts.get(str(r["data"].get("vendor_id")), 0) <= 1
)

# ------- SIGNAL 2: High Amount (z-score > 2) -------
amounts = [
    float(r["data"].get("total", 0) or r["data"].get("amount", 0) or 0)
    for r in records
]
mean_amount = statistics.mean(amounts) if amounts else 0
stdev_amount = statistics.stdev(amounts) if len(amounts) >= 2 else 1

high_amount_count = 0
for a in amounts:
    if stdev_amount > 0 and a > 0:
        z = (a - mean_amount) / stdev_amount
        if z > 2:
            high_amount_count += 1

# ------- SIGNAL 3: Vague Description -------
vague_count = 0
for r in records:
    desc = str(r["data"].get("description", "") or r["data"].get("items", "") or "")
    if any(term in desc.lower() for term in VAGUE_TERMS):
        vague_count += 1

# ------- SIGNAL 4: Vector Outlier (centroid distance z-score > 2) -------
vectors = np.array([r["vector"] for r in records])
centroid = vectors.mean(axis=0)
dists = [np.linalg.norm(r["vector"] - centroid) for r in records]
mean_d = statistics.mean(dists)
stdev_d = statistics.stdev(dists)

vector_outlier_count = 0
if stdev_d > 0:
    vector_outlier_count = sum(1 for d in dists if (d - mean_d) / stdev_d > 2.0)

# ------- SIGNAL 5: Near Duplicate (similarity > 0.99) -------
# Sample-based estimation to avoid N^2 comparisons
near_dup_count = 0
sample_size = min(100, N)
sample_records = records[:sample_size]

for r in sample_records:
    try:
        results = qdrant.query_points(
            collection_name="DocumentChunk_text",
            query=r["id"],
            using="text",
            limit=3,
            score_threshold=0.99,
            with_payload=False,
        )
        for match in results.points:
            if str(match.id) != r["id"]:
                near_dup_count += 1
                break
    except Exception:
        pass

near_dup_estimate = int(near_dup_count * (N / sample_size))

# ------- SIGNAL 6: Vendor Variance (CV > 0.8) -------
vendor_totals = defaultdict(list)
for r in records:
    vid = r["data"].get("vendor_id")
    total = r["data"].get("total") or r["data"].get("amount")
    if vid is not None and total is not None:
        vendor_totals[str(vid)].append(float(total))

high_variance_vendors = set()
for vid, totals in vendor_totals.items():
    if len(totals) >= 3 and statistics.mean(totals) > 0:
        cv = statistics.stdev(totals) / statistics.mean(totals)
        if cv > 0.8:
            high_variance_vendors.add(vid)

vendor_variance_count = sum(
    1 for r in records
    if str(r["data"].get("vendor_id")) in high_variance_vendors
)

# ---------------------------------------------------------------------------
# Output: Signal distribution table
# ---------------------------------------------------------------------------

signals = {
    "New Vendor": new_vendor_count,
    "High Amount": high_amount_count,
    "Vague Description": vague_count,
    "Vector Outlier": vector_outlier_count,
    "Near Duplicate": near_dup_estimate,
    "Vendor Variance": vendor_variance_count,
}

# Calculate IDF-based recommended weights
idf_weights = {}
for name, count in signals.items():
    idf_weights[name] = math.log(N / count) if count > 0 else math.log(N)

max_idf = max(idf_weights.values())
min_idf = min(idf_weights.values())

print("=" * 70)
print(f"  SIGNAL DISTRIBUTION (N = {N} transactions)")
print("=" * 70)
print(f"  {'Signal':<25} {'Count':>8} {'Rate':>8} {'IDF Weight':>12} {'Current':>10}")
print("  " + "-" * 66)

for name, count in signals.items():
    rate = count / N * 100
    if max_idf > min_idf:
        normalized = 10 + (idf_weights[name] - min_idf) / (max_idf - min_idf) * 25
    else:
        normalized = 20
    print(f"  {name:<25} {count:>8} {rate:>7.1f}% {normalized:>11.0f} {CURRENT_WEIGHTS[name]:>10}")

print("=" * 70)

# ---------------------------------------------------------------------------
# Output: Correlation matrix (Jaccard similarity)
# ---------------------------------------------------------------------------

print(f"\n  CORRELATION ANALYSIS (Jaccard Similarity)")
print("  " + "=" * 66)

signal_matrix = []
for i, r in enumerate(records):
    vid = str(r["data"].get("vendor_id", ""))
    amount = float(r["data"].get("total", 0) or r["data"].get("amount", 0) or 0)
    desc = str(r["data"].get("description", "") or r["data"].get("items", "") or "")

    row = {
        "New Vendor": 1 if vendor_counts.get(vid, 0) <= 1 else 0,
        "High Amount": 1 if (stdev_amount > 0 and amount > 0 and (amount - mean_amount) / stdev_amount > 2) else 0,
        "Vague Desc": 1 if any(term in desc.lower() for term in VAGUE_TERMS) else 0,
        "Vec Outlier": 1 if (stdev_d > 0 and (dists[i] - mean_d) / stdev_d > 2.0) else 0,
        "Vendor Var": 1 if vid in high_variance_vendors else 0,
    }
    signal_matrix.append(row)

signal_names = ["New Vendor", "High Amount", "Vague Desc", "Vec Outlier", "Vendor Var"]
print(f"\n  {'':>15}", end="")
for name in signal_names:
    print(f"{name:>12}", end="")
print()

for name_a in signal_names:
    print(f"  {name_a:<15}", end="")
    for name_b in signal_names:
        both = sum(1 for row in signal_matrix if row[name_a] == 1 and row[name_b] == 1)
        either = sum(1 for row in signal_matrix if row[name_a] == 1 or row[name_b] == 1)
        jaccard = both / either if either > 0 else 0
        print(f"{jaccard:>12.2f}", end="")
    print()

print(f"\n  Jaccard: 1.0 = always co-occur, 0.0 = never co-occur")
print(f"  Values > 0.5 between different signals indicate redundancy\n")

# ---------------------------------------------------------------------------
# Output: Amount statistics
# ---------------------------------------------------------------------------

print(f"  AMOUNT STATISTICS")
print(f"  {'Mean:':<10} ${mean_amount:>12,.2f}")
print(f"  {'StdDev:':<10} ${stdev_amount:>12,.2f}")
print(f"  {'Min:':<10} ${min(amounts):>12,.2f}")
print(f"  {'Max:':<10} ${max(amounts):>12,.2f}")
print(f"  {'Median:':<10} ${statistics.median(amounts):>12,.2f}")

# ---------------------------------------------------------------------------
# Output: Vendor breakdown
# ---------------------------------------------------------------------------

print(f"\n  VENDOR DISTRIBUTION ({len(vendor_counts)} vendors)")
print(f"  {'Vendor':<12} {'TX Count':>10} {'Avg Amount':>14} {'CV':>8} {'Status':<20}")
print("  " + "-" * 66)

for vid in sorted(vendor_counts.keys(), key=lambda x: int(x) if x.isdigit() else 0):
    tx_count = vendor_counts[vid]
    avg = statistics.mean(vendor_totals[vid])
    cv = statistics.stdev(vendor_totals[vid]) / avg if avg > 0 and len(vendor_totals[vid]) >= 2 else 0
    status = "HIGH VARIANCE" if vid in high_variance_vendors else "Normal"
    print(f"  Vendor {vid:<4} {tx_count:>10} ${avg:>13,.0f} {cv:>8.2f} {status:<20}")

print("=" * 70)
print("  Analysis complete. Use these results to calibrate RISK_WEIGHTS")
print("  in risk_scorecard_ck.py")
print("=" * 70)
