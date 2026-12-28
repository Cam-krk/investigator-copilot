"""
Risk Scorecard Module (Calibrated)
Calculates a 0-100 risk score for each transaction based on multiple anomaly signals.

Weights are calibrated using Inverse Document Frequency (IDF) analysis
on 2,000 real transactions. See README.md "Risk Scoring: Data-Driven
Calibration Analysis" and calibrate_weights.py for methodology.

Signals:
  - High Amount (z-score > 2)          : +30  (4.9% trigger rate, highly discriminative)
  - Vector Outlier (centroid z > 2)     : +30  (2.6% trigger rate, pure AI signal)
  - Near Duplicate (sim > 0.998)        : +25  (threshold corrected from 0.99)
  - Vague Description (keyword ratio)   : +20  (improved from presence to ratio-based)
  - New Vendor (≤ 5 transactions)       : +15  (threshold corrected from ≤ 1)
  - Vendor Variance (CV > 1.5)          : +15  (threshold corrected from 0.8)
  - Vendor Twin (profile sim > 0.95)    : +15  (graph-based, detects shell companies)
  - Cross-Category selling              : +15  (graph-based, product-vendor mismatch)
  - LLM Incoherence (score ≤ 3/10)     : +20  (Distil Labs coherence judgment)
  - LLM Suspicion (score 4-5/10)        : +10  (Distil Labs partial doubt)

Author: CK (calibrated version)
"""

import statistics
from collections import defaultdict
from typing import Any

# ---------------------------------------------------------------------------
# Vague terms for description analysis
# ---------------------------------------------------------------------------

VAGUE_TERMS = [
    "service", "services", "misc", "miscellaneous", "payment", "various",
    "divers", "autres", "general", "consulting", "conseil", "prestation",
    "support", "maintenance", "fee", "fees", "charge", "charges",
    "adjustment", "other", "unspecified", "sundry", "expense",
]

# ---------------------------------------------------------------------------
# Calibrated risk weights (IDF-based, see calibrate_weights.py)
# ---------------------------------------------------------------------------

RISK_WEIGHTS = {
    # Existing signals (recalibrated)
    "high_amount": 30,
    "vector_outlier": 30,
    "near_duplicate": 25,
    "vague_description": 20,
    "new_vendor": 15,
    "vendor_variance": 15,
    # New signals: Graph Analysis
    "vendor_twin": 15,
    "cross_category": 15,
    # New signals: LLM Copilot
    "llm_incoherence": 20,
    "llm_suspicious": 10,
}

# Threshold for flagging
FLAG_THRESHOLD = 45

# Threshold for new vendor (≤ N transactions considered "new")
NEW_VENDOR_TX_THRESHOLD = 5

# Minimum vague-word ratio to flag a description
VAGUE_RATIO_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def is_vague_description(text: str) -> bool:
    """
    Check if the description is vague using a ratio-based approach.
    Returns True if more than VAGUE_RATIO_THRESHOLD of the words are vague terms.
    This is more robust than simple keyword presence, which triggered 0% on real data.
    """
    if not text:
        return False
    text_lower = text.lower()
    words = [w for w in text_lower.split() if len(w) > 2]
    if not words:
        return False
    vague_word_count = sum(1 for w in words if any(term in w for term in VAGUE_TERMS))
    ratio = vague_word_count / len(words)
    return ratio >= VAGUE_RATIO_THRESHOLD


# ---------------------------------------------------------------------------
# Main scoring function
# ---------------------------------------------------------------------------

def calculate_risk_scores(
    records: list[dict[str, Any]],
    anomalies: list[dict[str, Any]],
    vendor_history: dict[str, int] | None = None,
    llm_scores: dict[str, dict] | None = None,
    vendor_twins: set[str] | None = None,
    cross_category_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Calculate a risk score (0-100) for each record.

    Args:
        records: List of transaction records with 'id', 'data', 'vector'.
        anomalies: List of detected anomalies with 'id', 'type', 'severity'.
        vendor_history: Optional dict of vendor_id -> count of past transactions.
        llm_scores: Optional dict of record_id -> {"score": int, "reason": str}
                    from the LLM coherence analysis.
        vendor_twins: Optional set of vendor_ids that have a semantic twin.
        cross_category_ids: Optional set of record_ids flagged for cross-category selling.

    Returns:
        List of scored records with 'risk_score', 'risk_factors', 'flagged'.
    """
    # Default empty containers
    llm_scores = llm_scores or {}
    vendor_twins = vendor_twins or set()
    cross_category_ids = cross_category_ids or set()

    # Build anomaly lookup by record ID
    anomaly_lookup = defaultdict(list)
    for a in anomalies:
        anomaly_lookup[a["id"]].append(a)

    # Calculate global stats for amount z-score
    amounts = [
        float(r["data"].get("total", 0) or r["data"].get("amount", 0))
        for r in records
        if r["data"].get("total") or r["data"].get("amount")
    ]
    if len(amounts) >= 2:
        mean_amount = statistics.mean(amounts)
        stdev_amount = statistics.stdev(amounts)
    else:
        mean_amount, stdev_amount = 0, 1

    # Track seen vendors to detect "new vendor"
    if vendor_history is None:
        vendor_history = defaultdict(int)
        for r in records:
            vid = r["data"].get("vendor_id")
            if vid is not None:
                vendor_history[str(vid)] += 1

    scored_records = []

    for record in records:
        record_id = record["id"]
        data = record["data"]

        score = 0
        factors = []

        # ------------------------------------------------------------------
        # 1. New Vendor Check (threshold: ≤ 5 transactions)
        # ------------------------------------------------------------------
        vendor_id = data.get("vendor_id")
        if vendor_id is not None and vendor_history.get(str(vendor_id), 0) <= NEW_VENDOR_TX_THRESHOLD:
            score += RISK_WEIGHTS["new_vendor"]
            factors.append(f"New Vendor (+{RISK_WEIGHTS['new_vendor']})")

        # ------------------------------------------------------------------
        # 2. High Amount (Z-score > 2)
        # ------------------------------------------------------------------
        amount = float(data.get("total", 0) or data.get("amount", 0) or 0)
        if stdev_amount > 0 and amount > 0:
            z_score = (amount - mean_amount) / stdev_amount
            if z_score > 2:
                score += RISK_WEIGHTS["high_amount"]
                factors.append(f"High Amount z={z_score:.1f} (+{RISK_WEIGHTS['high_amount']})")

        # ------------------------------------------------------------------
        # 3. Vague Description (ratio-based)
        # ------------------------------------------------------------------
        description = str(data.get("description", "") or data.get("items", "") or "")
        if is_vague_description(description):
            score += RISK_WEIGHTS["vague_description"]
            factors.append(f"Vague Description (+{RISK_WEIGHTS['vague_description']})")

        # ------------------------------------------------------------------
        # 4. Anomaly signals from pre-computed detections
        # ------------------------------------------------------------------
        record_anomalies = list(anomaly_lookup.get(record_id, []))
        if vendor_id is not None:
            record_anomalies.extend(anomaly_lookup.get(f"vendor_{vendor_id}", []))
        for anomaly in record_anomalies:
            atype = anomaly["type"]
            if atype == "embedding_outlier":
                score += RISK_WEIGHTS["vector_outlier"]
                factors.append(f"Vector Outlier (+{RISK_WEIGHTS['vector_outlier']})")
            elif atype == "near_duplicate":
                score += RISK_WEIGHTS["near_duplicate"]
                factors.append(f"Near Duplicate (+{RISK_WEIGHTS['near_duplicate']})")
            elif atype == "vendor_variance":
                score += RISK_WEIGHTS["vendor_variance"]
                factors.append(f"Vendor Variance (+{RISK_WEIGHTS['vendor_variance']})")
            elif atype == "amount_outlier":
                # Already handled by z-score, but add if not already counted
                if not any("High Amount" in f for f in factors):
                    score += RISK_WEIGHTS["high_amount"]
                    factors.append(f"Amount Outlier (+{RISK_WEIGHTS['high_amount']})")

        # ------------------------------------------------------------------
        # 5. Graph signal: Vendor Twin (shell company detection)
        # ------------------------------------------------------------------
        if vendor_id is not None and str(vendor_id) in vendor_twins:
            score += RISK_WEIGHTS["vendor_twin"]
            factors.append(f"Vendor Twin (+{RISK_WEIGHTS['vendor_twin']})")

        # ------------------------------------------------------------------
        # 6. Graph signal: Cross-Category selling
        # ------------------------------------------------------------------
        if record_id in cross_category_ids:
            score += RISK_WEIGHTS["cross_category"]
            factors.append(f"Cross-Category (+{RISK_WEIGHTS['cross_category']})")

        # ------------------------------------------------------------------
        # 7. LLM Coherence signal
        # ------------------------------------------------------------------
        llm_result = llm_scores.get(record_id)
        if llm_result:
            llm_score = llm_result.get("score", 10)
            llm_reason = llm_result.get("reason", "")
            if llm_score <= 3:
                score += RISK_WEIGHTS["llm_incoherence"]
                factors.append(f"LLM Incoherence {llm_score}/10 (+{RISK_WEIGHTS['llm_incoherence']})")
            elif llm_score <= 5:
                score += RISK_WEIGHTS["llm_suspicious"]
                factors.append(f"LLM Suspicious {llm_score}/10 (+{RISK_WEIGHTS['llm_suspicious']})")

        # ------------------------------------------------------------------
        # Cap at 100
        # ------------------------------------------------------------------
        score = min(score, 100)

        scored_records.append({
            "id": record_id,
            "data": data,
            "risk_score": score,
            "risk_factors": factors,
            "flagged": score >= FLAG_THRESHOLD,
            "action": "MANUAL_REVIEW" if score >= FLAG_THRESHOLD else "AUTO_APPROVED",
        })

    # Sort by risk score descending
    scored_records.sort(key=lambda x: -x["risk_score"])

    return scored_records


def get_risk_summary(scored_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Generate summary statistics for the risk scores."""
    total = len(scored_records)
    flagged = sum(1 for r in scored_records if r["flagged"])
    high_risk = sum(1 for r in scored_records if r["risk_score"] >= 45)
    medium_risk = sum(1 for r in scored_records if 20 <= r["risk_score"] < 45)
    low_risk = sum(1 for r in scored_records if r["risk_score"] < 20)

    return {
        "total_transactions": total,
        "flagged_for_review": flagged,
        "high_risk": high_risk,
        "medium_risk": medium_risk,
        "low_risk": low_risk,
        "flag_rate": round(flagged / total * 100, 1) if total > 0 else 0,
    }
