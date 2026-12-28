"""
Vendor Fraud Analysis Module (CK)
Aggregates transaction-level anomalies into vendor-level risk profiles.

Uses Qdrant features:
- Scroll API: Bulk data extraction
- Batch Query API: Efficient similarity checks
- Recommend API: Find similar vendors

Author: CK
"""

import statistics
from collections import defaultdict
from typing import Any


def analyze_vendors(
    records: list[dict[str, Any]],
    anomalies: list[dict[str, Any]],
    scored_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Aggregate transaction-level data into vendor-level risk profiles.
    
    Returns a list of vendor profiles sorted by risk score (descending).
    """
    # Build lookup structures
    anomaly_by_id = defaultdict(list)
    for a in anomalies:
        anomaly_by_id[a["id"]].append(a)
    
    score_by_id = {r["id"]: r for r in scored_records}
    
    # Aggregate by vendor
    vendor_data = defaultdict(lambda: {
        "transactions": [],
        "anomalies": [],
        "risk_scores": [],
        "amounts": [],
        "dates": [],
    })
    
    for record in records:
        vid_raw = record["data"].get("vendor_id")
        if vid_raw is None:
            continue
        vid = str(vid_raw)
        
        vdata = vendor_data[vid]
        vdata["transactions"].append(record)
        vdata["amounts"].append(float(record["data"].get("total", 0) or record["data"].get("amount", 0) or 0))
        
        if record["data"].get("date"):
            vdata["dates"].append(record["data"]["date"])
        
        # Collect anomalies for this transaction
        for a in anomaly_by_id.get(record["id"], []):
            vdata["anomalies"].append(a)
        
        # Collect risk scores
        if record["id"] in score_by_id:
            vdata["risk_scores"].append(score_by_id[record["id"]]["risk_score"])
    
    # Compute vendor-level metrics
    vendor_profiles = []
    
    for vid, vdata in vendor_data.items():
        tx_count = len(vdata["transactions"])
        total_spend = sum(vdata["amounts"])
        avg_amount = statistics.mean(vdata["amounts"]) if vdata["amounts"] else 0
        
        # Risk metrics
        anomaly_count = len(vdata["anomalies"])
        anomaly_rate = anomaly_count / tx_count if tx_count > 0 else 0
        
        # Distinct transactions with high-severity anomalies to avoid ratio > 100%
        high_sev_tx_count = len({a["id"] for a in vdata["anomalies"] if a["severity"] == "high"})
        high_severity_rate = min(1.0, high_sev_tx_count / tx_count) if tx_count > 0 else 0
        
        avg_risk_score = statistics.mean(vdata["risk_scores"]) if vdata["risk_scores"] else 0
        max_risk_score = max(vdata["risk_scores"]) if vdata["risk_scores"] else 0
        flagged_count = sum(1 for s in vdata["risk_scores"] if s >= 45)
        
        # Anomaly type breakdown
        anomaly_types = defaultdict(int)
        for a in vdata["anomalies"]:
            anomaly_types[a["type"]] += 1
        
        # Calculate vendor risk score (0-100) incorporating Peak Threat + Volume Exposure
        flagged_volume_pts = min(35, flagged_count * 1.5)  # Impact of total flagged fraud invoices
        peak_threat_pts = max_risk_score * 0.40  # Peak invoice severity impact
        anomaly_ratio_pts = min(1.0, anomaly_rate) * 25  # Anomaly frequency
        avg_score_pts = avg_risk_score * 0.15

        vendor_risk = min(100, int(peak_threat_pts + flagged_volume_pts + anomaly_ratio_pts + avg_score_pts))

        # Calibrated Risk Level classification
        if vendor_risk >= 45 or flagged_count >= 15:
            risk_level = "HIGH"
        elif vendor_risk >= 20 or flagged_count >= 5:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        # Risk factors
        risk_factors = []
        if anomaly_rate > 0.15:
            risk_factors.append(f"High anomaly rate ({anomaly_rate:.1%})")
        if high_sev_tx_count > 0:
            risk_factors.append(f"{high_sev_tx_count} high-severity transactions")
        if flagged_count > 0:
            risk_factors.append(f"{flagged_count} transactions flagged for review")
        if "near_duplicate" in anomaly_types:
            risk_factors.append(f"{anomaly_types['near_duplicate']} near-duplicate invoices")
        if "amount_outlier" in anomaly_types:
            risk_factors.append(f"{anomaly_types['amount_outlier']} amount outliers")
        if "embedding_outlier" in anomaly_types:
            risk_factors.append(f"{anomaly_types['embedding_outlier']} semantic anomalies")
        
        vendor_profiles.append({
            "vendor_id": vid,
            "vendor_name": vdata["transactions"][0]["data"].get("vendor_name", f"Vendor {vid}"),
            "vendor_risk_score": vendor_risk,
            "risk_level": risk_level,
            "risk_factors": risk_factors,
            "metrics": {
                "transaction_count": tx_count,
                "total_spend": round(total_spend, 2),
                "avg_amount": round(avg_amount, 2),
                "anomaly_count": anomaly_count,
                "anomaly_rate": round(anomaly_rate, 4),
                "high_severity_count": high_sev_tx_count,
                "avg_risk_score": round(avg_risk_score, 1),
                "max_risk_score": max_risk_score,
                "flagged_transactions": flagged_count,
            },
            "anomaly_breakdown": dict(anomaly_types),
            "flagged": risk_level == "HIGH",
        })
    
    # Sort by vendor risk score descending
    vendor_profiles.sort(key=lambda x: -x["vendor_risk_score"])
    
    return vendor_profiles


def get_vendor_summary(vendor_profiles: list[dict[str, Any]]) -> dict[str, Any]:
    """Generate summary statistics for all vendors."""
    total = len(vendor_profiles)
    high_risk = sum(1 for v in vendor_profiles if v["risk_level"] == "HIGH")
    medium_risk = sum(1 for v in vendor_profiles if v["risk_level"] == "MEDIUM")
    low_risk = sum(1 for v in vendor_profiles if v["risk_level"] == "LOW")
    
    total_spend = sum(v["metrics"]["total_spend"] for v in vendor_profiles)
    high_risk_spend = sum(v["metrics"]["total_spend"] for v in vendor_profiles if v["risk_level"] == "HIGH")
    
    return {
        "total_vendors": total,
        "high_risk_vendors": high_risk,
        "medium_risk_vendors": medium_risk,
        "low_risk_vendors": low_risk,
        "high_risk_rate": round(high_risk / total * 100, 1) if total > 0 else 0,
        "total_spend": round(total_spend, 2),
        "high_risk_spend": round(high_risk_spend, 2),
        "high_risk_spend_rate": round(high_risk_spend / total_spend * 100, 1) if total_spend > 0 else 0,
    }
