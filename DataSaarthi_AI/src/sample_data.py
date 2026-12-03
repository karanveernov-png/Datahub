"""Deterministic synthetic datasets and ground-truth expectations for DataSaarthi AI.

All built-in datasets are explicitly synthetic and generated with fixed random seeds
so hackathon demos and automated tests are 100% reproducible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DATASET_METADATA: dict[str, dict[str, Any]] = {
    "business_sales": {
        "name": "Business Sales (Synthetic Demo)",
        "filename": "business_sales_synthetic.csv",
        "is_synthetic": True,
        "description": (
            "Synthetic 2025 B2B/SaaS & hardware sales ledger (242 rows) with seasonal Q4 growth, "
            "6 products, 4 regions, intentional missing values, 2 duplicate rows, 2 negative revenue "
            "anomalies, 1 extreme outlier, and 1 constant column (currency)."
        ),
        "ground_truth": {
            "expected_rows": 242,
            "expected_columns": 9,
            "top_product_by_revenue": "CloudSuite Pro",
            "expected_duplicate_rows": 2,
            "expected_constant_columns": ["currency"],
            "expected_negative_revenue_count": 2,
            "expected_missing_columns": ["revenue", "discount_pct", "region"],
            "has_q4_growth": True,
        },
    },
    "college_club_attendance": {
        "name": "College Club Attendance (Synthetic Demo)",
        "filename": "college_club_attendance_synthetic.csv",
        "is_synthetic": True,
        "description": (
            "Synthetic 2025 campus club event attendance log (182 rows) across 6 student clubs, "
            "9 academic months, intentional missing values, 2 duplicate rows, 1 negative attendance "
            "error, 1 viral Tech Fest outlier, and 1 constant column (campus)."
        ),
        "ground_truth": {
            "expected_rows": 182,
            "expected_columns": 8,
            "top_club_by_attendance": "AI & Robotics Society",
            "expected_duplicate_rows": 2,
            "expected_constant_columns": ["campus"],
            "expected_negative_attendance_count": 1,
            "expected_missing_columns": ["attendees", "feedback_score"],
            "has_exam_dip_may": True,
        },
    },
}


def generate_business_sales_df() -> pd.DataFrame:
    """Generate a deterministic synthetic business sales dataset."""
    rng = np.random.default_rng(42)
    products = [
        ("CloudSuite Pro", 1200.0),
        ("Analytics Hub", 850.0),
        ("EdgeSensor Kit", 620.0),
        ("Support Retainer", 480.0),
        ("Starter Pack", 240.0),
        ("Legacy Connector", 180.0),
    ]
    regions = ["North", "South", "East", "West"]
    region_weights = [0.34, 0.26, 0.22, 0.18]
    channels = ["Direct", "Partner", "Online"]

    # 20 records per month across 12 months = 240 base rows
    month_multipliers = {
        1: 0.85, 2: 0.88, 3: 0.94, 4: 0.96, 5: 1.00, 6: 1.04,
        7: 1.02, 8: 1.06, 9: 1.12, 10: 1.22, 11: 1.34, 12: 1.48,
    }

    rows: list[dict[str, Any]] = []
    order_id = 1001
    for month in range(1, 13):
        mult = month_multipliers[month]
        for idx in range(20):
            day = int(rng.integers(1, 29))
            date_str = f"2025-{month:02d}-{day:02d}"
            # Weight CloudSuite Pro slightly higher so it is unambiguously #1
            p_idx = int(rng.choice(len(products), p=[0.26, 0.20, 0.18, 0.14, 0.12, 0.10]))
            product_name, base_price = products[p_idx]
            region = str(rng.choice(regions, p=region_weights))
            channel = str(rng.choice(channels, p=[0.45, 0.30, 0.25]))
            units = int(rng.integers(2, 14))
            discount_pct = float(np.round(rng.uniform(0.0, 18.0), 1))
            noise = float(rng.uniform(0.92, 1.08))
            revenue = round(base_price * units * mult * (1.0 - discount_pct / 100.0) * noise, 2)
            is_enterprise = bool(units >= 9 or product_name == "CloudSuite Pro")

            rows.append(
                {
                    "order_id": f"ORD-{order_id}",
                    "order_date": date_str,
                    "product": product_name,
                    "region": region,
                    "channel": channel,
                    "units_sold": units,
                    "discount_pct": discount_pct,
                    "revenue": revenue,
                    "currency": "USD",  # Intentional constant column
                }
            )
            order_id += 1

    df = pd.DataFrame(rows)

    # Inject intentional missing values (never silently zero-filled)
    for idx in [11, 37, 74, 112, 159, 198, 221]:
        df.loc[idx, "revenue"] = np.nan
    for idx in [5, 29, 63, 104, 147, 185, 210, 233]:
        df.loc[idx, "discount_pct"] = np.nan
    for idx in [18, 82, 134, 176, 205]:
        df.loc[idx, "region"] = np.nan

    # Inject intentional suspicious negative revenue anomalies (data entry / refund errors)
    df.loc[45, "revenue"] = -1450.00
    df.loc[168, "revenue"] = -820.50

    # Inject intentional extreme high outlier
    df.loc[235, "product"] = "CloudSuite Pro"
    df.loc[235, "units_sold"] = 45
    df.loc[235, "revenue"] = 48500.00

    # Inject 2 exact duplicate rows
    dup_rows = df.iloc[[15, 120]].copy()
    df = pd.concat([df, dup_rows], ignore_index=True)
    return df


def generate_college_club_attendance_df() -> pd.DataFrame:
    """Generate a deterministic synthetic college club attendance dataset."""
    rng = np.random.default_rng(108)
    clubs = [
        ("AI & Robotics Society", 72),
        ("Design & UX Guild", 54),
        ("Entrepreneurship Cell", 48),
        ("Debate & Policy Forum", 38),
        ("Open Source Collective", 44),
        ("Photography & Film Club", 34),
    ]
    event_types = ["Workshop", "Talk", "Hack Night"]
    venues = ["Auditorium A", "Innovation Lab", "Seminar Hall 2"]

    # 9 active academic months (Jan-May, Aug-Nov), 20 events per month = 180 base rows
    months = [1, 2, 3, 4, 5, 8, 9, 10, 11]
    month_factors = {
        1: 0.90, 2: 1.00, 3: 1.08, 4: 1.05, 5: 0.62,  # May exam dip
        8: 1.12, 9: 1.18, 10: 1.24, 11: 1.30,
    }

    rows: list[dict[str, Any]] = []
    event_num = 201
    for month in months:
        factor = month_factors[month]
        for _ in range(20):
            day = int(rng.integers(1, 28))
            date_str = f"2025-{month:02d}-{day:02d}"
            c_idx = int(rng.choice(len(clubs), p=[0.25, 0.18, 0.17, 0.14, 0.14, 0.12]))
            club_name, base_att = clubs[c_idx]
            ev_type = str(rng.choice(event_types, p=[0.50, 0.30, 0.20]))
            venue = str(rng.choice(venues, p=[0.35, 0.40, 0.25]))
            attendees = max(8, int(round(base_att * factor * float(rng.uniform(0.82, 1.18)))))
            feedback_score = float(np.round(min(5.0, max(2.5, rng.normal(4.25, 0.42))), 2))
            is_open_to_all = bool(ev_type != "Hack Night")

            rows.append(
                {
                    "event_id": f"EVT-{event_num}",
                    "event_date": date_str,
                    "club_name": club_name,
                    "event_type": ev_type,
                    "venue": venue,
                    "attendees": float(attendees),
                    "feedback_score": feedback_score,
                    "campus": "Main Campus",  # Intentional constant column
                }
            )
            event_num += 1

    df = pd.DataFrame(rows)

    # Intentional missing values
    for idx in [9, 34, 67, 98, 129, 161]:
        df.loc[idx, "attendees"] = np.nan
    for idx in [14, 42, 77, 111, 145, 170]:
        df.loc[idx, "feedback_score"] = np.nan

    # Intentional negative attendance anomaly
    df.loc[52, "attendees"] = -12.0

    # Intentional viral Tech Fest outlier
    df.loc[174, "club_name"] = "AI & Robotics Society"
    df.loc[174, "event_type"] = "Hack Night"
    df.loc[174, "attendees"] = 420.0

    # 2 exact duplicate rows
    dup_rows = df.iloc[[22, 105]].copy()
    df = pd.concat([df, dup_rows], ignore_index=True)
    return df


def ensure_sample_csvs(target_dir: Path | None = None) -> dict[str, Path]:
    """Write both synthetic CSV files to disk if missing or regenerate deterministically."""
    out_dir = target_dir or DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    sales_path = out_dir / DATASET_METADATA["business_sales"]["filename"]
    club_path = out_dir / DATASET_METADATA["college_club_attendance"]["filename"]

    generate_business_sales_df().to_csv(sales_path, index=False)
    generate_college_club_attendance_df().to_csv(club_path, index=False)

    return {
        "business_sales": sales_path,
        "college_club_attendance": club_path,
    }


def load_sample_dataset(key: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a copy of a built-in synthetic dataset and its metadata."""
    if key == "business_sales":
        return generate_business_sales_df(), DATASET_METADATA["business_sales"]
    if key == "college_club_attendance":
        return generate_college_club_attendance_df(), DATASET_METADATA["college_club_attendance"]
    raise ValueError(f"Unknown sample dataset key: {key}")
