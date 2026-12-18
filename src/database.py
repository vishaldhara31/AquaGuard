"""
SQLite database helper for AquaGuard community water reports.

Stores user-submitted water quality reports in data/aquaguard.db and
seeds 9 realistic sample reports across Indian cities on first run.
"""

import sqlite3
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "aquaguard.db"

# Realistic sample reports across Indian cities (inserted only once if table is empty)
SAMPLE_REPORTS = [
    (
        "Yamuna Vihar, Delhi",
        28.7041,
        77.2747,
        "Smell",
        "Strong ammonia and sewage-like odour from tap water in the morning.",
        "2026-12-10",
        "High",
    ),
    (
        "Dharavi, Mumbai",
        19.0402,
        72.8508,
        "Colour",
        "Brownish, muddy water coming through municipal pipeline after rain.",
        "2026-12-11",
        "High",
    ),
    (
        "Bellandur, Bengaluru",
        12.9279,
        77.6762,
        "Smell",
        "Chemical smell and slight foaming near lake-fed borewell supply.",
        "2026-12-12",
        "High",
    ),
    (
        "Ennore, Chennai",
        13.2146,
        80.3203,
        "Taste",
        "Salty and metallic taste in groundwater handpump.",
        "2026-12-12",
        "Medium",
    ),
    (
        "Tollygunge, Kolkata",
        22.4989,
        88.3456,
        "Colour",
        "Yellowish tint and sediment settling at bottom of storage bucket.",
        "2026-12-13",
        "Medium",
    ),
    (
        "Musheerabad, Hyderabad",
        17.4192,
        78.4983,
        "Taste",
        "Bitter chemical taste and excess chlorine odour in morning supply.",
        "2026-12-14",
        "Medium",
    ),
    (
        "Kothrud, Pune",
        18.5074,
        73.8077,
        "Other",
        "White chalky residue left on utensils after boiling tap water.",
        "2026-12-15",
        "Low",
    ),
    (
        "Sanganer, Jaipur",
        26.8206,
        75.7924,
        "Colour",
        "Faint reddish-pink discoloration noticed in borewell water.",
        "2026-12-16",
        "High",
    ),
    (
        "Kankarbagh, Patna",
        25.5994,
        85.1586,
        "Taste",
        "Earthy, metallic taste after recent street pipeline repair.",
        "2026-12-17",
        "Medium",
    ),
]


def _get_connection() -> sqlite3.Connection:
    """Open a connection to the SQLite database."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db() -> None:
    """Create the reports table if needed and seed sample data once."""
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location_name TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                issue_type TEXT NOT NULL,
                description TEXT,
                report_date TEXT NOT NULL,
                risk_level TEXT NOT NULL DEFAULT 'Medium',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        # Insert sample reports only when the table is empty
        cursor = conn.execute("SELECT COUNT(*) FROM reports")
        count = cursor.fetchone()[0]
        if count == 0:
            conn.executemany(
                """
                INSERT INTO reports (
                    location_name, latitude, longitude,
                    issue_type, description, report_date, risk_level
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                SAMPLE_REPORTS,
            )
        conn.commit()


def add_report(
    location_name: str,
    latitude: float,
    longitude: float,
    issue_type: str,
    description: str,
    report_date: str,
    risk_level: str = "Medium",
) -> None:
    """Insert a new community water report into SQLite."""
    init_db()
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO reports (
                location_name, latitude, longitude,
                issue_type, description, report_date, risk_level
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                location_name.strip(),
                float(latitude),
                float(longitude),
                issue_type,
                description.strip(),
                str(report_date),
                risk_level,
            ),
        )
        conn.commit()


def get_all_reports() -> pd.DataFrame:
    """Fetch all community reports as a pandas DataFrame."""
    init_db()
    with _get_connection() as conn:
        df = pd.read_sql_query(
            """
            SELECT id, location_name, latitude, longitude,
                   issue_type, description, report_date, risk_level
            FROM reports
            ORDER BY report_date DESC, id DESC
            """,
            conn,
        )
    return df
