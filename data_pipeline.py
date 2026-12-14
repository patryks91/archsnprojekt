"""Pobranie, walidacja i transakcyjny import Enamine50k do PostgreSQL."""

import hashlib
import math
import os
import urllib.request
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv
from rdkit import Chem

REVISION = "a403233919b7216ab0b41a625bdf28cd8661086e"
SOURCE_URL = (
    f"https://raw.githubusercontent.com/coleygroup/molpal/{REVISION}"
    "/data/Enamine50k_scores.csv.gz"
)
SHA256 = "e61674d6ea7b06b04bed88a5a2630654eadce6aec03b4a70caac0b6488bea4af"
DATASET = "enamine50k_4unn_vina"
ROOT = Path(__file__).resolve().parent


def download_data():
    path = ROOT / "data/raw/Enamine50k_scores.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(SOURCE_URL, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("Pobrany plik ma inną sumę SHA-256 niż oczekiwana.")
        temporary = path.with_suffix(".part")
        temporary.write_bytes(content)
        temporary.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Lokalny plik nie odpowiada wersji źródłowej (SHA-256).")
    return path


def prepare_data(path):
    raw = pd.read_csv(path, keep_default_na=False, dtype=str)
    if list(raw.columns) != ["smiles", "score"] or raw.empty:
        raise ValueError("Oczekiwano niepustego CSV z kolumnami smiles,score.")
    frame = raw.rename(columns={"score": "docking_score"}).copy()
    frame.insert(0, "source_row", range(1, len(frame) + 1))
    frame["docking_score"] = pd.to_numeric(frame["docking_score"], errors="coerce")
    canonical = []
    for smiles in frame["smiles"]:
        molecule = Chem.MolFromSmiles(smiles)
        canonical.append(Chem.MolToSmiles(molecule) if molecule is not None else None)
    frame["canonical_smiles"] = canonical
    frame["rejection_reason"] = [
        "; ".join(
            reason
            for failed, reason in [
                (not smiles.strip() or canonical_smiles is None, "invalid_smiles"),
                (not math.isfinite(score), "missing_or_nonfinite_score"),
            ]
            if failed
        )
        for smiles, canonical_smiles, score in zip(
            frame["smiles"], canonical, frame["docking_score"], strict=True
        )
    ]
    rejected = frame.loc[frame["rejection_reason"] != ""].copy()
    valid = frame.loc[frame["rejection_reason"] == ""].drop(columns="rejection_reason")
    # Jedna cząsteczka = jeden element puli. Pierwszy rekord w kolejności pliku;
    # nigdy nie wybieramy reprezentanta na podstawie najlepszego wyniku dockingu.
    duplicates = valid.loc[valid.duplicated("canonical_smiles", keep="first")].copy()
    clean = valid.drop_duplicates("canonical_smiles", keep="first").copy()
    if clean.empty:
        raise ValueError("Po walidacji nie pozostały żadne cząsteczki.")
    output = ROOT / "data/processed"
    output.mkdir(parents=True, exist_ok=True)
    rejected.to_csv(output / "rejected.csv", index=False)
    duplicates.to_csv(output / "duplicates.csv", index=False)
    clean.to_csv(output / "molecules.csv", index=False)
    report = pd.Series(
        {
            "source_rows": len(raw),
            "rejected_rows": len(rejected),
            "duplicate_rows": len(duplicates),
            "import_rows": len(clean),
        },
        name="count",
    )
    assert len(raw) == len(rejected) + len(duplicates) + len(clean)
    return clean, report


def connect_db():
    load_dotenv(ROOT / ".env", override=False)
    password = os.environ.get("POSTGRES_PASSWORD")
    if not password:
        raise RuntimeError("Brak POSTGRES_PASSWORD. Skopiuj .env.example do .env.")
    return psycopg.connect(
        host=os.environ.get("POSTGRES_HOST", "127.0.0.1"),
        port=os.environ.get("POSTGRES_PORT", "5433"),
        dbname=os.environ.get("POSTGRES_DB", "molpal"),
        user=os.environ.get("POSTGRES_USER", "molpal"),
        password=password,
        connect_timeout=10,
    )


def import_data(frame):
    # Cała operacja (DDL, metadane, COPY i kontrola) jest jedną transakcją.
    with connect_db() as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS molpal")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS molpal.datasets (
                dataset_id TEXT PRIMARY KEY, source_url TEXT NOT NULL,
                sha256 TEXT NOT NULL, target_pdb TEXT NOT NULL,
                docking_method TEXT NOT NULL, score_units TEXT NOT NULL,
                row_count INTEGER NOT NULL, imported_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS molpal.molecules (
                dataset_id TEXT NOT NULL REFERENCES molpal.datasets(dataset_id),
                source_row INTEGER NOT NULL, smiles TEXT NOT NULL,
                canonical_smiles TEXT NOT NULL, docking_score DOUBLE PRECISION NOT NULL,
                PRIMARY KEY (dataset_id, source_row),
                UNIQUE (dataset_id, canonical_smiles),
                CHECK (docking_score > '-Infinity'::float8
                       AND docking_score < 'Infinity'::float8)
            )
        """)
        conn.execute(
            """
            INSERT INTO molpal.datasets
                (dataset_id, source_url, sha256, target_pdb, docking_method, score_units, row_count)
            VALUES (%s, %s, %s, '4UNN', 'AutoDock Vina', 'kcal/mol', %s)
            ON CONFLICT (dataset_id) DO UPDATE SET
                source_url = EXCLUDED.source_url, sha256 = EXCLUDED.sha256,
                row_count = EXCLUDED.row_count, imported_at = now()
        """,
            (DATASET, SOURCE_URL, SHA256, len(frame)),
        )
        conn.execute(
            "CREATE TEMP TABLE incoming (LIKE molpal.molecules) ON COMMIT DROP"
        )
        with conn.cursor() as cursor:
            with cursor.copy("COPY incoming FROM STDIN") as copy:
                for row in frame.itertuples(index=False):
                    copy.write_row(
                        (
                            DATASET,
                            row.source_row,
                            row.smiles,
                            row.canonical_smiles,
                            row.docking_score,
                        )
                    )
        # Odświeżamy wyłącznie ten konkretny zbiór; ponowne uruchomienie nie dubluje danych.
        conn.execute("DELETE FROM molpal.molecules WHERE dataset_id = %s", (DATASET,))
        conn.execute("INSERT INTO molpal.molecules SELECT * FROM incoming")
        count = conn.execute(
            "SELECT count(*) FROM molpal.molecules WHERE dataset_id = %s", (DATASET,)
        ).fetchone()[0]
        if count != len(frame):
            raise ValueError(f"Niezgodna liczba rekordów: {count} != {len(frame)}")
    return count
