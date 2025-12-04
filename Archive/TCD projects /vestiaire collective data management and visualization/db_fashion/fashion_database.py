#!/usr/bin/env python


import os
import math
from datetime import datetime, timezone
from pathlib import Path
import re
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from typing import List, Optional

# ------------------------------------------------------------------
CSV_PATH   = os.getenv("CSV_PATH", "vestiaire_transformed.csv")
DB_USER    = os.getenv("DB_USER",  "root")
DB_PASS    = os.getenv("DB_PASS",  "andrea2019")
DB_HOST    = os.getenv("DB_HOST",  "127.0.0.1")
DB_PORT    = os.getenv("DB_PORT",  "3306")
DB_NAME    = os.getenv("DB_NAME",  "fashion_database")
READ_CHUNK_ROWS = 100_000          
INSERT_CHUNK_ROWS = 50_000      
# ------------------------------------------------------------------
GENDER_MAP = {
    "women": "female", "woman": "female", "female": "female",
    "men": "male", "man": "male", "male": "male",
    "unisex": "unisex", "kids": "kids",
}
SEASON_MAP = {
    "autumn / winter": "fw", "fall / winter": "fw", "fw": "fw", "winter": "fw",
    "spring / summer": "ss", "ss": "ss", "summer": "ss",
    "all seasons": "all_seasons", "all_seasons": "all_seasons",
}
CONDITION_MAP = {
    "never worn": "new", "new with tag": "new", "new": "new",
    "like new": "like_new",
    "very good": "very_good", "very good condition": "very_good",
    "good": "good", "good condition": "good",
    "acceptable": "acceptable",
}
BOOL_COLS = [
    "sold", "available", "in_stock",
    "should_be_gone", "has_cross_border_fees"
]
# ------------------------------------------------------------------
engine_url = (
    f"mysql+pymysql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    "?charset=utf8mb4"
)
engine = create_engine(engine_url, pool_recycle=3600, future=True)
# ------------------------------------------------------------------
def parse_bool(val) -> bool:
    """converting true/false like values to boolean True/False"""
    if pd.isna(val):
        return False
    return str(val).strip().lower() in {"1", "true", "t", "yes", "y"}
def map_enum(val: str, mapping: dict):
    """normalization of enum-like values using a mapping dict"""
    if pd.isna(val):
        return None
    return mapping.get(str(val).strip().lower())


def parse_ship_days(s):
   
    if pd.isna(s):
        return 0
    txt = str(s).strip().lower()

    # common cases
    if "same day" in txt or re.search(r"\b0\s*day", txt):
        return 0

    # hours-> days
    m_hours = re.search(r"(\d+)\s*(h|hour|hours)", txt)
    if m_hours:
        hours = int(m_hours.group(1))
        return int(math.ceil(hours / 24.0))

    
    m_days = re.search(r"(\d+)", txt)
    if m_days:
        d = int(m_days.group(1))
        return max(0, min(d, 30)) 

    return 0


def records_no_nan(df: pd.DataFrame):
    """converts a DataFrame to list of dicts, replacing NaN/±inf with None"""
    cols = list(df.columns)
    out = []
    # assicurati che i valori siano Python-native (non numpy scalars)
    df_obj = df.astype(object)
    for row in df_obj.itertuples(index=False, name=None):
        rec = {}
        for col, val in zip(cols, row):
            if val is None:
                rec[col] = None
            elif isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                rec[col] = None
            else:
                rec[col] = val
        out.append(rec)
    return out

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    normalization dataframe so that it respects DB scheme
    """
    # -------------------------------------------------------------
    text_cols = [
        "product_type","product_name","product_description","product_keywords",
        "product_gender_target","product_category","product_season","product_condition",
        "brand_name","brand_url","product_material","product_color",
        "warehouse_name","seller_username","seller_country","seller_badge","usually_ships_within"
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # ---------- BOOLEAN --------------------------------------------
    for col in BOOL_COLS:
        if col in df.columns:
            df[col] = df[col].apply(parse_bool).astype(int)

    # ---------- ENUM NORMALIZATION ----------------------------------
    if "product_gender_target" in df.columns:
        df["product_gender_target"] = df["product_gender_target"].apply(lambda x: map_enum(x, GENDER_MAP))
    if "product_season" in df.columns:
        df["product_season"] = df["product_season"].apply(lambda x: map_enum(x, SEASON_MAP))
    if "product_condition" in df.columns:
        df["product_condition"] = df["product_condition"].apply(lambda x: map_enum(x, CONDITION_MAP))

    # ---------- usually_ships_within → days ----------
    if "usually_ships_within" in df.columns:
        df["usually_ships_within_days"] = df["usually_ships_within"].apply(parse_ship_days).astype(int)

    # ---------- KEYWORDS:remove redundant brackets ----------
    if "product_keywords" in df.columns:
        df["product_keywords"] = (
            df["product_keywords"]
              .fillna("")
              .astype(str)
              .str.replace(r"[{}\[\]]", "", regex=True)
        )

    # ----------  columns with int values ----------
    int_cols = [
        "product_like_count","seller_products_sold","seller_num_products_listed",
        "seller_community_rank","seller_num_followers"
    ]
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).round().astype(int)

    # ---------- columns with float values----------
    float_cols = [
        "price_usd","seller_price","seller_earning",
        "price_usd_log","seller_price_log","seller_earning_log",
        "commission_rate","seller_margin"
    ]
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ---------- seller_pass_rate (0..100) ----------
    if "seller_pass_rate" in df.columns:
        # normalization value with ',' (in case the CSV uses simbol like ',' as decimal separator)
        df["seller_pass_rate"] = (
            df["seller_pass_rate"]
              .astype(str)
              .str.strip()
              .str.replace("%", "", regex=False)
              .str.replace(",", ".", regex=False)
              .replace({"": None, "nan": None, "None": None, "N/A": None, "-": None, "—": None})
        )
        df["seller_pass_rate"] = pd.to_numeric(df["seller_pass_rate"], errors="coerce")

        # fraction (0..1) -> percentage
        mfrac = df["seller_pass_rate"].between(0, 1, inclusive="both")
        df.loc[mfrac, "seller_pass_rate"] = df.loc[mfrac, "seller_pass_rate"] * 100.0

        # range express by DB
        df.loc[~df["seller_pass_rate"].between(0, 100, inclusive="both"), "seller_pass_rate"] = None

        # round to 2 decimals
        df["seller_pass_rate"] = df["seller_pass_rate"].round(2)

    # ---------- empty strings -> None ----------
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].replace({"": None})

    # ---------- NaN/±inf -> None (NULL) ----------
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df = df.where(pd.notnull(df), None)

    return df
def insert_df(df: pd.DataFrame, table: str, ix_cols: Optional[List[str]] = None):
    if df is None or df.empty:
        return

    cols = list(df.columns)
    col_names    = ", ".join(f"`{c}`" for c in cols)
    placeholders = ", ".join(f":{c}" for c in cols)

    # build ON DUPLICATE
    on_dup = ""
    if ix_cols:
        updatable = [c for c in cols if c not in ix_cols]
        if updatable:
            updates = ", ".join(f"`{c}` = VALUES(`{c}`)" for c in updatable)
            on_dup = f" ON DUPLICATE KEY UPDATE {updates}"
        else:
            pk = ix_cols[0]
            on_dup = f" ON DUPLICATE KEY UPDATE `{pk}` = `{pk}`"

    sql = f"INSERT INTO {table} ({col_names}) VALUES ({placeholders}){on_dup}"

    with engine.begin() as conn:
        total = len(df)
        for start in range(0, total, INSERT_CHUNK_ROWS):
            end = min(start + INSERT_CHUNK_ROWS, total)
            chunk = df.iloc[start:end]
            # converting every row, replacing NaN/±inf with None
            params = records_no_nan(chunk)
            if params:  # evita esecuzione vuota
                conn.execute(text(sql), params)

   
seller_cols = [
    "seller_id", "seller_username", "seller_country", "seller_badge",
    "usually_ships_within_days", "seller_products_sold",
    "seller_num_products_listed", "seller_community_rank",
    "seller_num_followers", "seller_pass_rate"
]
product_cols = [
    "product_id", "brand_id", "seller_id", "warehouse_name",
    "product_type", "product_name", "product_description",
    "product_keywords", "product_gender_target", "product_category",
    "product_season", "product_condition", "product_material",
    "product_color", "product_like_count", "sold", "available",
    "in_stock", "should_be_gone", "has_cross_border_fees", "buyers_fees"
]

snap_cols = [
    "product_id",
    "price_usd", "seller_price", "seller_earning",
    "seller_margin", "commission_rate",
    "price_usd_log", "seller_price_log", "seller_earning_log"
]
# ------------------------------------------------------------------
def main():
    if not Path(CSV_PATH).exists():
        raise FileNotFoundError(f"CSV non trovato: {CSV_PATH}")

    reader = pd.read_csv(
        CSV_PATH,
        chunksize=READ_CHUNK_ROWS,
        low_memory=False
    )
    for i, raw in enumerate(reader, start=1):
        print(f"Blocco {i} → {len(raw):,} righe")
        raw = clean_dataframe(raw)
        #-------------------------------------------
        brand_df = (
            raw[["brand_id", "brand_name", "brand_url"]]
            .drop_duplicates("brand_id")
        )
        seller_df = raw[seller_cols].drop_duplicates("seller_id")
        wh_df = raw[["warehouse_name"]].dropna().drop_duplicates()
        insert_df(brand_df,   "brand",   ix_cols=["brand_id"])
        insert_df(seller_df,  "seller",  ix_cols=["seller_id"])
        wh_df = wh_df.drop_duplicates(subset=["warehouse_name"])
        insert_df(wh_df,      "warehouse", ix_cols=["warehouse_name"])
        #-----------------------------------------
        product_df = raw[product_cols]
        insert_df(product_df, "product", ix_cols=["product_id"])
        #--------------------------------------
        snap_df = raw[snap_cols].copy()
        snap_df["snapshot_ts"] = datetime.now(timezone.utc).replace(tzinfo=None)
        snap_df = snap_df[["product_id", "snapshot_ts"] + snap_cols[1:]]
        insert_df(snap_df, "price_snapshot")

    print("Import completato senza errori!")

if __name__ == "__main__":
    main()
