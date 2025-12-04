import pandas as pd

def clean_bank_additional(input_path: str, output_path: str) -> pd.DataFrame:
   
    # 1) Lettura (separatore ;)
    df = pd.read_csv(input_path, sep=';')

    # 2) Colonne in minuscolo senza spazi
    df.columns = [c.strip().lower() for c in df.columns]

    # 3) unknown→NaN tranne contact & poutcome
    obj_cols = df.select_dtypes(include="object").columns.tolist()
    cols_to_nan = [c for c in obj_cols if c not in ("contact", "poutcome")]
    df[cols_to_nan] = df[cols_to_nan].replace("unknown", pd.NA)

    # 4) drop righe con NaN (escluse contact/poutcome)
    cols_for_drop = [c for c in df.columns if c not in ("contact", "poutcome")]
    df = df.dropna(subset=cols_for_drop)

    # 5) yes/no → 1/0
    yes_no_map = {"yes": 1, "no": 0}
    for col in ("default", "housing", "loan", "y"):
        if col in df.columns:
            df[col] = df[col].map(yes_no_map)

    # 6) mese stringa → numero
    month_map = {"jan":1,"feb":2,"mar":3,"apr":4,"may":5,"jun":6,
                 "jul":7,"aug":8,"sep":9,"oct":10,"nov":11,"dec":12}
    if "month" in df.columns:
        df["month_num"] = df["month"].map(month_map)

    # 7) Salvataggio
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    in_file  = "bank-additional-full.csv"
    out_file = "bank-additional-clean.csv"

    cleaned = clean_bank_additional(in_file, out_file)
    print("Pulizia completata – righe finali:", len(cleaned))
    print(cleaned.head())
