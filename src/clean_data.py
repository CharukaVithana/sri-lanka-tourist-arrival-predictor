"""
Step 2: Data Cleaning & Merging Script
--------------------------------------
Reads the four original SLTDA Excel files (2023, 2024, 2025, 2026),
cleans formatting issues, standardizes country names across years,
validates all totals against the official reported totals, converts
wide format (12 month columns) into long/tidy format (1 row per
country-year-month), and saves the final CSV.

Source: Sri Lanka Tourism Development Authority (SLTDA)
https://sltda.gov.lk/index.php/en/tourist-arrivals-from-all-countries
"""

from pathlib import Path
import re
import openpyxl
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_CSV = PROCESSED_DIR / "cleaned_tourist_arrivals.csv"

# Metadata for each raw Excel file
# (year, filename, sheet_name, header_row, start_col_index, number_of_months)
FILE_SPECS = [
    (2023, "All Countries 2023 ( Jan _ Dec).xlsx", "Sheet1", 3, 1, 12),
    (2024, "All-Countries-2024-Jan-Dec.xlsx", "Sheet1", 2, 2, 12),
    (2025, "All_Countries_Jan_ Dec_ 2025 Final.xlsx", "All Country", 3, 2, 12),
    (2026, "All_Countries-Jan-Nov-2026..xlsx", "All Country", 3, 3, 11),
]

MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

# Explicit country name standardization map (after trimming spaces/newlines)
COUNTRY_NAME_MAP = {
    "Congo, The Democratic Republic": "Democratic Republic of Congo",
    "Cote Divoire": "Cote d'Ivoire",
    "Cote d'lvoire": "Cote d'Ivoire",  # fixes lowercase 'l' typo in 2025
    "Gambia, The": "The Gambia",
    "Kosovar": "Kosovo",
    "Lao, People's Democratic": "Lao People's Democratic Republic",
    "Lao, People's Democratic Republic": "Lao People's Democratic Republic",
    "Libya(Libyan Arab Jamahir)": "Libya",
    "Saint Vincent The Grenadi": "Saint Vincent and the Grenadines",
    "Saint Vincent and the Grenadi": "Saint Vincent and the Grenadines",
    "Slovakia(Slovak Republic)": "Slovakia",
    "South Africa-Zuid Afrika": "South Africa",
    "TUVALU": "Tuvalu",
    "Viet Nam": "Vietnam",
    "Yemen (Yemen Arab Republic)": "Yemen",
    "Zambia(Northern Rhodesia)": "Zambia",
    # Note: 2024 lists only 'Congo' (unseparated). Kept distinct rather than
    # guessing whether it represents DRC, Republic of Congo, or combined.
    "Congo": "Congo (Unspecified in 2024)",
}


def clean_country_name(raw_name: str) -> str:
    """Remove newlines, collapse extra spaces, and standardize known variants."""
    cleaned = re.sub(r"\s+", " ", str(raw_name)).strip()
    return COUNTRY_NAME_MAP.get(cleaned, cleaned)


def load_and_clean_year(
    year: int,
    filename: str,
    sheet_name: str,
    header_row: int,
    start_col: int,
    n_months: int,
) -> tuple[pd.DataFrame, dict]:
    """Load one SLTDA Excel file, validate totals, and return long-format rows."""
    file_path = RAW_DIR / filename
    wb = openpyxl.load_workbook(file_path, data_only=True)
    ws = wb[sheet_name]

    records = []
    skipped_repeated_headers = 0
    imputed_blanks = []
    reported_monthly_totals = None
    reported_annual_total = None

    for r in range(header_row + 1, ws.max_row + 1):
        row = [ws.cell(r, start_col + i).value for i in range(2 + n_months + 1)]

        # Skip completely empty rows
        if all(v is None for v in row):
            continue

        rank_val, country_val = row[0], row[1]

        # Skip repeated table headers (appear mid-sheet in 2025 and 2026)
        if isinstance(rank_val, str) and rank_val.strip().lower() in ("no", "rank"):
            skipped_repeated_headers += 1
            continue

        # Capture the official Total row and stop reading
        if (
            (isinstance(rank_val, str) and "total" in rank_val.strip().lower())
            or (isinstance(country_val, str) and "total" in country_val.strip().lower())
        ):
            reported_monthly_totals = [int(v) for v in row[2 : 2 + n_months]]
            reported_annual_total = int(row[2 + n_months])
            break

        country = clean_country_name(country_val)
        month_values = row[2 : 2 + n_months]
        row_total = int(row[2 + n_months])

        cleaned_months = []
        for m_idx, val in enumerate(month_values, start=1):
            if val is None:
                # Only treat blank as 0 if the rest of the row already equals
                # the official reported row total (verified mathematically).
                non_blank_sum = sum(v for v in month_values if v is not None)
                if non_blank_sum == row_total:
                    imputed_blanks.append(f"{country} ({year}-{m_idx:02d}) -> 0")
                    val = 0
                else:
                    raise ValueError(
                        f"Unverified blank cell: {country} {year}-{m_idx:02d} "
                        f"(sum={non_blank_sum}, reported_total={row_total})"
                    )
            int_val = int(round(float(val)))
            if int_val < 0:
                raise ValueError(f"Negative arrivals found: {country} {year}-{m_idx:02d} = {int_val}")
            cleaned_months.append(int_val)

            records.append(
                {
                    "date": f"{year}-{m_idx:02d}-01",
                    "year": year,
                    "month": m_idx,
                    "month_name": MONTH_NAMES[m_idx - 1],
                    "country": country,
                    "arrivals": int_val,
                }
            )

        # Verify each country's row sum matches its reported annual total
        if sum(cleaned_months) != row_total:
            raise ValueError(
                f"Row sum mismatch for {country} ({year}): "
                f"{sum(cleaned_months)} != {row_total}"
            )

    df_year = pd.DataFrame(records)

    # Verify computed monthly and annual totals match the official SLTDA totals
    computed_monthly = (
        df_year.groupby("month")["arrivals"].sum().reindex(range(1, n_months + 1)).tolist()
    )
    computed_annual = int(df_year["arrivals"].sum())

    if reported_monthly_totals is not None and computed_monthly != reported_monthly_totals:
        raise ValueError(
            f"Monthly total mismatch in {year}: {computed_monthly} != {reported_monthly_totals}"
        )
    if reported_annual_total is not None and computed_annual != reported_annual_total:
        raise ValueError(
            f"Annual total mismatch in {year}: {computed_annual} != {reported_annual_total}"
        )

    summary = {
        "year": year,
        "countries": int(df_year["country"].nunique()),
        "months": n_months,
        "rows": len(df_year),
        "total_arrivals": computed_annual,
        "repeated_headers_removed": skipped_repeated_headers,
        "verified_blanks_set_to_zero": imputed_blanks,
    }
    return df_year, summary


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    yearly_frames = []
    print("=== CLEANING & VALIDATING SLTDA EXCEL FILES (2023-2026) ===\n")

    for spec in FILE_SPECS:
        df_year, summary = load_and_clean_year(*spec)
        yearly_frames.append(df_year)
        print(
            f"Year {summary['year']}: "
            f"{summary['countries']} countries x {summary['months']} months = "
            f"{summary['rows']:,} rows | Total Arrivals = {summary['total_arrivals']:,} "
            f"(EXACT MATCH)"
        )
        if summary["repeated_headers_removed"]:
            print(f"  - Removed {summary['repeated_headers_removed']} repeated mid-sheet header rows.")
        if summary["verified_blanks_set_to_zero"]:
            print(f"  - Verified blank cells filled with 0: {', '.join(summary['verified_blanks_set_to_zero'])}")

    df = pd.concat(yearly_frames, ignore_index=True)
    df = df.sort_values(["country", "year", "month"]).reset_index(drop=True)

    # Final data integrity checks
    missing_count = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated(subset=["country", "year", "month"]).sum())
    negative_count = int((df["arrivals"] < 0).sum())

    assert missing_count == 0, f"Unexpected missing values: {missing_count}"
    assert duplicate_count == 0, f"Unexpected duplicate rows: {duplicate_count}"
    assert negative_count == 0, f"Unexpected negative values: {negative_count}"

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print("\n=== FINAL CLEANED DATASET SUMMARY ===")
    print(f"Saved to: {OUTPUT_CSV}")
    print(f"Total rows: {len(df):,}")
    print(f"Total columns: {df.shape[1]} -> {list(df.columns)}")
    print(f"Unique standardized countries: {df['country'].nunique()}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()} ({df['date'].nunique()} months)")
    print(f"Total arrivals (2023 - Nov 2026): {int(df['arrivals'].sum()):,}")
    print(f"Missing values: {missing_count} | Duplicates: {duplicate_count} | Negative values: {negative_count}")

    # Report countries that do NOT appear in all 4 years (for honest Data Card documentation)
    year_presence = df.groupby("country")["year"].apply(lambda s: sorted(s.unique().tolist()))
    partial_countries = year_presence[year_presence.apply(len) < 4]
    print(f"\nCountries appearing in fewer than 4 years ({len(partial_countries)}):")
    for country, years in partial_countries.items():
        print(f"  - {country}: {years}")

    print("\nFirst 5 rows:")
    print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
