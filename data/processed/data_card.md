# Data Card: Sri Lanka Monthly Tourist Arrivals by Country (2023–Nov 2026)

## 1. Overview
This cleaned, long-format dataset contains monthly international tourist arrivals to Sri Lanka broken down by country of nationality/residence from **January 2023 to November 2026** (47 consecutive months). It was created by cleaning, standardizing, and merging the four annual Excel reports published by the **Sri Lanka Tourism Development Authority (SLTDA)**.

- **Filename:** `cleaned_tourist_arrivals.csv`
- **Source Organization:** Sri Lanka Tourism Development Authority (SLTDA)
- **Official Source URL:** https://sltda.gov.lk/index.php/en/tourist-arrivals-from-all-countries
- **Temporal Coverage:** January 2023 – November 2026 (47 months)
- **Geographic Scope:** Sri Lanka (inbound arrivals from 200 standardized countries/territories)
- **Number of Records:** **9,070** rows
- **Number of Columns:** **6** columns
- **Total Tourist Arrivals Represented:** **7,986,132**
- **Missing Values / Duplicates / Negative Values:** 0 / 0 / 0

## 2. Column Descriptions

| Column | Data Type | Description | Example |
|---|---|---|---|
| `date` | Date (`YYYY-MM-DD`) | First day of the reporting year and month | `2023-01-01` |
| `year` | Integer | Reporting calendar year (`2023` to `2026`) | `2023` |
| `month` | Integer | Reporting month number (`1` = Jan to `12` = Dec) | `1` |
| `month_name` | String | Three-letter month abbreviation (`Jan` to `Dec`) | `Jan` |
| `country` | String | Standardized source country/territory name | `India` |
| `arrivals` | Integer | Number of tourist arrivals from that country in that month | `13759` |

## 3. Annual Record & Arrival Totals (Verified Against SLTDA Reports)

| Year | Countries Reported | Months Reported | Records | Total Arrivals |
|---|---|---|---|---|
| 2023 | 190 | 12 (Jan–Dec) | 2,280 | 1,487,303 |
| 2024 | 193 | 12 (Jan–Dec) | 2,316 | 2,053,465 |
| 2025 | 195 | 12 (Jan–Dec) | 2,340 | 2,362,521 |
| 2026 | 194 | 11 (Jan–Nov) | 2,134 | 2,082,843 |
| **Total** | **200 unique** | **47 months** | **9,070** | **7,986,132** |

## 4. Cleaning & Preprocessing Performed
1. Removed sheet titles, shifted blank leading columns, and `Total` summary rows.
2. Removed 5 repeated mid-sheet table header rows in 2025 and 5 in 2026.
3. Trimmed leading/trailing whitespace and newline characters (e.g., `" \nChina"` in 2024 and `"Democratic Republic of Congo \n"` in 2026).
4. Standardized 14 country-name spelling/naming variants across years (e.g., `Viet Nam` → `Vietnam`, `TUVALU` → `Tuvalu`, `Cote d'lvoire` → `Cote d'Ivoire`, `Kosovar` → `Kosovo`, `Libya(Libyan Arab Jamahir)` → `Libya`, `Slovakia(Slovak Republic)` → `Slovakia`, `South Africa-Zuid Afrika` → `South Africa`, `Yemen (Yemen Arab Republic)` → `Yemen`, `Zambia(Northern Rhodesia)` → `Zambia`).
5. Filled **one** blank cell (`Papua New Guinea`, May 2023) with `0`, mathematically verified because the sum of the remaining 11 months (`41`) exactly equals SLTDA's reported row total (`41`) and May 2023 column total (`83,309`).
6. Converted all sheets from wide format (monthly columns) to tidy long format (`1 row = 1 country-year-month`).
7. Verified that every row sum, monthly total, and annual total matches the official SLTDA Excel files with zero discrepancy.

## 5. Known Limitations
- **Incomplete 2026:** Data for **December 2026** is not yet included in the source report. Do not treat 2026 annual totals as a full 12-month year.
- **Countries not reported in every year (13 of 200):** Rather than inventing missing counts, only observed country-year records were retained:
  - `Aruba` (2023, 2024)
  - `Congo (Unspecified in 2024)` (2024 only — kept separate because 2024 did not distinguish between Republic of Congo and Democratic Republic of Congo)
  - `Democratic Republic of Congo` (2023, 2025, 2026)
  - `Equatorial Guinea` (2024, 2025, 2026)
  - `Guinea-Bissau` (2024, 2025, 2026)
  - `Micronesia` (2024, 2026)
  - `Netherlands Antilles` (2024)
  - `North Korea` (2025)
  - `Republic of Congo` (2025, 2026)
  - `Saint Barthelemy` (2025)
  - `Sao Tome and Principe` (2025, 2026)
  - `Taiwan Province of China` (2023)
  - `Vatican City` (2025, 2026)
- **No external drivers:** The dataset contains only historical arrival counts (no airfare prices, exchange rates, visa policy changes, flight capacity, or global economic indicators).
- **Strong right skewness:** Major markets (e.g., India, UK, Russia, Germany, China) record tens of thousands of arrivals per month, while many smaller nations record `0` to `10` arrivals per month.
- **Limited historical span:** Four years (47 months) captures post-crisis recovery (2023–2026) but does not include pre-COVID (2018–2019) baselines.

## 6. Intended Use & Citation
Created for academic machine learning and time-series forecasting coursework (**CM4371 – Machine Learning & Pattern Recognition**). When citing the underlying statistics, please credit the **Sri Lanka Tourism Development Authority (SLTDA)**: https://sltda.gov.lk/index.php/en/tourist-arrivals-from-all-countries
