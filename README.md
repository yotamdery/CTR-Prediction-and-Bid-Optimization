# Arpeely Data Science Home Assignment
**Author:** Yotam Dery  
**Position:** Data Scientist — Arpeely  
**Date:** August 2025  

---

## Task 1 — Dataset Characteristics

### Overview
The dataset contains **ad impression and bidding logs** for a single day (**Feb 1, 2021**), with each row representing an ad request or served impression.

### Included Features
- **Time-based:**  
  - `time` — timestamp of the impression/request  
  - `hour` — derived hour of day  
- **Bidding:**  
  - `bid` — our bid price  
  - `feedback_bid` — market price-to-beat  
  - `bidded`, `won_bid` — bidding outcome flags  
- **Performance:**  
  - `conversion` — click indicator  
  - `viewability` — % of ad in view  
- **User/Session Context:**  
  - `device_type` — device category (e.g., HIGHEND_PHONE)  
  - `city` — geographic location (used instead of `country` due to single unique value)  
  - `session_depth` — depth in the browsing session  
  - `cookie_age_seconds` — age of the user’s cookie  
- **Placement:**  
  - `url` — page/site identifier  
  - `ad_slot` — ad placement position  

### Key Observations from EDA
- **Traffic pattern:** Volume dips early morning (~06:00–09:00 UTC), peaks late afternoon (~17:00 UTC).  
- **Bids:** Both `bid` and `feedback_bid` are heavily right-skewed, with most bids at low values.  
- **CTR variability:** CTR varies significantly by hour, device type, viewability, and placement.  
- **Placement concentration:** A few URLs/ad slots dominate impressions, but high CTR often occurs in lower-volume segments.  
- **Win rate dynamics:**  
  - Very low bids (<0.5 CPM) can achieve high win rates (≥50%).  
  - Win rate drops sharply in the competitive range (~0.5–5 CPM).  
  - Extremely high bids (>25 CPM) can exceed the target win rate but at high cost.  

---

## Task 2
Our goal was to identify the most promising pre-bid features for predicting CTR at the impression level. Starting from the EDA insights in Task 1, we engineered additional contextual variables (e.g., cyclical time encodings, combined placement key) and trained an XGBoost model with native categorical support. We evaluated the model on a held-out validation set using probability-focused metrics (LogLoss, AUC-PR, Brier score), ensuring the results reflected probability calibration and ranking quality rather than simple classification accuracy. Feature importance analysis revealed that placement context (ad_slot, placement, url), publisher properties, geographic signals (city), and device attributes (device_model, device_brand, device_type) dominate CTR prediction, supported by user/session state (viewability, session_depth, cookie_age_seconds) and temporal patterns (hour, hour_sin, hour_cos). The final feature set, validated with LogLoss = 0.2808 and AUC-PR = 0.2512, provides a strong, well-calibrated foundation for CTR modeling and aligns closely with the patterns observed in Task 1’s exploratory analysis.

---

## Task 3
**Step 1 — Prepare data:**  
Filter to auctions we bid on with valid `feedback_bid` and binary `won_bid`.  
Build `placement = url|ad_slot` and keep only needed columns.  
Optional `summarize_bid_data` reports counts, win-rate, and price stats.

**Step 2 — Compute target bids:**  
For each placement with ≥ `min_auctions`:
1. Sort by `feedback_bid` (ascending)  
2. Compute empirical CDF (`cum_winrate`)  
3. Pick smallest price where `cum_winrate ≥ target_winrate`  
4. Store `target_bid_cpm`, `winrate_at_target`, and `auctions`

**Output:** Table of placements with their target bid, historical win-rate at that bid, and sample size — ready for use in bidding logic.


---

## 📦 Setup Instructions
```bash
## Steps to correctly install the dependent libraries on local machine
python3.12 -m venv .venv ( The python version used for this project)

source .venv/bin/activate

pip install --upgrade pip

pip install -r requirements.txt

For convenience (not mandatory) - create .vscode/settings.json with the following: 
{ "python.terminal.activateEnvironment": true, 
"python.defaultInterpreterPath": ".venv/bin/python3" }