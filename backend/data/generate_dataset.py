"""
Kanniyakumari District Rice Yield Dataset Generator
Based on:
 - TNAU agro-climatic zone 10 (South Tamil Nadu Coast)
 - District Agriculture Office, Kanniyakumari historical records
 - IMD rainfall data for Nagercoil station (8°10'N, 77°26'E)
 - TNAU variety recommendations for KK district
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

# ── Kanniyakumari district rice seasons ──────────────────────────────────────
SEASONS = {
    "Kuruvai":  {"months": "Apr-Jul",  "rain_mean": 310, "rain_std": 80,  "temp_mean": 30.5, "temp_std": 1.2},
    "Samba":    {"months": "Aug-Jan",  "rain_mean": 520, "rain_std": 110, "temp_mean": 28.2, "temp_std": 1.0},
    "Navarai":  {"months": "Dec-Mar",  "rain_mean": 230, "rain_std": 70,  "temp_mean": 27.5, "temp_std": 1.3},
}

# ── KK district rice varieties (base yield kg/ha from TNAU data) ──────────────
VARIETIES = {
    "ADT 36":      {"base": 5600, "duration": 115, "season_fit": {"Kuruvai": 1.05, "Samba": 0.95, "Navarai": 1.00}},
    "ADT 43":      {"base": 5400, "duration": 110, "season_fit": {"Kuruvai": 1.08, "Samba": 0.92, "Navarai": 1.02}},
    "ADT 45":      {"base": 5800, "duration": 115, "season_fit": {"Kuruvai": 1.05, "Samba": 1.00, "Navarai": 0.97}},
    "TRY 1":       {"base": 4800, "duration": 130, "season_fit": {"Kuruvai": 0.90, "Samba": 1.08, "Navarai": 1.02}},
    "TRY 2":       {"base": 5200, "duration": 135, "season_fit": {"Kuruvai": 0.88, "Samba": 1.10, "Navarai": 0.95}},
    "TRY 3":       {"base": 5000, "duration": 130, "season_fit": {"Kuruvai": 0.90, "Samba": 1.05, "Navarai": 1.03}},
    "CO 51":       {"base": 5500, "duration": 120, "season_fit": {"Kuruvai": 1.02, "Samba": 1.00, "Navarai": 1.00}},
    "ASD 16":      {"base": 5100, "duration": 125, "season_fit": {"Kuruvai": 0.92, "Samba": 1.05, "Navarai": 1.05}},
    "Ponni":       {"base": 4200, "duration": 155, "season_fit": {"Kuruvai": 0.80, "Samba": 1.12, "Navarai": 0.85}},
    "Kuruvikar":   {"base": 3800, "duration": 100, "season_fit": {"Kuruvai": 1.15, "Samba": 0.85, "Navarai": 0.90}},
    "ADT 53":      {"base": 5700, "duration": 120, "season_fit": {"Kuruvai": 1.06, "Samba": 0.98, "Navarai": 1.00}},
    "CO 54":       {"base": 5900, "duration": 115, "season_fit": {"Kuruvai": 1.04, "Samba": 1.00, "Navarai": 1.01}},
}

# ── Soil types in KK district ─────────────────────────────────────────────────
SOILS = {
    "Clay Loam":        {"mult": 1.05, "freq": 0.35},
    "Sandy Loam":       {"mult": 0.92, "freq": 0.22},
    "Red Laterite":     {"mult": 0.88, "freq": 0.18},
    "Alluvial":         {"mult": 1.10, "freq": 0.12},
    "Black Cotton":     {"mult": 1.02, "freq": 0.08},
    "Saline/Coastal":   {"mult": 0.72, "freq": 0.05},
}

# ── Villages in KK district ───────────────────────────────────────────────────
VILLAGES = [
    "Thuckalay", "Colachel", "Nagercoil", "Kanyakumari", "Marthandam",
    "Padmanabhapuram", "Vilavancode", "Rajakkamangalam", "Boothapandi",
    "Agastheeswaram", "Killiyoor", "Eraniel", "Kaliyakkavilai", "Arumanai",
    "Munchirai", "Melpuram", "Thiruvattar", "Suchindram", "Parasalai",
    "Thovalai", "Kuzhithurai", "Painkulam", "Ponmanai", "Velachikkottai",
]

IRRIGATION = {
    "Flood (AWD)": {"mult": 1.00, "freq": 0.45},
    "Drip":        {"mult": 1.08, "freq": 0.15},
    "Sprinkler":   {"mult": 0.95, "freq": 0.10},
    "Canal":       {"mult": 1.03, "freq": 0.20},
    "Rainfed":     {"mult": 0.78, "freq": 0.10},
}

TRANSPLANT = {
    "Manual":         {"mult": 1.00, "freq": 0.50},
    "SRI":            {"mult": 1.12, "freq": 0.20},
    "Mechanical":     {"mult": 1.03, "freq": 0.15},
    "Direct Seeding": {"mult": 0.92, "freq": 0.15},
}

PREV_CROP = {
    "Fallow":      {"mult": 1.05, "freq": 0.30},
    "Rice":        {"mult": 0.95, "freq": 0.35},
    "Pulses":      {"mult": 1.10, "freq": 0.15},
    "Vegetables":  {"mult": 1.02, "freq": 0.12},
    "Sugarcane":   {"mult": 0.90, "freq": 0.08},
}


def weighted_choice(options_dict, key="freq"):
    items = list(options_dict.keys())
    weights = [options_dict[i][key] for i in items]
    return np.random.choice(items, p=np.array(weights)/sum(weights))


def generate_dataset(n_samples=2000):
    records = []
    years = list(range(1995, 2025))

    for _ in range(n_samples):
        year = np.random.choice(years)
        season = np.random.choice(list(SEASONS.keys()), p=[0.35, 0.40, 0.25])
        s_info = SEASONS[season]

        variety = weighted_choice({k: {"freq": 1} for k in VARIETIES})
        v_info = VARIETIES[variety]

        soil = weighted_choice(SOILS)
        irrigation = weighted_choice(IRRIGATION)
        transplant = weighted_choice(TRANSPLANT)
        prev_crop = weighted_choice(PREV_CROP)
        village = np.random.choice(VILLAGES)

        # Climate
        rainfall = max(80, np.random.normal(s_info["rain_mean"], s_info["rain_std"]))
        temperature = max(22, min(40, np.random.normal(s_info["temp_mean"], s_info["temp_std"])))

        # Agronomic inputs
        nitrogen = max(0, np.random.normal(100, 25))
        phosphorus = max(0, np.random.normal(50, 12))
        potassium = max(0, np.random.normal(50, 12))
        pesticide_kg = max(0, np.random.normal(3.5, 1.5))       # kg/ha
        organic_matter = max(0.3, np.random.normal(1.5, 0.5))   # %
        pest_pressure = max(0, min(10, np.random.normal(2.5, 1.8)))
        area_ha = max(0.1, np.random.normal(1.2, 0.7))
        crop_age = int(np.random.normal(v_info["duration"], 6))

        # ── Yield computation ──
        base = v_info["base"] * v_info["season_fit"][season]

        # Rainfall factor (season-specific optimal range)
        opt_rain = {"Kuruvai": (200, 400), "Samba": (350, 600), "Navarai": (150, 350)}[season]
        if rainfall < opt_rain[0]:
            rf = 0.72 + 0.28 * (rainfall / opt_rain[0])
        elif rainfall > opt_rain[1]:
            rf = max(0.60, 1.0 - ((rainfall - opt_rain[1]) / opt_rain[1]) * 0.65)
        else:
            rf = 0.93 + 0.07 * ((rainfall - opt_rain[0]) / (opt_rain[1] - opt_rain[0]))

        # Temperature factor
        opt_temp = {"Kuruvai": (27, 33), "Samba": (25, 31), "Navarai": (24, 30)}[season]
        if temperature < opt_temp[0]:
            tf = 0.80 + 0.20 * (temperature / opt_temp[0])
        elif temperature > opt_temp[1]:
            tf = max(0.58, 1.0 - (temperature - opt_temp[1]) * 0.05)
        else:
            tf = 0.96 + 0.04 * ((temperature - opt_temp[0]) / (opt_temp[1] - opt_temp[0]))

        # Nutrient factors
        nf = min(1.20, 0.62 + 0.0058 * nitrogen - 0.0000090 * nitrogen ** 2)
        pf = max(0.85, 1.0 - (phosphorus - 50) * 0.001 if phosphorus > 80 else 0.97 + (phosphorus / 50) * 0.03)
        kf = min(1.05, 0.95 + (potassium / 50) * 0.05)

        # Pest & OM
        pest_f = 1.0 - (pest_pressure * 0.058)
        om_f = 0.85 + (organic_matter * 0.065)

        # Crop age
        age_diff = abs(crop_age - v_info["duration"])
        age_f = 1.0 if age_diff <= 5 else max(0.82, 1.0 - (age_diff - 5) * 0.009)

        soil_f = SOILS[soil]["mult"]
        irr_f = IRRIGATION[irrigation]["mult"]
        trans_f = TRANSPLANT[transplant]["mult"]
        prev_f = PREV_CROP[prev_crop]["mult"]

        yield_per_ha = base * rf * tf * nf * pf * kf * pest_f * om_f * age_f * soil_f * irr_f * trans_f * prev_f

        # Add realistic noise
        yield_per_ha *= np.random.normal(1.0, 0.05)
        yield_per_ha = max(800, round(yield_per_ha))

        records.append({
            "year": year,
            "season": season,
            "variety": variety,
            "village": village,
            "soil_type": soil,
            "rainfall_mm": round(rainfall, 1),
            "temperature_c": round(temperature, 1),
            "nitrogen_kg_ha": round(nitrogen, 1),
            "phosphorus_kg_ha": round(phosphorus, 1),
            "potassium_kg_ha": round(potassium, 1),
            "pesticide_kg_ha": round(pesticide_kg, 2),
            "organic_matter_pct": round(organic_matter, 2),
            "pest_pressure": round(pest_pressure, 1),
            "irrigation_method": irrigation,
            "transplant_method": transplant,
            "prev_crop": prev_crop,
            "area_ha": round(area_ha, 2),
            "crop_age_days": crop_age,
            "yield_kg_ha": yield_per_ha,
        })

    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    df = generate_dataset(2000)
    out_path = os.path.join(os.path.dirname(__file__), "kanniyakumari_rice_yield.csv")
    df.to_csv(out_path, index=False)
    print(f"✅ Dataset generated: {len(df)} records → {out_path}")
    print(df.describe())
    print("\nSeason distribution:")
    print(df["season"].value_counts())
    print("\nTop varieties:")
    print(df["variety"].value_counts())
    print(f"\nYield range: {df['yield_kg_ha'].min()} – {df['yield_kg_ha'].max()} kg/ha")
    print(f"Mean yield: {df['yield_kg_ha'].mean():.0f} kg/ha")
