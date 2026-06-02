# 🌾 Kanniyakumari Rice Yield Prediction System
### A Data-Driven Crop Yield Forecasting Model for Precision Agriculture

**Project by:** Jaya Prakash J · Satheesh B · Sudhan V · Albi Smith P T  
**District:** Kanniyakumari, Tamil Nadu, India (8°N Latitude Zone)

---

## 📁 Project Structure

```
crop_yield_project/
│
├── app.py                          ← Flask web server (main entry point)
├── train_models.py                 ← ML training script
├── requirements.txt                ← Python dependencies
│
├── data/
│   ├── generate_dataset.py         ← Kanniyakumari dataset generator
│   └── kanniyakumari_rice_yield.csv ← Generated dataset (2000 records)
│
├── models/                         ← Auto-created after training
│   ├── best_model.pkl              ← Saved best ML model
│   ├── scaler.pkl                  ← Feature scaler
│   ├── encoders.pkl                ← Label encoders
│   └── metadata.json               ← Model info & scores
│
├── templates/
│   └── index.html                  ← Full farmer portal + admin dashboard
│
└── kk_yield.db                     ← SQLite database (auto-created)
```

---

## 🚀 HOW TO RUN — Step by Step

### Step 1: Install Python (if not already installed)
Download from https://python.org — version **3.9 or higher** recommended.

### Step 2: Install required packages

Open **Terminal / Command Prompt** in the project folder and run:

```bash
pip install flask flask-cors scikit-learn pandas numpy joblib
```

> **Optional (for XGBoost model):**
> ```bash
> pip install xgboost
> ```

### Step 3: Generate the Kanniyakumari Dataset

```bash
python data/generate_dataset.py
```

You should see:
```
✅ Dataset generated: 2000 records → data/kanniyakumari_rice_yield.csv
Yield range: ~1168 – 8160 kg/ha
Mean yield: 4242 kg/ha
```

### Step 4: Train the ML Models

```bash
python train_models.py
```

You should see all 8 models being trained and compared:
```
Model                           R²       RMSE        MAE     MAPE
======================================================================
Gradient Boosting           0.8565      444.5      356.1    9.07%   ← Best
Random Forest               0.6889      654.4      523.2   13.54%
...
🏆 Best Model: Gradient Boosting (R² = 0.8565)
```

### Step 5: Run the Flask App

```bash
python app.py
```

You should see:
```
🌾 Kanniyakumari Rice Yield Prediction Server
   URL: http://127.0.0.1:5000
   Admin login:  0000000000 / admin@kk
   Farmer demo:  9876543210 / farmer123
```

### Step 6: Open in Browser

Go to: **http://127.0.0.1:5000**

---

## 🔐 Login Credentials

| Role     | Mobile     | Password   |
|----------|-----------|------------|
| 👨‍🌾 Farmer | 9876543210 | farmer123  |
| ⚙️ Admin  | 0000000000 | admin@kk   |

> Farmers can also **self-register** via the "New Registration" tab.

---

## 🤖 Machine Learning Models

All 8 models trained and compared using the KK dataset:

| Model               | R²     | RMSE   | MAE    | MAPE   |
|--------------------|--------|--------|--------|--------|
| **Gradient Boosting** 🏆 | **0.8565** | **444.5** | **356.1** | **9.07%** |
| Random Forest       | 0.6889 | 654.4  | 523.2  | 13.54% |
| Bagging             | 0.6851 | 658.5  | 524.5  | 13.58% |
| Lasso Regression    | 0.5297 | 804.7  | 650.0  | 17.38% |
| Ridge Regression    | 0.5282 | 806.0  | 651.7  | 17.43% |
| Linear Regression   | 0.5264 | 807.5  | 653.3  | 17.48% |
| Decision Tree       | 0.5209 | 812.2  | 640.2  | 16.26% |
| KNN                 | 0.4467 | 872.8  | 708.9  | 19.18% |

**Techniques used (as per architecture document):**
- Feature engineering: temperature², rainfall×temperature interaction, NPK total
- StandardScaler normalization
- Train-Test Split (80/20)
- 5-Fold Cross Validation
- IQR outlier removal
- Model persistence with Joblib

---

## 🌾 Kanniyakumari District Dataset

**2000 records | 1995–2024 | 19 features**

### Input Features:
| Feature | Description |
|---------|-------------|
| `year` | Cultivation year (1995–2024) |
| `season` | Kuruvai / Samba / Navarai |
| `variety` | ADT36, ADT43, ADT45, ADT53, TRY1, TRY2, TRY3, CO51, CO54, ASD16, Ponni, Kuruvikar |
| `soil_type` | Clay Loam, Sandy Loam, Red Laterite, Alluvial, Black Cotton, Saline/Coastal |
| `rainfall_mm` | Seasonal rainfall in mm |
| `temperature_c` | Average temperature °C |
| `nitrogen_kg_ha` | N applied (kg/ha) |
| `phosphorus_kg_ha` | P applied (kg/ha) |
| `potassium_kg_ha` | K applied (kg/ha) |
| `pesticide_kg_ha` | Pesticide applied (kg/ha) |
| `organic_matter_pct` | Soil organic matter % |
| `pest_pressure` | Pest pressure score (0–10) |
| `irrigation_method` | Flood, Drip, Canal, Sprinkler, Rainfed |
| `transplant_method` | Manual, SRI, Mechanical, Direct Seeding |
| `prev_crop` | Fallow, Rice, Pulses, Vegetables, Sugarcane |
| `area_ha` | Field area in hectares |
| `crop_age_days` | Days from transplanting to harvest |

**Target:** `yield_kg_ha` — rice yield in kg per hectare

### KK District Calibration:
- Saline coastal soil yield reduction (0.72×)
- Alluvial delta soil boost (1.10×)
- NE monsoon rainfall patterns (Samba optimal: 350–600 mm)
- Red laterite soils common in KK hills (0.88×)
- SRI method improvement (1.12×)

---

## 🌟 Features

### Farmer Portal
- ✅ Secure login / self-registration
- ✅ 3 rice seasons with recommended varieties
- ✅ 12+ input factors with range sliders and dropdowns
- ✅ ML prediction: yield per ha, total production, bag count (65 kg bags)
- ✅ Visual gauge bar with Excellent/Good/Average/Below Avg/Poor rating
- ✅ Factor analysis showing impact of each input
- ✅ Personalized field improvement tips
- ✅ Prediction history (all your past predictions)

### Admin Dashboard
- ✅ View, search, add and remove farmers
- ✅ View all predictions across all farmers
- ✅ ML model comparison with R², RMSE, MAE, MAPE scores
- ✅ Statistics: farmer count, total predictions, avg yield, villages covered

---

## 🗄️ Database

SQLite database (`kk_yield.db`) is auto-created on first run.

**Tables:**
- `users` — farmer registrations, admin account
- `predictions` — all prediction records with full input parameters

---

## ⚠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: flask` | Run `pip install flask flask-cors` |
| `ModuleNotFoundError: sklearn` | Run `pip install scikit-learn` |
| `FileNotFoundError: best_model.pkl` | Run `python train_models.py` first |
| `FileNotFoundError: kanniyakumari_rice_yield.csv` | Run `python data/generate_dataset.py` first |
| Port 5000 already in use | Edit `app.py` last line: change `port=5000` to `port=5001` |
| Can't connect on Mac | Try `http://localhost:5000` instead of `127.0.0.1:5000` |

---

## 🔧 Customization

**Change admin password:** Edit `app.py` line in `init_db()`:
```python
("Admin", "KK", "0000000000", hash_pw("your_new_password"), "Nagercoil", "admin")
```

**Run on a different port:**
```python
app.run(debug=True, port=8080)
```

**Deploy to production (disable debug):**
```python
app.run(debug=False, host='0.0.0.0', port=5000)
```

---

## 📚 References

1. Patil, P.R. & Joshi, R.C., "Crop Yield Prediction Using Machine Learning Techniques," IJERT, 2018
2. Chandrasekaran, M. & Deepa, R., "Random Forest Based Crop Yield Prediction," IJARCS, 2019
3. Dahikar, S.S. & Rode, S.V., "Agricultural Crop Yield Prediction Using ANN," IJIREEICE, 2014
4. Liakos, K.G. et al., "Machine Learning in Agriculture: A Review," Sensors, 2018
5. TNAU Agro-climatic Zone 10 recommendations, Tamil Nadu Agricultural University
6. KK District Agriculture Department historical yield records
7. IMD Nagercoil meteorological station data

---

*For official agricultural advice, consult your local Agricultural Officer (AO) or Krishi Vigyan Kendra (KVK), Kanniyakumari.*
