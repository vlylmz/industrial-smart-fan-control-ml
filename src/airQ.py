import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ====================================================
# 1) VERİYİ YÜKLE
# ====================================================
df = pd.read_csv("AirQualityUCI.csv", sep=";", decimal=",")

# Gereksiz son iki kolon
df = df.drop(columns=["Unnamed: 15", "Unnamed: 16"])

# -200 değerleri NaN demek (sensör hatası)
df = df.replace(-200, np.nan)

# Çok eksik olan NMHC(GT)'yi komple at
df = df.drop(columns=["NMHC(GT)"])

# Tüm NaN içeren satırları at
df_clean = df.dropna().reset_index(drop=True)

print("NaN temizlendikten sonra boyut:", df_clean.shape)

# ====================================================
# 2) AYKIRI DEĞER (OUTLIER) İŞLEME
# ====================================================
# Basit IQR tabanlı clipping (tüm sayısal kolonlar için)
num_cols = df_clean.select_dtypes(include=["int64", "float64"]).columns

for col in num_cols:
    q1 = df_clean[col].quantile(0.25)
    q3 = df_clean[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    # Aşırı uçları alt/üst banda kırpıyoruz (satırı atmıyoruz)
    df_clean[col] = df_clean[col].clip(lower, upper)

print("Outlier clipping sonrası örnek istatistikler:")
print(df_clean[num_cols].describe().T.head())

# ====================================================
# 3) HAVA KALİTESİ SKORU VE SINIFI (AQ_Score, AQ_Class)
# ====================================================
pollutants = ["CO(GT)", "NOx(GT)", "NO2(GT)", "C6H6(GT)"]

# Min–max normalizasyonu (0–1 arası)
for col in pollutants:
    col_min = df_clean[col].min()
    col_max = df_clean[col].max()
    df_clean[col + "_norm"] = (df_clean[col] - col_min) / (col_max - col_min)

# Ağırlıklar (isteğe göre değiştirilebilir)
w = {
    "CO(GT)_norm":   0.3,
    "NOx(GT)_norm":  0.25,
    "NO2(GT)_norm":  0.25,
    "C6H6(GT)_norm": 0.2
}

df_clean["AQ_Score"] = (
    df_clean["CO(GT)_norm"]  * w["CO(GT)_norm"]   +
    df_clean["NOx(GT)_norm"] * w["NOx(GT)_norm"]  +
    df_clean["NO2(GT)_norm"] * w["NO2(GT)_norm"]  +
    df_clean["C6H6(GT)_norm"]* w["C6H6(GT)_norm"]
)

def aq_class(score):
    if score >= 0.7:
        return "kotu"   # hava çok kirli
    elif score >= 0.4:
        return "orta"   # orta seviye
    else:
        return "iyi"    # temiz

df_clean["AQ_Class"] = df_clean["AQ_Score"].apply(aq_class)

print("\nHava kalitesi sınıf dağılımı:")
print(df_clean["AQ_Class"].value_counts())

# ====================================================
# 4) FAN SEVİYESİ LABEL'I (Fan_Level) ÜRET
# ====================================================
# 0 = kapalı, 1 = düşük, 2 = yüksek (tamamen örnek kural)
def fan_level(aq):
    if aq == "kotu":
        return 2
    elif aq == "orta":
        return 1
    else:
        return 0

df_clean["Fan_Level"] = df_clean["AQ_Class"].apply(fan_level)

print("\nFan_Level dağılımı:")
print(df_clean["Fan_Level"].value_counts())

# ====================================================
# 5) KONTROL MODELİ İÇİN FEATURE VE TARGET
# ====================================================
# Gerçek hayatta kullanmak isteyeceğin sensör ve ortam kolonları:
feature_cols_ctrl = [
    "PT08.S1(CO)",
    "PT08.S2(NMHC)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH"
]

X = df_clean[feature_cols_ctrl].values
y = df_clean["Fan_Level"].values

print("\nX shape:", X.shape, " y shape:", y.shape)

# ====================================================
# 6) TRAIN / TEST AYIR VE RANDOM FOREST CLASSIFIER EĞİT
# ====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y   # sınıf dengesi için
)

clf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print("\n=== Sınıflandırma Raporu (Fan_Level) ===")
print(classification_report(y_test, y_pred))

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

# ====================================================
# 7) ÖZELLİK ÖNEMLERİ
# ====================================================
importances = clf.feature_importances_
fi_df = pd.DataFrame({
    "feature": feature_cols_ctrl,
    "importance": importances
}).sort_values("importance", ascending=False).reset_index(drop=True)

print("\nFeature importance (hangi sensör daha etkili?):")
print(fi_df)
