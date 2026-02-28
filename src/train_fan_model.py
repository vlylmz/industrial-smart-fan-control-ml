# train_fan_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib   # <- modeli kaydetmek için

# ====================================================
# 1) VERİYİ YÜKLE / TEMİZLE
# ====================================================
df = pd.read_csv("AirQualityUCI.csv", sep=";", decimal=",")

df = df.drop(columns=["Unnamed: 15", "Unnamed: 16"])
df = df.replace(-200, np.nan)
df = df.drop(columns=["NMHC(GT)"])
df_clean = df.dropna().reset_index(drop=True)

# Outlier clipping (IQR)
num_cols = df_clean.select_dtypes(include=["int64", "float64"]).columns
for col in num_cols:
    q1 = df_clean[col].quantile(0.25)
    q3 = df_clean[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df_clean[col] = df_clean[col].clip(lower, upper)

# ====================================================
# 2) HAVA KALİTESİ SKORU + SINIF + FAN_LEVEL
# ====================================================
pollutants = ["CO(GT)", "NOx(GT)", "NO2(GT)", "C6H6(GT)"]

for col in pollutants:
    col_min = df_clean[col].min()
    col_max = df_clean[col].max()
    df_clean[col + "_norm"] = (df_clean[col] - col_min) / (col_max - col_min)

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
        return "kotu"
    elif score >= 0.4:
        return "orta"
    else:
        return "iyi"

df_clean["AQ_Class"] = df_clean["AQ_Score"].apply(aq_class)

def fan_level(aq):
    if aq == "kotu":
        return 2   # yüksek
    elif aq == "orta":
        return 1   # düşük
    else:
        return 0   # kapalı

df_clean["Fan_Level"] = df_clean["AQ_Class"].apply(fan_level)

print("Fan_Level dağılımı:")
print(df_clean["Fan_Level"].value_counts())

# ====================================================
# 3) ÖZELLİKLER VE HEDEF
# ====================================================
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
from sklearn.model_selection import StratifiedKFold, cross_validate

# === 5-Fold Cross-Validation (RandomForest) ===
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

clf_cv = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

scores = cross_validate(
    clf_cv, X, y,
    cv=cv,
    scoring=["accuracy", "f1_macro"],
    n_jobs=-1
)

acc_mean = scores["test_accuracy"].mean()
acc_std = scores["test_accuracy"].std()
f1_mean = scores["test_f1_macro"].mean()
f1_std = scores["test_f1_macro"].std()

print("\n=== 5-Fold Cross-Validation Sonuçları (RandomForest) ===")
print(f"Accuracy : {acc_mean:.4f} ± {acc_std:.4f}")
print(f"F1_macro : {f1_mean:.4f} ± {f1_std:.4f}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ====================================================
# 4) RANDOM FOREST (class_weight ile biraz dengeleme)
# ====================================================
clf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"   # önemli: nadir sınıfları biraz daha ciddiye al
)

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("\n=== Sınıflandırma Raporu (Fan_Level) ===")
print(classification_report(y_test, y_pred))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

# ====================================================
# 5) MODELİ VE KULLANILAN KOLONLARI KAYDET
# ====================================================
joblib.dump(clf, "fan_controller_model.joblib")
joblib.dump(feature_cols_ctrl, "fan_controller_features.joblib")

print("\nModel ve feature listesi kaydedildi:")
print(" - fan_controller_model.joblib")
print(" - fan_controller_features.joblib")

print(df)
print(df_clean)

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import pandas as pd

def deney_esikler(df_base, low_thr, high_thr, feature_cols):
    df = df_base.copy()

    # 1) Yeni eşiklere göre AQ_Class
    def aq_class_custom(score):
        if score >= high_thr:
            return "kotu"
        elif score >= low_thr:
            return "orta"
        else:
            return "iyi"

    df["AQ_Class"] = df["AQ_Score"].apply(aq_class_custom)

    # 2) Yeni Fan_Level
    df["Fan_Level"] = df["AQ_Class"].map({"iyi": 0, "orta": 1, "kotu": 2})

    # 3) X, y
    X = df[feature_cols].values
    y = df["Fan_Level"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    clf_temp = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )
    clf_temp.fit(X_train, y_train)
    y_pred = clf_temp.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")

    # Sınıf dağılımı
    uniq, counts = np.unique(y, return_counts=True)
    dist = dict(zip(uniq, counts))

    return acc, f1_macro, dist


# Denemek istediğin eşik kombinasyonları
low_list = [0.3, 0.4, 0.5]
high_list = [0.6, 0.7, 0.8]

sonuc_kayit = []

for low_thr in low_list:
    for high_thr in high_list:
        if high_thr <= low_thr:
            continue  # anlamsız kombinasyonu atla
        acc, f1_macro, dist = deney_esikler(df_clean, low_thr, high_thr, feature_cols_ctrl)
        sonuc_kayit.append({
            "low_thr": low_thr,
            "high_thr": high_thr,
            "accuracy": acc,
            "f1_macro": f1_macro,
            "n_class_0": dist.get(0, 0),
            "n_class_1": dist.get(1, 0),
            "n_class_2": dist.get(2, 0),
        })

esik_sonuclari_df = pd.DataFrame(sonuc_kayit)
print("\n=== AQ_Score Eşik Analizi Sonuçları ===")
print(esik_sonuclari_df.sort_values("f1_macro", ascending=False))


import matplotlib.pyplot as plt

plt.figure(figsize=(6,4))
plt.hist(df_clean["AQ_Score"], bins=30)
plt.xlabel("AQ_Score")
plt.ylabel("Frekans")
plt.title("Hava Kalitesi Skoru (AQ_Score) Dağılımı")
plt.tight_layout()
plt.show()

plt.figure(figsize=(4,4))
df_clean["Fan_Level"].value_counts().sort_index().plot(kind="bar")
plt.xlabel("Fan_Level (0:kapalı, 1:düşük, 2:yüksek)")
plt.ylabel("Adet")
plt.title("Fan_Level Sınıf Dağılımı")
plt.tight_layout()
plt.show()


importances = clf.feature_importances_
fi_df = pd.DataFrame({
    "feature": feature_cols_ctrl,
    "importance": importances
}).sort_values("importance", ascending=False).reset_index(drop=True)

plt.figure(figsize=(6,4))
plt.bar(fi_df["feature"], fi_df["importance"])
plt.xticks(rotation=45, ha="right")
plt.ylabel("Önem")
plt.title("Özellik Önemleri (RandomForest)")
plt.tight_layout()
plt.show()

print("\nFeature importance tablosu:")
print(fi_df)
