import pandas as pd
import numpy as np

# 1) VERİYİ YÜKLE
df = pd.read_csv("AirQualityUCI.csv", sep=";", decimal=",")

# 2) SON 2 GEREKSİZ KOLONU AT (tamamen NaN)
df = df.drop(columns=["Unnamed: 15", "Unnamed: 16"])

# 3) İLK GÖRÜNÜŞ
print(df.shape)
print(df.columns)

print("\nİlk 5 satır:")
print(df.head())

# 4) VERİ TİPLERİNE BAK
print("Veri tipleri:\n", df.dtypes)

# 5) -200 DEĞERLERİNİ KONTROL ET
print("\nHer kolondaki -200 sayısı:")
neg_200_counts = (df == -200).sum()
print(neg_200_counts)

# 6) -200 DEĞERLERİNİ NaN YAP
df = df.replace(-200, np.nan)

# 7) NaN SAYILARINI KONTROL ET
print("\nHer kolondaki NaN sayısı:")
print(df.isna().sum())

# 8) AŞIRI EKSİK KOLONU AT (NMHC(GT))
df = df.drop(columns=["NMHC(GT)"])

print("NMHC(GT) silindikten sonra NaN sayıları:")
print(df.isna().sum())

# 9) TÜM NaN İÇEREN SATIRLARI SİL
df_clean = df.dropna().reset_index(drop=True)

print("\nTemiz veri boyutu:", df_clean.shape)
print("\nİlk 5 satır (temiz):")
print(df_clean.head())

from sklearn.model_selection import train_test_split

# 10) HEDEF (y) VE ÖZELLİKLERİ (X) AYIR
target_col = "CO(GT)"

# Date ve Time kullanılmayacak, geri kalanlar feature
feature_cols = [col for col in df_clean.columns 
                if col not in ["Date", "Time", target_col]]

X = df_clean[feature_cols].values
y = df_clean[target_col].values

print("Feature kolonları:", feature_cols)
print("X shape:", X.shape)
print("y shape:", y.shape)

# 11) TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42
)

print("\nTrain X:", X_train.shape, " Test X:", X_test.shape)
print("Train y:", y_train.shape, " Test y:", y_test.shape)


from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# 12) LİNEER REGRESYON MODELİNİ OLUŞTUR VE EĞİT
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

# 13) TEST SETİNDE TAHMİN
y_pred_lr = lin_reg.predict(X_test)

# 14) METRİKLERİ HESAPLA
mae_lr = mean_absolute_error(y_test, y_pred_lr)
mse_lr = mean_squared_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mse_lr)
r2_lr = r2_score(y_test, y_pred_lr)

print("=== Linear Regression Sonuçları ===")
print(f"MAE  : {mae_lr:.4f}")
print(f"MSE  : {mse_lr:.4f}")
print(f"RMSE : {rmse_lr:.4f}")
print(f"R^2  : {r2_lr:.4f}")

from sklearn.ensemble import RandomForestRegressor

# 15) RANDOM FOREST MODELİNİ OLUŞTUR VE EĞİT
rf_reg = RandomForestRegressor(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)
rf_reg.fit(X_train, y_train)

# 16) TEST SETİNDE TAHMİN
y_pred_rf = rf_reg.predict(X_test)

# 17) METRİKLERİ HESAPLA
mae_rf = mean_absolute_error(y_test, y_pred_rf)
mse_rf = mean_squared_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mse_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print("=== Random Forest Sonuçları ===")
print(f"MAE  : {mae_rf:.4f}")
print(f"MSE  : {mse_rf:.4f}")
print(f"RMSE : {rmse_rf:.4f}")
print(f"R^2  : {r2_rf:.4f}")

# 18) KISA KARŞILAŞTIRMA
print("\n=== Karşılaştırma (Test Seti) ===")
print(f"LinearRegression - MAE: {mae_lr:.4f}, R^2: {r2_lr:.4f}")
print(f"RandomForest      - MAE: {mae_rf:.4f}, R^2: {r2_rf:.4f}")



import pandas as pd

# 19) MODELLERİN PERFORMANS ÖZET TABLOSU
sonuclar_df = pd.DataFrame({
    "Model": ["LinearRegression", "RandomForest"],
    "MAE":  [mae_lr, mae_rf],
    "MSE":  [mse_lr, mse_rf],
    "RMSE": [rmse_lr, rmse_rf],
    "R2":   [r2_lr, r2_rf]
})

print(sonuclar_df)
# 20) FEATURE IMPORTANCE (RandomForest)
import numpy as np

importances = rf_reg.feature_importances_
fi_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": importances
}).sort_values("importance", ascending=False).reset_index(drop=True)

print(fi_df)





from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# 21) EN ÖNEMLİ 5 ÖZELLİĞİ SEÇ
top_k = 5
top_features = fi_df["feature"].head(top_k).tolist()
print("Top", top_k, "özellik:", top_features)

# 22) YENİ X OLUŞTUR (SADECE EN ÖNEMLİ ÖZELLİKLER)
X_top = df_clean[top_features].values
y_top = df_clean["CO(GT)"].values

# 23) TRAIN-TEST SPLIT (AYNI ORAN, AYNI RANDOM_STATE)
X_train_top, X_test_top, y_train_top, y_test_top = train_test_split(
    X_top, y_top,
    test_size=0.2,
    random_state=42
)

print("X_top shape:", X_top.shape)
print("Train X_top:", X_train_top.shape, " Test X_top:", X_test_top.shape)

# 24) LİNEER REGRESYON (TOP FEATURE’LAR)
lin_top = LinearRegression()
lin_top.fit(X_train_top, y_train_top)
y_pred_lin_top = lin_top.predict(X_test_top)

mae_lin_top = mean_absolute_error(y_test_top, y_pred_lin_top)
mse_lin_top = mean_squared_error(y_test_top, y_pred_lin_top)
rmse_lin_top = np.sqrt(mse_lin_top)
r2_lin_top = r2_score(y_test_top, y_pred_lin_top)

print("\n=== Linear (Top 5 Feature) ===")
print(f"MAE  : {mae_lin_top:.4f}")
print(f"MSE  : {mse_lin_top:.4f}")
print(f"RMSE : {rmse_lin_top:.4f}")
print(f"R^2  : {r2_lin_top:.4f}")

# 25) RANDOM FOREST (TOP FEATURE’LAR)
rf_top = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
rf_top.fit(X_train_top, y_train_top)
y_pred_rf_top = rf_top.predict(X_test_top)

mae_rf_top = mean_absolute_error(y_test_top, y_pred_rf_top)
mse_rf_top = mean_squared_error(y_test_top, y_pred_rf_top)
rmse_rf_top = np.sqrt(mse_rf_top)
r2_rf_top = r2_score(y_test_top, y_pred_rf_top)

print("\n=== RandomForest (Top 5 Feature) ===")
print(f"MAE  : {mae_rf_top:.4f}")
print(f"MSE  : {mse_rf_top:.4f}")
print(f"RMSE : {rmse_rf_top:.4f}")
print(f"R^2  : {r2_rf_top:.4f}")

# 26) ESKİ MODELLERLE KISA KARŞILAŞTIRMA
print("\n=== Karşılaştırma (Full vs Top5, Test Seti) ===")
print(f"Linear Full  - MAE: {mae_lr:.4f},  R^2: {r2_lr:.4f}")
print(f"Linear Top5  - MAE: {mae_lin_top:.4f}, R^2: {r2_lin_top:.4f}")
print(f"RF Full      - MAE: {mae_rf:.4f},  R^2: {r2_rf:.4f}")
print(f"RF Top5      - MAE: {mae_rf_top:.4f}, R^2: {r2_rf_top:.4f}")




import matplotlib.pyplot as plt
import numpy as np

# 27) EN İYİ MODEL OLARAK FULL RANDOM FOREST'I KULLANIYORUZ
y_true = y_test
y_pred = y_pred_rf

# 28) RESİDUALLERİ HESAPLA
residuals = y_true - y_pred

print("Residual istatistikleri:")
print("Ortalama   :", np.mean(residuals))
print("Std        :", np.std(residuals))
print("Min / Max  :", np.min(residuals), "/", np.max(residuals))

# 29) GERÇEK vs TAHMİN SCATTER
plt.figure(figsize=(6, 6))
plt.scatter(y_true, y_pred, alpha=0.3)
plt.plot([y_true.min(), y_true.max()],
         [y_true.min(), y_true.max()],
         linestyle="--")
plt.xlabel("Gerçek CO(GT)")
plt.ylabel("Tahmin CO(GT)")
plt.title("RandomForest - Gerçek vs Tahmin")
plt.tight_layout()
plt.show()

# 30) RESİDUAL vs TAHMİN SCATTER
plt.figure(figsize=(6, 4))
plt.scatter(y_pred, residuals, alpha=0.3)
plt.axhline(0, linestyle="--")
plt.xlabel("Tahmin CO(GT)")
plt.ylabel("Residual (Gerçek - Tahmin)")
plt.title("RandomForest - Residual Grafiği")
plt.tight_layout()
plt.show()

# 31) RESİDUAL HİSTOGRAMI
plt.figure(figsize=(6, 4))
plt.hist(residuals, bins=40)
plt.xlabel("Residual")
plt.ylabel("Frekans")
plt.title("RandomForest - Residual Dağılımı")
plt.tight_layout()
plt.show()

from sklearn.model_selection import KFold, cross_validate
import numpy as np

# Aynı X, y (full feature set) kullanılıyor
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# 5-fold CV ile LinearRegression
lin_cv = LinearRegression()
scores_lin = cross_validate(
    lin_cv, X, y,
    cv=cv,
    scoring=["neg_mean_absolute_error", "neg_mean_squared_error", "r2"],
    n_jobs=-1
)

# 5-fold CV ile RandomForest
rf_cv = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
scores_rf = cross_validate(
    rf_cv, X, y,
    cv=cv,
    scoring=["neg_mean_absolute_error", "neg_mean_squared_error", "r2"],
    n_jobs=-1
)

def cv_ozet(isim, scores):
    mae = -scores["test_neg_mean_absolute_error"]
    mse = -scores["test_neg_mean_squared_error"]
    r2  = scores["test_r2"]
    print(f"\n=== {isim} - 5-Fold CV Ortalama ===")
    print(f"MAE  : {mae.mean():.4f} ± {mae.std():.4f}")
    print(f"MSE  : {mse.mean():.4f} ± {mse.std():.4f}")
    print(f"RMSE : {np.sqrt(mse).mean():.4f}")
    print(f"R^2  : {r2.mean():.4f} ± {r2.std():.4f}")

cv_ozet("LinearRegression", scores_lin)
cv_ozet("RandomForest", scores_rf)


