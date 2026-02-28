import joblib
import pandas as pd
import numpy as np
import time
import os
import warnings

# sklearn uyarısını bastır
warnings.filterwarnings(
    "ignore",
    message="X has feature names, but RandomForestClassifier was fitted without feature names",
    category=UserWarning,
)

# Basit renk kodları (terminal destekliyorsa çalışır)
RESET = "\033[0m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
BOLD = "\033[1m"

def load_system():
    """Model ve özellik listesini yükler."""
    if not os.path.exists("fan_controller_model.joblib"):
        print(f"{RED}HATA: Model dosyası bulunamadı! Önce train_fan_model.py'yi çalıştırın.{RESET}")
        return None, None
    
    print(f"{CYAN}{BOLD}Sistem başlatılıyor...{RESET}")
    model = joblib.load("fan_controller_model.joblib")
    features = joblib.load("fan_controller_features.joblib")
    print(f"{GREEN}Model ve özellikler başarıyla yüklendi.{RESET}")
    print("-" * 60)
    return model, features

def get_simulated_sensor_data(feature_cols):
    """
    Gerçek sensör yerine rastgele (ama mantıklı aralıklarda) veri üretir.
    Normalde burası Arduino/Serial porttan veri okuma kısmı olacaktır.
    """
    data = {}
    
    # Bazı döngülerde bilerek yüksek değerler üretelim ki fan devreye girsin:
    if np.random.random() > 0.7: 
        # KİRLİ HAVA SENARYOSU
        base_co = np.random.uniform(1300, 1800) # Yüksek CO
        base_nmhc = np.random.uniform(1200, 1800)
    else:
        # TEMİZ/NORMAL HAVA SENARYOSU
        base_co = np.random.uniform(800, 1200)
        base_nmhc = np.random.uniform(600, 1100)

    for col in feature_cols:
        if "S1(CO)" in col:
            data[col] = base_co
        elif "S2(NMHC)" in col:
            data[col] = base_nmhc
        elif "S3(NOx)" in col:
            data[col] = np.random.uniform(400, 1500)
        elif "S4(NO2)" in col:
            data[col] = np.random.uniform(800, 2000)
        elif "S5(O3)" in col:
            data[col] = np.random.uniform(400, 1800)
        elif "T" in col:
            data[col] = np.random.uniform(15, 35)
        elif "RH" in col:
            data[col] = np.random.uniform(20, 80)
        elif "AH" in col:
            data[col] = np.random.uniform(0.5, 1.5)
        else:
            data[col] = 0.0

    df_single = pd.DataFrame([data], columns=feature_cols)
    return df_single

def pretty_print_status(prediction, confidence, s2_val, fan_status_map):
    """
    Tahmin sonucunu daha okunaklı ve renkli şekilde yazdırır.
    """
    if prediction == 0:
        color = GREEN
        level_text = "SEVİYE 0 - Hava Temiz"
    elif prediction == 1:
        color = YELLOW
        level_text = "SEVİYE 1 - Hava Orta"
    else:
        color = RED
        level_text = "SEVİYE 2 - Hava Kötü!"

    status_text = fan_status_map.get(prediction, "Bilinmiyor")

    print(f"  NMHC Değeri : {color}{s2_val:.2f}{RESET}")
    print(f"  Seviye      : {color}{level_text}{RESET}")
    print(f"  Fan Durumu  : {color}FAN {status_text}{RESET}")
    print(f"  Güven       : {color}%{confidence:.1f}{RESET}")

    # Güven düşükse ekstra bilgi ver
    if confidence < 60:
        print(f"  {YELLOW}Not         : Model bu tahminden emin değil, sensör değerlerini kontrol edin.{RESET}")

    # Kirli hava için ekstra vurgu
    if prediction == 2:
        print(f"  {RED}{BOLD}!!! KRİTİK UYARI: Hava ciddi derecede kirli, fan TAM GÜÇTE çalışıyor! !!!{RESET}")
    elif prediction == 1:
        print(f"  {YELLOW}Uyarı       : Hava kalitesi orta seviyede, ortamı havalandırmanız önerilir.{RESET}")
    else:
        print(f"  {GREEN}Bilgi       : Hava kalitesi iyi, fan kapalı durumda.{RESET}")

def main():
    model, features = load_system()
    if model is None:
        return

    fan_status_map = {
        0: "KAPALI",
        1: "DÜŞÜK HIZ",
        2: "YÜKSEK HIZ"
    }

    try:
        while True:
            input_df = get_simulated_sensor_data(features)
            
            prediction = model.predict(input_df)[0]
            probs = model.predict_proba(input_df)[0]
            confidence = probs[prediction] * 100

            # Başlık satırı
            print(f"\n{BOLD}[SENSÖR OKUNDU] -> {time.strftime('%H:%M:%S')}{RESET}")
            print("-" * 60)

            s2_val = input_df["PT08.S2(NMHC)"].values[0]

            pretty_print_status(prediction, confidence, s2_val, fan_status_map)

            time.sleep(2)

    except KeyboardInterrupt:
        print(f"\n{CYAN}Simülasyon kullanıcı tarafından durduruldu.{RESET}")

if __name__ == "__main__": 
    main()
