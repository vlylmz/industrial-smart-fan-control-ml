import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time

# =======================================================
# Sayfa Ayarları
# =======================================================
st.set_page_config(
    page_title="Akıllı Fan Kontrol Paneli",
    page_icon="💨",
    layout="wide"
)

# =======================================================
# Model & Feature Yükleme
# =======================================================
@st.cache_resource
def load_model():
    try:
        model = joblib.load("fan_controller_model.joblib")
        features = joblib.load("fan_controller_features.joblib")
        return model, features
    except FileNotFoundError:
        return None, None

model, feature_cols = load_model()
if model is None:
    st.error("🚨 Model dosyaları (joblib) bulunamadı! Lütfen önce modeli eğitip kaydedin.")
    st.stop()

# =======================================================
# Başlık
# =======================================================
st.title("🏭 Endüstriyel Akıllı Fan Kontrol Sistemi")
st.markdown("Bu panel, **Random Forest** modeli ile sensör verilerini analiz ederek fan hızını otomatik belirler.")

st.sidebar.header("Kontrol Paneli")
mode = st.sidebar.radio("Çalışma Modu:", ["Otomatik Simülasyon", "Manuel Test"])

# =======================================================
# Session State
# =======================================================
if "history" not in st.session_state:
    st.session_state.history = pd.DataFrame(columns=["Zaman", "NMHC", "Fan Seviyesi"])

# =======================================================
# Yardımcı Fonksiyonlar
# =======================================================
CLASS_LABELS = {0: "KAPALI", 1: "DÜŞÜK HIZ", 2: "YÜKSEK HIZ"}

def show_fan_status(pred: int):
    if pred == 0:
        st.success("✅ Fan Durumu: KAPALI")
        st.caption("Sistem normal çalışma modunda.")
        st.toast("Fan kapalı.", icon="✅")
    elif pred == 1:
        st.warning("⚠️ Fan Durumu: DÜŞÜK HIZ")
        st.caption("Hava kalitesi izlenmeli seviyede.")
        st.toast("Fan düşük hızda.", icon="⚠️")
    else:
        st.error("🚨 Fan Durumu: YÜKSEK HIZ")
        st.caption("Kritik eşik: fan maksimum çalıştırılıyor.")
        st.toast("Fan yüksek hızda!", icon="🚨")

def confidence_text(probs: np.ndarray):
    # probs: [p0, p1, p2]
    top_idx = int(np.argmax(probs))
    top_p = float(probs[top_idx])

    sorted_p = np.sort(probs)
    second_p = float(sorted_p[-2])
    margin = top_p - second_p

    if top_p >= 0.80 and margin >= 0.30:
        level = "Çok Yüksek"
    elif top_p >= 0.65 and margin >= 0.15:
        level = "Yüksek"
    elif top_p >= 0.50:
        level = "Orta"
    else:
        level = "Düşük"

    return top_idx, top_p, margin, level

# -------------------------
# AQ Score (sadece gösterim)
# -------------------------
def compute_aq_score(data: dict) -> float:
    # Ağırlıklar
    w = {"CO": 0.30, "NOx": 0.25, "NO2": 0.25, "C6H6": 0.20}

    def minmax(x, a, b):
        return (x - a) / (b - a) if (b - a) != 0 else 0.0

    # Simülasyonda kullandığımız aralıkların birleşimi
    CO_n   = np.clip(minmax(data["CO(GT)"],   0.2, 10.0), 0, 1)
    NOx_n  = np.clip(minmax(data["NOx(GT)"],  20,  800), 0, 1)
    NO2_n  = np.clip(minmax(data["NO2(GT)"],  10,  350), 0, 1)
    C6H6_n = np.clip(minmax(data["C6H6(GT)"], 0.1, 10.0), 0, 1)

    return float(CO_n*w["CO"] + NOx_n*w["NOx"] + NO2_n*w["NO2"] + C6H6_n*w["C6H6"])

def aq_class(score: float) -> str:
    if score >= 0.7:
        return "KÖTÜ"
    elif score >= 0.4:
        return "ORTA"
    return "İYİ"

# -------------------------
# Manuel Uyarı Sistemi
# -------------------------
MANUAL_RULES = {
    "PT08.S2(NMHC)": {"dir": "up_bad",   "good": (0, 900),    "mid": (900, 1400),   "bad": (1400, 2500),
                      "msg": "NMHC yükseldikçe hava kalitesi kötüleşir."},
    "PT08.S5(O3)":   {"dir": "up_bad",   "good": (0, 850),    "mid": (850, 1400),   "bad": (1400, 2500),
                      "msg": "Ozon yükseldikçe risk artar."},
    "PT08.S1(CO)":   {"dir": "up_bad",   "good": (0, 950),    "mid": (950, 1400),   "bad": (1400, 2500),
                      "msg": "CO yükseldikçe kirlilik artar."},
    "PT08.S4(NO2)":  {"dir": "up_bad",   "good": (0, 950),    "mid": (950, 1400),   "bad": (1400, 2500),
                      "msg": "NO2 yükseldikçe kirlilik artar."},

    # Senin senaryo mantığına göre: kirliyken S3 düşüyordu -> "down_bad"
    "PT08.S3(NOx)":  {"dir": "down_bad", "good": (1100, 2000),"mid": (700, 1100),   "bad": (0, 700),
                      "msg": "Bu sensörde değer düştükçe kirlilik artma eğilimindedir."},

    "T":             {"dir": "up_bad",   "good": (-10, 26),   "mid": (26, 33),      "bad": (33, 50),
                      "msg": "Sıcaklık yükseldikçe koşullar ağırlaşabilir."},
    "RH":            {"dir": "mid_good", "good": (35, 60),    "mid": (25, 35),      "bad": (0, 25),
                      "msg": "Nem çok düşerse ortam ve ölçümler olumsuz etkilenebilir."},
    "AH":            {"dir": "mid_good", "good": (0.7, 1.2),  "mid": (0.5, 0.7),    "bad": (0.0, 0.5),
                      "msg": "Mutlak nem çok düşükse koşullar olumsuzlaşabilir."},
}

def arrow_text(rule):
    if rule["dir"] == "up_bad":
        return "↑ Artarsa kötüleşir"
    if rule["dir"] == "down_bad":
        return "↓ Azalırsa kötüleşir"
    return "Dengede iyi"

def in_rng(x, r):
    return r[0] <= x < r[1] if r[0] <= r[1] else r[1] < x <= r[0]

def level_from_ranges(val, good_rng, mid_rng, bad_rng):
    if in_rng(val, good_rng):
        return "İYİ", 0
    if in_rng(val, mid_rng):
        return "ORTA", 1
    if in_rng(val, bad_rng):
        return "KÖTÜ", 2
    return "ORTA", 1

def compute_manual_risk(input_data: dict):
    scores = []
    summary_rows = []

    for k, rule in MANUAL_RULES.items():
        if k not in input_data:
            continue
        label, sc = level_from_ranges(input_data[k], rule["good"], rule["mid"], rule["bad"])
        scores.append(sc)
        summary_rows.append({"Sensör": k, "Değer": input_data[k], "Durum": label})

    avg = float(np.mean(scores)) if scores else 0.0

    if avg < 0.7:
        overall = ("TEMİZ", "success")
    elif avg < 1.4:
        overall = ("İZLENMELİ", "warning")
    else:
        overall = ("KRİTİK", "error")

    return overall, pd.DataFrame(summary_rows)

# =======================================================
# MOD 1: MANUEL TEST
# =======================================================
if mode == "Manuel Test":
    st.subheader("🛠 Manuel Sensör Testi")
    st.caption("Değerleri değiştirdikçe sensör yönlendirmeleri ve anlık durum değerlendirmesi güncellenir.")

    col1, col2 = st.columns(2)
    input_data = {}

    with col1:
        st.write("#### 🧪 Kimyasal Sensörler")
        input_data["PT08.S2(NMHC)"] = st.slider("PT08.S2 (NMHC)", 0, 2500, 1000)
        st.caption(f"{arrow_text(MANUAL_RULES['PT08.S2(NMHC)'])} — {MANUAL_RULES['PT08.S2(NMHC)']['msg']}")

        input_data["PT08.S5(O3)"] = st.slider("PT08.S5 (O3)", 0, 2500, 1000)
        st.caption(f"{arrow_text(MANUAL_RULES['PT08.S5(O3)'])} — {MANUAL_RULES['PT08.S5(O3)']['msg']}")

        input_data["PT08.S3(NOx)"] = st.slider("PT08.S3 (NOx)", 0, 2000, 800)
        st.caption(f"{arrow_text(MANUAL_RULES['PT08.S3(NOx)'])} — {MANUAL_RULES['PT08.S3(NOx)']['msg']}")

        input_data["PT08.S1(CO)"] = st.slider("PT08.S1 (CO)", 0, 2500, 1000)
        st.caption(f"{arrow_text(MANUAL_RULES['PT08.S1(CO)'])} — {MANUAL_RULES['PT08.S1(CO)']['msg']}")

        input_data["PT08.S4(NO2)"] = st.slider("PT08.S4 (NO2)", 0, 2500, 1000)
        st.caption(f"{arrow_text(MANUAL_RULES['PT08.S4(NO2)'])} — {MANUAL_RULES['PT08.S4(NO2)']['msg']}")

    with col2:
        st.write("#### 🌡 Ortam Sensörleri")
        input_data["T"] = st.slider("Sıcaklık (T)", -10.0, 50.0, 25.0)
        st.caption(f"{arrow_text(MANUAL_RULES['T'])} — {MANUAL_RULES['T']['msg']}")

        input_data["RH"] = st.slider("Bağıl Nem (RH)", 0.0, 100.0, 48.0)
        st.caption(f"Dengeli aralık daha iyi — {MANUAL_RULES['RH']['msg']}")

        input_data["AH"] = st.slider("Mutlak Nem (AH)", 0.0, 2.0, 1.0)
        st.caption(f"Dengeli aralık daha iyi — {MANUAL_RULES['AH']['msg']}")

    # Anlık Genel Durum
    (overall_status, overall_kind), summary_df = compute_manual_risk(input_data)

    st.divider()
    if overall_kind == "success":
        st.success(f"Genel Durum: {overall_status}")
    elif overall_kind == "warning":
        st.warning(f"Genel Durum: {overall_status}")
    else:
        st.error(f"Genel Durum: {overall_status}")

    with st.expander("Sensör Durum Özeti (İyi / Orta / Kötü)", expanded=False):
        st.dataframe(summary_df, use_container_width=True)

    if st.button("Analiz Et ve Fanı Ayarla", type="primary"):
        try:
            df_input = pd.DataFrame([input_data])[feature_cols]

            pred = int(model.predict(df_input)[0])
            probs = model.predict_proba(df_input)[0]

            st.divider()
            left, right = st.columns([1, 2])

            with left:
                st.write("#### Fan Kararı")
                show_fan_status(pred)

            with right:
                st.write("#### Karar Güveni")
                top_idx, top_p, margin, level = confidence_text(probs)

                st.metric("En Yüksek Olasılık", f"{top_p*100:.1f}%", f"Güven: {level}")
                st.metric("Güven Aralığı (Fark)", f"{margin*100:.1f}%", "1. ve 2. seçenek farkı")

                chart_df = pd.DataFrame(
                    probs,
                    index=["KAPALI (0)", "DÜŞÜK (1)", "YÜKSEK (2)"],
                    columns=["Olasılık"]
                )
                st.bar_chart(chart_df)

        except Exception as e:
            st.error(f"Hata: {e}")
            st.write("Modelin beklediği özellikler ile girişlerin eşleştiğinden emin olun.")

# =======================================================
# MOD 2: OTOMATİK SİMÜLASYON
# =======================================================
else:
    st.subheader("📊 Canlı Sensör Simülasyonu")

    if st.button("Simülasyonu Başlat / Yeni Veri Al"):

        data = {}

        # Senaryo
        scenario = np.random.choice(["clean", "medium", "dirty"], p=[0.45, 0.35, 0.20])

        # PT08 sensörleri
        if scenario == "dirty":
            data["PT08.S2(NMHC)"] = np.random.uniform(1700, 2200)
            data["PT08.S5(O3)"]   = np.random.uniform(1500, 2200)
            data["PT08.S4(NO2)"]  = np.random.uniform(1500, 2100)
            data["PT08.S1(CO)"]   = np.random.uniform(1400, 1900)
            data["PT08.S3(NOx)"]  = np.random.uniform(300,  600)
        elif scenario == "medium":
            data["PT08.S2(NMHC)"] = np.random.uniform(1100, 1600)
            data["PT08.S5(O3)"]   = np.random.uniform(1100, 1500)
            data["PT08.S4(NO2)"]  = np.random.uniform(1100, 1500)
            data["PT08.S1(CO)"]   = np.random.uniform(1000, 1400)
            data["PT08.S3(NOx)"]  = np.random.uniform(700, 1100)
        else:
            data["PT08.S2(NMHC)"] = np.random.uniform(500, 1000)
            data["PT08.S5(O3)"]   = np.random.uniform(500,  900)
            data["PT08.S4(NO2)"]  = np.random.uniform(600, 1000)
            data["PT08.S1(CO)"]   = np.random.uniform(700, 1000)
            data["PT08.S3(NOx)"]  = np.random.uniform(1000, 1600)

        # Ortam
        data["T"]  = np.random.uniform(15, 30)
        data["RH"] = np.random.uniform(30, 70)
        data["AH"] = np.random.uniform(0.6, 1.3)

        # GT ölçümleri (AQ_Score için)
        if scenario == "dirty":
            data["CO(GT)"]   = np.random.uniform(3.5, 10.0)
            data["NOx(GT)"]  = np.random.uniform(200, 800)
            data["NO2(GT)"]  = np.random.uniform(120, 350)
            data["C6H6(GT)"] = np.random.uniform(2.0, 10.0)
        elif scenario == "medium":
            data["CO(GT)"]   = np.random.uniform(1.5, 3.5)
            data["NOx(GT)"]  = np.random.uniform(100, 200)
            data["NO2(GT)"]  = np.random.uniform(60,  120)
            data["C6H6(GT)"] = np.random.uniform(0.8, 2.0)
        else:
            data["CO(GT)"]   = np.random.uniform(0.2, 1.5)
            data["NOx(GT)"]  = np.random.uniform(20,  100)
            data["NO2(GT)"]  = np.random.uniform(10,  60)
            data["C6H6(GT)"] = np.random.uniform(0.1, 0.8)

        # Model tahmini + güven
        df_sim = pd.DataFrame([data])
        df_sim_model = df_sim[feature_cols]

        pred = int(model.predict(df_sim_model)[0])
        probs = model.predict_proba(df_sim_model)[0]
        top_idx, top_p, margin, level = confidence_text(probs)

        # AQ Score (ekranda)
        AQ_Score = compute_aq_score(data)
        AQ_Class = aq_class(AQ_Score)

        st.divider()
        st.write("### Sensör ve Ortam Değerleri")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.write("#### Gaz Ölçümleri")
            st.metric("CO(GT)",   f"{data['CO(GT)']:.2f}")
            st.metric("NOx(GT)",  f"{data['NOx(GT)']:.0f}")
            st.metric("NO2(GT)",  f"{data['NO2(GT)']:.0f}")
            st.metric("C6H6(GT)", f"{data['C6H6(GT)']:.2f}")

        with c2:
            st.write("#### PT08 Sensörleri")
            st.metric("PT08.S1(CO)",   f"{data['PT08.S1(CO)']:.0f}")
            st.metric("PT08.S2(NMHC)", f"{data['PT08.S2(NMHC)']:.0f}")
            st.metric("PT08.S3(NOx)",  f"{data['PT08.S3(NOx)']:.0f}")
            st.metric("PT08.S4(NO2)",  f"{data['PT08.S4(NO2)']:.0f}")
            st.metric("PT08.S5(O3)",   f"{data['PT08.S5(O3)']:.0f}")

        with c3:
            st.write("#### Ortam Koşulları")
            st.metric("T (°C)",  f"{data['T']:.1f}")
            st.metric("RH (%)",  f"{data['RH']:.1f}")
            st.metric("AH",      f"{data['AH']:.2f}")
            st.write("---")
            st.write("#### Hava Kalitesi")
            st.metric("AQ_Score", f"{AQ_Score:.3f}")
            st.metric("AQ_Sınıfı", AQ_Class)

        st.divider()
        left, right = st.columns([1, 2])

        with left:
            st.write("#### Fan Kararı")
            show_fan_status(pred)

        with right:
            st.write("#### Karar Güveni")
            st.metric("En Yüksek Olasılık", f"{top_p*100:.1f}%", f"Güven: {level}")
            st.metric("Güven Aralığı (Fark)", f"{margin*100:.1f}%", "1. ve 2. seçenek farkı")

            chart_df = pd.DataFrame(
                probs,
                index=["KAPALI (0)", "DÜŞÜK (1)", "YÜKSEK (2)"],
                columns=["Olasılık"]
            )
            st.bar_chart(chart_df)

        # History + Grafik (AQ yok)
        new_row = {
            "Zaman": time.strftime("%H:%M:%S"),
            "NMHC": float(data["PT08.S2(NMHC)"]),
            "Fan Seviyesi": pred * 1000
        }

        st.session_state.history = pd.concat(
            [st.session_state.history, pd.DataFrame([new_row])],
            ignore_index=True
        )

        if len(st.session_state.history) > 20:
            st.session_state.history = st.session_state.history.iloc[-20:]

        st.subheader("Sensör ve Fan Aktivite Grafiği")
        st.line_chart(st.session_state.history.set_index("Zaman")[["NMHC", "Fan Seviyesi"]])

        st.caption("Yeni veri üretmek için butona tekrar basın.")