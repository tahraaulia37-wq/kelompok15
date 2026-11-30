import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# 1. Konfigurasi Halaman Utama
st.set_page_config(
    page_title="RESTRADAR | Analisis Kesehatan Tidur",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        padding: 15px;
        border-radius: 10px;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Load Model & Assets
@st.cache_resource
def load_assets():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        model = joblib.load(os.path.join(base_dir, 'model_insomnia_xgb.pkl'))
        preprocessor = joblib.load(os.path.join(base_dir, 'preprocessor.pkl'))
        label_encoder = joblib.load(os.path.join(base_dir, 'label_encoder.pkl'))
        return model, preprocessor, label_encoder
    except FileNotFoundError as e:
        st.error(f"❌ File model tidak ditemukan: {e}. Pastikan file `.pkl` berada di folder yang sama dengan `app.py`.")
        st.stop()

model, preprocessor, label_encoder = load_assets()

# 3. Sidebar Informasi & Panduan Pengujian
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3094/3094837.png", width=80)
    st.title("RESTRADAR")
    st.divider()
    
    st.subheader("📌 Tentang Model")
    st.info(
        "Model XGBoost ini menganalisis **10 parameter gaya hidup** dan **2 fitur interaksi**. "
        "Berdasarkan pola dataset latih, **Tingkat Stres**, **Kelelahan Mental**, **Total Screen Time**, "
        "dan **Durasi HP Sebelum Tidur** merupakan indikator paling dominan."
    )
    
    st.subheader("🧪 Panduan Skala Input")
    st.markdown("""
- **1 – 3:** Rendah / Sangat Baik
- **4 – 7:** Sedang / Wajar
- **8 – 10:** Tinggi / Berat
    """)

# 4. Header Utama
st.title("🌙 Analisis & Prediksi Risiko Insomnia")
st.markdown("Lengkapi parameter kebiasaan harian dan paparan layar Anda di bawah ini untuk mendapatkan evaluasi tingkat risiko tidur.")
st.divider()

# 5. Layout Dua Kolom
col_input, col_result = st.columns([1.15, 1], gap="large")

with col_input:
    st.subheader("📝 Parameter Kebiasaan Harian")
    
    with st.form("form_prediksi"):
        tab1, tab2 = st.tabs(["👤 Profil & Gaya Hidup", "📱 Paparan Layar & Stres"])
        
        with tab1:
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input("Usia (Tahun)", min_value=18, max_value=60, value=25)
                
                gender_map = {"Male": "Laki-laki", "Female": "Perempuan", "Other": "Lainnya"}
                gender = st.selectbox("Jenis Kelamin", list(gender_map.keys()), format_func=lambda x: gender_map[x])
                
                occ_map = {
                    "Student": "Pelajar / Mahasiswa",
                    "Software Engineer": "Software Engineer / IT",
                    "Doctor": "Dokter / Tenaga Medis",
                    "Teacher": "Guru / Dosen",
                    "Designer": "Desainer",
                    "Manager": "Manajer",
                    "Freelancer": "Freelancer / Pekerja Lepas",
                    "Researcher": "Peneliti"
                }
                occupation = st.selectbox("Pekerjaan", list(occ_map.keys()), format_func=lambda x: occ_map[x])
                
            with c2:
                caffeine_cups = st.number_input("Konsumsi Kafein (Cangkir/Hari)", min_value=0, max_value=4, value=2, help="Rentang dataset latih: 0–4 cangkir/hari")
                physical_activity = st.number_input("Aktivitas Fisik (Menit/Hari)", min_value=0, max_value=120, value=60, help="Rentang dataset latih: 0–120 menit/hari")

        with tab2:
            c3, c4 = st.columns(2)
            with c3:
                daily_screen_time = st.number_input("Total Screen Time Harian (Jam)", min_value=1.0, max_value=10.0, value=5.5, step=0.5, help="Rentang dataset latih: 1–10 jam/hari")
                phone_before_sleep = st.number_input("Main HP Sebelum Tidur (Menit)", min_value=0, max_value=120, value=60, help="Rentang dataset latih: 0–120 menit")
                notifications = st.number_input("Notifikasi Diterima / Hari", min_value=20, max_value=300, value=160, help="Rentang dataset latih: 20–300 notifikasi/hari")
            with c4:
                stress_level = st.slider(
                    "Tingkat Stres Harian (1 - 10)", 
                    min_value=1, max_value=10, value=5,
                    help="1-2: Sangat tenang | 3-4: Sedikit tegang | 5-6: Tertekan wajar | 7-8: Cemas/tegang berat | 9-10: Sangat tertekan/panik"
                )
                ket_stres = {
                    1: "😌 Sangat rileks, pikiran tenang tanpa beban.",
                    2: "🙂 Tenang, aktivitas berjalan lancar.",
                    3: "😐 Sedikit tekanan ringan, masih mudah dikendalikan.",
                    4: "🤔 Mulai terasa beban tugas/pekerjaan.",
                    5: "😕 Stres sedang, sesekali merasa cemas/terburu-buru.",
                    6: "😣 Cukup tertekan, pikiran mulai sulit santai.",
                    7: "😫 Stres tinggi, mudah gelisah dan sulit rileks.",
                    8: "😰 Sangat tegang, beban pikiran terasa menumpuk.",
                    9: "🤯 Hampir kewalahan, cemas terus-menerus.",
                    10: "🆘 Stres ekstrem / panik berat sepanjang hari."
                }
                st.caption(f"**Arti skala {stress_level}:** {ket_stres[stress_level]}")

                st.markdown("<br>", unsafe_allow_html=True)

                mental_fatigue = st.slider(
                    "Skor Kelelahan Mental (1 - 10)", 
                    min_value=1, max_value=10, value=5,
                    help="1-2: Fokus tajam & segar | 3-4: Sedikit lelah | 5-6: Konsentrasi mulai turun | 7-8: Sulit fokus/jenuh | 9-10: Burnout total"
                )
                ket_fatigue = {
                    1: "⚡ Pikiran sangat segar, fokus & konsentrasi penuh.",
                    2: "🔋 Energi mental baik, siap berpikir berat.",
                    3: "🙂 Sedikit lelah setelah beraktivitas, cepat pulih.",
                    4: "😐 Mulai terasa jenuh ringan di sore hari.",
                    5: "🥱 Lelah mental sedang, butuh jeda istirahat.",
                    6: "😶‍🌫️ Konsentrasi mulai menurun, agak lambat berpikir.",
                    7: "😵‍💫 Lelah secara emosional/kognitif, sulit fokus lama.",
                    8: "🪫 Sangat jenuh, mudah lupa dan kehilangan motivasi.",
                    9: "🥀 Mendekati burnout, kepala terasa penuh/berat.",
                    10: "🛑 Burnout total, otak terasa buntu & kelelahan ekstrem."
                }
                st.caption(f"**Arti skala {mental_fatigue}:** {ket_fatigue[mental_fatigue]}")

        st.markdown("<br>", unsafe_allow_html=True)
        submit = st.form_submit_button("🔍 Analisis Risiko Insomnia Sekarang", type="primary")

with col_result:
    st.subheader("📊 Hasil Evaluasi & Rekomendasi")
    
    if not submit:
        st.info("👈 Silakan isi data di sebelah kiri dan klik **Analisis Risiko Insomnia Sekarang** untuk melihat hasil diagnosa.")
    else:
        # Validasi konsistensi waktu layar
        if phone_before_sleep > (daily_screen_time * 60):
            st.error("⚠️ Durasi **Main HP Sebelum Tidur** tidak boleh melebihi **Total Screen Time Harian**.")
            st.stop()

        # Susun DataFrame sesuai urutan kolom training
        input_data = pd.DataFrame([{
            'age': age,
            'gender': gender,
            'occupation': occupation,
            'daily_screen_time_hours': daily_screen_time,
            'phone_usage_before_sleep_minutes': phone_before_sleep,
            'stress_level': stress_level,
            'caffeine_intake_cups': caffeine_cups,
            'physical_activity_minutes': physical_activity,
            'notifications_received_per_day': notifications,
            'mental_fatigue_score': mental_fatigue
        }])

        # Hitung 2 fitur interaksi
        bedtime_ratio = phone_before_sleep / (daily_screen_time * 60 + 1)
        stress_fatigue = stress_level * mental_fatigue
        
        input_data['bedtime_screen_ratio'] = bedtime_ratio
        input_data['combined_stress_fatigue'] = stress_fatigue

        # Prediksi Probabilitas
        X_processed = preprocessor.transform(input_data)
        pred_proba = model.predict_proba(X_processed)[0]

        classes = list(label_encoder.classes_)
        idx_high = classes.index('High')
        idx_mod = classes.index('Moderate')
        idx_low = classes.index('Low')

        # Threshold deteksi dini (sesuai evaluasi notebook & PPT)
        early_warning_triggered = False
        if pred_proba[idx_high] >= 0.30 and pred_proba[idx_high] > pred_proba[idx_low]:
            pred_label = 'High'
            if pred_proba[idx_high] < pred_proba[idx_mod]:
                early_warning_triggered = True
        elif pred_proba[idx_low] >= 0.40 and pred_proba[idx_low] >= pred_proba[idx_mod]:
            pred_label = 'Low'
        else:
            pred_label = classes[int(np.argmax(pred_proba))]

        # Banner Status Utama
        if pred_label == 'High':
            catatan_threshold = (
                "\n\n*(Catatan: Status High Risk diaktifkan oleh sistem deteksi dini karena probabilitas risiko tinggi telah melewati ambang batas ≥ 30%)*"
                if early_warning_triggered else ""
            )
            st.error(
                f"### 🚨 TINGKAT RISIKO: TINGGI (HIGH RISK)\n"
                f"Terdeteksi indikasi kuat gangguan pola tidur dengan probabilitas risiko tinggi sebesar **{pred_proba[idx_high]*100:.1f}%**."
                f"{catatan_threshold}"
            )
        elif pred_label == 'Moderate':
            st.warning(
                f"### ⚠️ TINGKAT RISIKO: SEDANG (MODERATE RISK)\n"
                f"Pola kebiasaan Anda mulai membebani kualitas istirahat (Probabilitas Moderate: **{pred_proba[idx_mod]*100:.1f}%**)."
            )
        else:
            st.success(
                f"### ✅ TINGKAT RISIKO: RENDAH (LOW RISK)\n"
                f"Kebiasaan harian dan manajemen stres Anda berada dalam kategori sehat (Probabilitas Low: **{pred_proba[idx_low]*100:.1f}%**)."
            )

        # Kartu Metrik Fitur Rekayasa
        m1, m2 = st.columns(2)
        m1.metric(
            label="Rasio Layar Sebelum Tidur", 
            value=f"{bedtime_ratio*100:.1f}%",
            help="Proporsi waktu menatap layar menjelang tidur dibandingkan total screen time harian."
        )
        m2.metric(
            label="Indeks Beban Stres-Mental", 
            value=f"{stress_fatigue} / 100",
            help="Hasil perkalian Tingkat Stres dan Kelelahan Mental (Ideal < 25)."
        )

        # Grafik Distribusi Probabilitas (Urut: Low -> Moderate -> High)
        st.markdown("**Distribusi Probabilitas Model:**")
        ordered_classes = ['Low', 'Moderate', 'High']
        ordered_probs = [round(float(pred_proba[classes.index(c)]) * 100, 2) for c in ordered_classes]
        chart_df = pd.DataFrame({
            'Kategori Risiko': ordered_classes,
            'Probabilitas (%)': ordered_probs
        }).set_index('Kategori Risiko')
        st.bar_chart(chart_df, height=200)

        # Rekomendasi Personal Otomatis
        with st.expander("💡 Lihat Rekomendasi Tindakan Personal", expanded=True):
            rekomendasi = []
            if phone_before_sleep > 30:
                rekomendasi.append("📵 **Digital Detox Malam:** Kurangi penggunaan HP minimal 30–60 menit sebelum jam tidur untuk mencegah supresi hormon melatonin akibat cahaya biru.")
            if daily_screen_time > 7:
                rekomendasi.append("🖥️ **Kurangi Paparan Layar Harian:** Total screen time yang tinggi meningkatkan kelelahan mata dan mengganggu ritme sirkadian.")
            if notifications > 150:
                rekomendasi.append("🔕 **Aktifkan Mode Fokus / Do Not Disturb:** Tingginya frekuensi notifikasi memicu fragmentasi perhatian dan kewaspadaan berlebih.")
            if stress_fatigue >= 36:
                rekomendasi.append("🧘 **Manajemen Stres & Relaksasi:** Skor beban mental-stres Anda cukup tinggi. Lakukan teknik pernapasan dalam (4-7-8) atau peregangan ringan sebelum tidur.")
            if caffeine_cups >= 3:
                rekomendasi.append("☕ **Batasi Kafein:** Hindari konsumsi kopi/teh berkafein setelah pukul 14.00 siang.")
            if physical_activity < 30:
                rekomendasi.append("🏃 **Tingkatkan Aktivitas Fisik:** Tambahkan jalan cepat atau olahraga ringan minimal 30 menit di pagi/sore hari untuk membantu regulasi ritme sirkadian.")
            
            if not rekomendasi:
                if pred_label in ['High', 'Moderate']:
                    st.write("Meskipun tiap parameter terlihat moderat, kombinasi kebiasaan harian Anda menunjukkan potensi gangguan tidur. Coba majukan jam tidur 30 menit dan kurangi paparan layar di malam hari.")
                else:
                    st.write("Pertahankan rutinitas tidur teratur dan pola hidup sehat Anda saat ini!")
            else:
                for item in rekomendasi:
                    st.markdown(f"- {item}")
