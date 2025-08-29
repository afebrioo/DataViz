import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from model_utils3 import train_and_predict, create_lag_features, create_rolling_features, create_date_features
import plotly.express as px
import numpy as np
import folium
from streamlit_folium import st_folium
import json
from matplotlib.ticker import FuncFormatter 
# import tweepy
# client = tweepy.Client(bearer_token="AAAAAAAAAAAAAAAAAAAAAJ4T3gEAAAAAu%2FLuQelRHrFua7NHhh6SxbyHULA%3D8P9vKSbJWJjm8Zbcw88pisd61mLjdOgKvgPz4kXSFrip09n1Zn")
import datetime
from kabkota_to_provinsi_map import KABKOTA_TO_PROVINSI_MAP

def expand_monthly_to_daily(forecast_df):
    """
    Fungsi ini mengubah prediksi bulanan (satu titik per bulan)
    menjadi prediksi harian dengan asumsi nilai tetap selama 30 hari.
    """
    daily_rows = []
    for i in range(len(forecast_df)):
        row = forecast_df.iloc[i]
        start_date = row['Tanggal']
        # tentukan tanggal akhir prediksi (gunakan prediksi berikutnya jika ada)
        if i < len(forecast_df) - 1:
            end_date = forecast_df.iloc[i + 1]['Tanggal'] - pd.Timedelta(days=1)
        else:
            end_date = start_date + pd.Timedelta(days=29)
        # Buat rentang harian
        for d in pd.date_range(start=start_date, end=end_date, freq='D'):
            daily_rows.append({
                'Tanggal': d,
                'Forecast': row['Forecast']
            })
    return pd.DataFrame(daily_rows)

def currency_formatter(x, pos):
    """
    Format angka sebagai mata uang, pakai 'K' untuk ribuan (1.000).
    Contoh:
    - 1.000.000 → Rp 1,000K
    - 450.000   → Rp 450K
    - 130.000   → Rp 130K
    - 9.500     → Rp 9.5K
    - 8.999     → Rp 8,999
    """
    try:
        x = float(x)
    except:
        return str(x)

    sign = "-" if x < 0 else ""
    x = abs(x)

    K_UNIT = 1_000.0

    if x >= K_UNIT:
        value_in_k = x / K_UNIT
        if value_in_k == int(value_in_k):
            return f'{sign}Rp {int(value_in_k):,}K'
        else:
            return f'{sign}Rp {value_in_k:,.1f}K'
    else:
        return f'{sign}Rp {x:,.0f}'

# Set up matplotlib formatter using the custom function
currency_fmt = FuncFormatter(currency_formatter)

# Mengatur konfigurasi halaman terlebih dahulu
st.set_page_config(page_title="DataViz - Forecast data visualization", 
                   layout="wide",page_icon="📊", 
                   initial_sidebar_state="expanded")

# --- KAMUS PEMETAAN KABUPATEN/KOTA KE PROVINSI ---
# Ini adalah contoh. Anda mungkin perlu menambahkan lebih banyak kota/kabupaten
# sesuai dengan isi data Anda agar pemetaan lebih akurat.

def get_province_from_kabkota(kabkota_name):
    """Mencari provinsi dari nama kabupaten/kota menggunakan kamus."""
    if not isinstance(kabkota_name, str):
        return None
    normalized_kabkota = "".join(char for char in kabkota_name if char.isalnum()).upper()
    
    # FIX: Urutkan kunci dari yang terpanjang ke terpendek untuk menghindari
    # pencocokan substring yang salah (misalnya, "SOLO" cocok dengan "SOLOK").
    sorted_keys = sorted(KABKOTA_TO_PROVINSI_MAP.keys(), key=len, reverse=True)
    
    for key in sorted_keys:
        if key in normalized_kabkota:
            return KABKOTA_TO_PROVINSI_MAP[key]
            
    return None # Kembalikan None jika tidak ada di kamus

def normalize_province_name(name):
    """Menormalkan nama provinsi untuk matching data dengan GeoJSON."""
    if not isinstance(name, str):
        return ""
    
    # Aggressive cleaning and standardization
    norm_name = name.upper()
    # Replace common long forms with a standard short form
    norm_name = norm_name.replace("NANGGROE ACEH DARUSSALAM", "ACEH")
    norm_name = norm_name.replace("DAERAH ISTIMEWA YOGYAKARTA", "DIYOGYAKARTA")
    norm_name = norm_name.replace("DAERAH KHUSUS IBUKOTA JAKARTA", "DKIJAKARTA")
    norm_name = norm_name.replace("KEPULAUAN BANGKA BELITUNG", "BANGKABELITUNG")
    norm_name = norm_name.replace("NUSA TENGGARA TIMUR", "NUSATENGGARATIMUR")
    norm_name = norm_name.replace("NUSA TENGGARA BARAT", "NUSATENGGARABARAT")
    norm_name = norm_name.replace("PAPUA SELATAN", "PAPUASELATAN")
    norm_name = norm_name.replace("PAPUA TENGAH", "PAPUATENGAH")
    norm_name = norm_name.replace("PAPUA PEGUNUNGAN", "PAPUAPEGUNUNGAN")
    norm_name = norm_name.replace("PAPUA BARAT DAYA", "PAPUABARATDAYA")
    
    # Remove generic prefixes and all non-alphanumeric characters
    norm_name = norm_name.replace("PROVINSI", "").replace("KOTA", "").replace("KABUPATEN", "").replace("KEPULAUAN", "").replace("KEP.", "").strip()
    
    # Final cleaning to remove spaces and special characters
    return "".join(char for char in norm_name if char.isalnum())

def normalize_kabkota_name(name):
    """Menormalkan nama kabupaten/kota untuk matching data dengan GeoJSON."""
    if not isinstance(name, str):
        return ""
    norm_name = name.upper()
    # Hapus prefix umum
    norm_name = norm_name.replace("KOTA", "").replace("KABUPATEN", "").replace("KAB.", "").strip()
    # Hapus semua karakter non-alfanumerik
    return "".join(char for char in norm_name if char.isalnum())

@st.cache_data
def load_and_process_sp2kp(uploaded_file):
    """
    Fungsi ini membaca, memproses, dan membersihkan data SP2KP.
    Hasilnya akan di-cache oleh Streamlit untuk performa cepat.
    """
    df = pd.read_excel(uploaded_file)

    # Step 1: Tentuin kolom ID vs tanggal
    id_cols = ["Kode Daerah", "Kabupaten Kota", "COICOP ", "Komoditas "]
    id_cols_valid = [col for col in id_cols if col in df.columns]
    
    # Step 2: Ubah jadi long format
    df_long = df.melt(id_vars=id_cols_valid, var_name="Tanggal_str", value_name="Harga_str")
    df_long = df_long.rename(columns={
        "Kabupaten Kota": "KabupatenKota", 
        "Komoditas ": "Komoditas"
    })

    # Step 3: Petakan KabupatenKota ke Provinsi menggunakan kamus
    df_long['Provinsi'] = df_long['KabupatenKota'].apply(get_province_from_kabkota)
    
    # Kumpulkan informasi data yang tidak bisa dipetakan
    unmapped_mask = df_long['Provinsi'].isnull()
    unmapped_count = unmapped_mask.sum()
    if unmapped_count > 0:
        # Ambil hingga 50 nama unik pertama yang gagal dipetakan untuk ditampilkan sebagai contoh
        unmapped_names = df_long.loc[unmapped_mask, 'KabupatenKota'].unique()[:50].tolist()
        st.session_state.unmapped_info = {
            "count": unmapped_count,
            "names": unmapped_names
        }

    # Step 4: Parse tanggal
    df_long["Tanggal"] = pd.to_datetime(df_long["Tanggal_str"], format="%d/%m/%y", errors="coerce")

    # Step 5: Clean harga (Metode Aman)
    def safe_price_parser(value):
        # Jika pandas sudah berhasil membacanya sebagai angka, biarkan saja.
        if isinstance(value, (int, float)):
            return value
        # Jika bukan string, kita tidak bisa memprosesnya.
        if not isinstance(value, str):
            return np.nan
        # Jika ini adalah string, bersihkan dengan hati-hati.
        # Asumsi: format ribuan menggunakan '.' dan desimal menggunakan ',' (misal: "15.000,50")
        try:
            cleaned_str = value.replace('.', '').replace(',', '.').strip()
            return float(cleaned_str)
        except (ValueError, TypeError):
            return np.nan # Kembalikan NaN jika pembersihan gagal

    df_long['Harga'] = df_long['Harga_str'].apply(safe_price_parser)

    # Step 6: Hapus yang error (termasuk yang gagal dipetakan provinsinya)
    df_long = df_long.dropna(subset=["Tanggal", "Harga", "Komoditas", "Provinsi", "KabupatenKota"])

    # Step 7: Optimasi Tipe Data untuk Performa
    df_long['Provinsi'] = df_long['Provinsi'].astype('category')
    df_long['Komoditas'] = df_long['Komoditas'].astype('category')

    # Step 8: Tambahkan kolom nama kabupaten yang dinormalisasi untuk matching peta
    df_long['kab_normalized'] = df_long['KabupatenKota'].apply(normalize_kabkota_name)
    
    return df_long

# Correct geojson path (assuming it's accessible during deployment,
# or handle path more robustly for different environments)
# For local development, this path is fine. For deployment, consider packaging the file.
try:
    geojson_path = "C:/College/DataViz/38 Provinsi Indonesia - Provinsi.json"
    with open(geojson_path, 'r', encoding='utf-8') as f:
        geojson_data = json.load(f)
    
    # Pre-process GeoJSON untuk menambahkan kunci nama yang sudah dinormalisasi
    # FIX: Dibuat lebih robust untuk menangani fitur yang mungkin tidak punya properti 'PROVINSI'
    for feature in geojson_data['features']:
        prov_name = feature['properties'].get('PROVINSI', '') # Gunakan .get() untuk keamanan
        feature['properties']['prov_normalized'] = normalize_province_name(prov_name)
    st.markdown("✅ GeoJSON provinsi berhasil dimuat dan dinormalisasi.", unsafe_allow_html=True)
except FileNotFoundError:
    st.warning("GeoJSON provinsi tidak ditemukan, fitur peta dinonaktifkan.")
    geojson_data = None

geojson_kabkota_data = None
try:
    # Pastikan path ini benar sesuai lokasi file Anda
    geojson_kabkota_path = "C:/College/DataViz/kab kot 38 provinsi.geojson" 
    with open(geojson_kabkota_path, 'r', encoding='utf-8') as f:
        geojson_kabkota_data = json.load(f)
    
    # Pre-process GeoJSON Kabupaten/Kota untuk normalisasi nama provinsi
    # FIX: Dibuat lebih robust untuk menangani fitur yang mungkin tidak punya properti 'PROVINSI'
    for feature in geojson_kabkota_data['features']:
        # FIX: Menggunakan 'prov_name' yang sesuai dengan struktur file GeoJSON ini, bukan 'PROVINSI'.
        prov_name = feature['properties'].get('prov_name', '')
        feature['properties']['prov_normalized'] = normalize_province_name(prov_name)
        # ADD: Tambahkan juga normalisasi untuk nama kabupaten/kota
        kab_name = feature['properties'].get('name', '')
        feature['properties']['kab_normalized'] = normalize_kabkota_name(kab_name)
except FileNotFoundError:
    st.warning("GeoJSON kabupaten/kota tidak ditemukan, peta prediksi detail dinonaktifkan.")
except Exception as e:
    st.error(f"Gagal memuat GeoJSON kabupaten/kota: {e}")

def load_css(file_name):
    """Fungsi untuk memuat file CSS eksternal."""
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning(f"File CSS '{file_name}' tidak ditemukan.")

# Muat CSS dari file eksternal
load_css("style.css")

# Inisialisasi session state untuk menyimpan hasil prediksi
if 'prediction_results' not in st.session_state:
    st.session_state.prediction_results = None


# Inisialisasi
df_long = None
selected_komoditas = None

# Gunakan st.title di sini. CSS akan memindahkannya ke header.
st.title("📈 Forecast-in Ajaaa~~ 😉")

# Data Format Selection
st.subheader("📋 Pilih Format Dataset")
data_format = st.selectbox(
    "Pilih format dataset Anda:",
    [
        "Format 1: CSV dengan header di baris 1 (separator ;)",
        "Format 2: CSV dengan header di baris 0 (separator ,)",
        "Format 3: Excel (.xlsx/.xls)",
        "Format 4: CSV Long Format (Tanggal, Komoditas, Harga)",
        "Format 5: Custom Format",
        "Format 6: CSV dengan Tanggal di Header",
        "Format 7: SP2KP"
    ]
)

# Upload File
if data_format == "Format 3: Excel (.xlsx/.xls)":
    uploaded_file = st.file_uploader("📂 Upload dataset harga komoditas", type=['xlsx', 'xls'])
else:
    uploaded_file = st.file_uploader("📂 Upload dataset harga komoditas", type=['csv','xlsx'])

# Custom Format Options
if data_format == "Format 5: Custom Format":
    st.subheader("⚙️ Custom Format Settings")
    col1, col2, col3 = st.columns(3)

    with col1:
        separator = st.selectbox("Separator", [";", ",", "|", "\t"])
    with col2:
        header_row = st.number_input("Header Row (0-based)", min_value=0, max_value=10, value=0)
    with col3:
        date_format = st.selectbox("Date Format", ["%d/%m/%y", "%d/%m/%Y", "%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d"])

elif data_format == "Format 6: CSV dengan Tanggal di Header":
    st.subheader("⚙️ Format 6 Settings")
    col1, col2 = st.columns(2)
    
    with col1:
        separator_f6 = st.selectbox("Separator", [";", ",", "|", "\t"], key="f6_separator")
    with col2:
        date_format_f6 = st.selectbox("Format Tanggal di Header", ["%d/%m/%y", "%d/%m/%Y", "%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d"], key="f6_date_format")
else: # Initialize default values for other formats to avoid NameError
    separator = ';' # default for Format 1
    date_format = '%d/%m/%y' # default for Format 1
    separator_f6 = ';' # default for Format 6, just in case
    date_format_f6 = '%d/%m/%y' # default for Format 6, just in case


komoditas_list = []
if uploaded_file:
    try:
        # Read file based on format selection
        if data_format == "Format 1: CSV dengan header di baris 1 (separator ;)":
            df = pd.read_csv(uploaded_file, sep=';', header=1)
            date_fmt = '%d/%m/%y'

        elif data_format == "Format 7: SP2KP":
            # Panggil fungsi yang sudah di-cache. Proses berat hanya terjadi sekali.
            with st.spinner("Memproses file SP2KP... Ini mungkin butuh waktu untuk file besar."):
                df_long = load_and_process_sp2kp(uploaded_file)

            # Tampilkan peringatan dan detail debug jika ada data yang tidak terpetakan
            if 'unmapped_info' in st.session_state:
                info = st.session_state.unmapped_info
                st.warning(f"⚠️ **{info['count']:,}** baris data tidak bisa dipetakan ke provinsi dan diabaikan.")
                with st.expander("Lihat contoh nama Kabupaten/Kota yang gagal dipetakan"):
                    st.error("Nama-nama berikut dari file Anda tidak ditemukan di kamus pemetaan. Salin nama ini dan tambahkan ke `KABKOTA_TO_PROVINSI_MAP` di dalam kode untuk memperbaikinya.")
                    st.json(info['names']) # Tampilkan sebagai JSON agar mudah dibaca dan disalin
                del st.session_state.unmapped_info # Hapus agar tidak muncul lagi

            # Step 6: Tampilkan info data yang berhasil diproses
            st.success(f"✅ Data berhasil diproses! Total records: {len(df_long)}")
            st.info(f"📅 Periode data: {df_long['Tanggal'].min().strftime('%Y-%m-%d')} sampai {df_long['Tanggal'].max().strftime('%Y-%m-%d')}")

            # --- PETA SEBARAN HARGA NASIONAL
            if geojson_data:
                st.subheader(f"🗺️ Peta Sebaran Rata-Rata Harga Nasional")
                
                # Dropdown komoditas KHUSUS untuk peta
                map_komoditas_list = sorted(df_long['Komoditas'].unique())
                map_selected_komoditas = st.selectbox(
                    "Pilih komoditas untuk ditampilkan di peta dan di prediksi:", 
                    map_komoditas_list, 
                    key="map_komoditas_select"
                )
                selected_komoditas = map_selected_komoditas

                # Buat data sesuai format GeoJSON
                df_prov_map = df_long[df_long["Komoditas"] == map_selected_komoditas].copy()
                df_prov_map["prov_normalized"] = df_prov_map["Provinsi"].apply(normalize_province_name)

                # Rata-rata harga per provinsi
                df_prov_map = df_prov_map.groupby("prov_normalized")["Harga"].mean().reset_index().rename(columns={"Harga": "RataRataHarga"})

                # Cek berapa provinsi yang berhasil dipetakan
                geojson_prov_names = {f['properties']['prov_normalized'] for f in geojson_data['features']}
                data_prov_names = set(df_prov_map['prov_normalized'])
                matched_count = len(geojson_prov_names.intersection(data_prov_names))

                if matched_count == 0:
                    st.warning(f"⚠️ Tidak ada data harga untuk komoditas '{map_selected_komoditas}' yang cocok dengan nama provinsi di peta. Peta mungkin kosong.")
                else:
                    st.info(f"Peta menunjukkan **rata-rata harga keseluruhan** untuk setiap provinsi. Berhasil memetakan data untuk **{matched_count}** provinsi.")

                    #  Inisialisasi Map
                    m = folium.Map(location=[-2.5, 117], zoom_start=5, tiles="CartoDB positron")

                    # Tambahkan data harga ke properti GeoJSON untuk tooltip
                    for f in geojson_data["features"]:
                        prov_norm = f['properties']['prov_normalized']
                        match = df_prov_map[df_prov_map['prov_normalized'] == prov_norm]
                        if not match.empty:
                            f['properties']['harga_display'] = f"Rp {match['RataRataHarga'].iloc[0]:,.0f}"
                        else:
                            f['properties']['harga_display'] = "Tidak ada data"

                    # Choropleth layer
                    cp = folium.Choropleth(
                        geo_data=geojson_data,
                        data=df_prov_map,
                        columns=['prov_normalized', 'RataRataHarga'],
                        key_on='feature.properties.prov_normalized',
                        fill_color='YlOrRd',
                        fill_opacity=0.8,
                        line_opacity=0.3,
                        legend_name=f'Rata-rata Harga {map_selected_komoditas} (Rp)',
                        highlight=True,
                        nan_fill_color="white",
                        nan_fill_opacity=0.0
                    )
                    cp.add_to(m)

                    # Tooltip interaktif
                    folium.GeoJsonTooltip(
                        fields=['KODE_PROV', 'PROVINSI', 'harga_display'],
                        aliases=['Kode ID:', 'Provinsi:', 'Rata-rata Harga:'],
                        style=(
                            "background-color: white; color: #333333; font-family: arial; font-size: 12px; padding: 10px;"
                        )
                    ).add_to(cp.geojson)
                    
                    # Tampilkan ke Streamlit
                    st_folium(m, use_container_width=True) # use_container_width agar responsif

            # Step 7: Pilihan daerah dan komoditas
            st.subheader("🎯 Pilih Provinsi dan Komoditas") # FIX: Ganti "Daerah" jadi "Provinsi"
            
            # Kolom untuk layout
            with st.columns(1)[0]:
                # Dropdown pilih daerah
                provinsi_list = sorted(df_long["Provinsi"].unique()) # FIX: Gunakan kolom "Provinsi"
                selected_provinsi = st.selectbox("📍 Pilih Provinsi", provinsi_list) # FIX: Ganti "Daerah" jadi "Provinsi"
                komoditas_di_provinsi = df_long[df_long["Provinsi"] == selected_provinsi]["Komoditas"].unique() # FIX: Gunakan kolom "Provinsi"
                komoditas_list = sorted(komoditas_di_provinsi)
            
            # Filter data untuk daerah dan komoditas yang dipilih
            df_filtered = df_long[
                (df_long["Provinsi"] == selected_provinsi) & # FIX: Gunakan kolom "Provinsi"
                (df_long["Komoditas"] == selected_komoditas)
            ].copy()
            
            # Tampilkan informasi data yang akan digunakan untuk prediksi
            st.info(f"📊 Data untuk prediksi: {len(df_filtered)} records dari {selected_provinsi} untuk komoditas {selected_komoditas}")
            
            # Preview data yang akan digunakan
            with st.expander("👁️ Preview Data yang Akan Digunakan untuk Prediksi"):
                st.dataframe(df_filtered.sort_values("Tanggal").head(20))
            
            
            # Cek apakah data cukup untuk prediksi
            if len(df_filtered) < 30:  # FIX: Cek data yang sudah difilter
                st.warning(f"⚠️ Data untuk {selected_provinsi} - {selected_komoditas} hanya {len(df_filtered)} records. Minimal 30 records diperlukan untuk prediksi yang akurat.")
            
            # Tampilkan statistik singkat
            if len(df_filtered) > 0: # FIX: Cek data yang sudah difilter
                st.subheader("📈 Statistik Data Terpilih")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("📊 Total Records", len(df_filtered))
                with col2:
                    st.metric("💰 Harga Rata-rata", currency_formatter(df_filtered['Harga'].mean(), None))
                with col3:
                    st.metric("📈 Harga Tertinggi", currency_formatter(df_filtered['Harga'].max(), None))
                with col4:
                    st.metric("📉 Harga Terendah", currency_formatter(df_filtered['Harga'].min(), None))

                # Simple line chart untuk preview
                st.subheader("📊 Preview Tren Harga")
                # Agregasi rata-rata per tanggal agar tren lebih halus (khusus SP2KP atau data dengan banyak titik per hari)
                df_aggregated = (
                    df_filtered
                    .groupby("Tanggal")["Harga"]
                    .mean()
                    .reset_index()
                    .sort_values("Tanggal")
                )

                fig_preview = px.line(
                    df_aggregated,
                    x="Tanggal",
                    y="Harga",
                    title=f"Tren Rata-Rata Harga Harian {selected_komoditas} di {selected_provinsi}",
                    markers=True,
                    labels={'Harga': 'Harga (Rp)'}
                )

                fig_preview.update_layout(
                    hovermode="x unified",
                    template="plotly_white",
                    yaxis_tickprefix="Rp ",
                    yaxis_tickformat=",.0f"
                )
                st.plotly_chart(fig_preview, use_container_width=True)

        elif data_format == "Format 2: CSV dengan header di baris 0 (separator ,)":
            df = pd.read_csv(uploaded_file, sep=',', header=0)
            date_fmt = '%d/%m/%Y'

        elif data_format == "Format 3: Excel (.xlsx/.xls)":
            # Show sheet selection if multiple sheets exist
            excel_file = pd.ExcelFile(uploaded_file)
            if len(excel_file.sheet_names) > 1:
                sheet_name = st.selectbox("Pilih Sheet", excel_file.sheet_names)
            else:
                sheet_name = excel_file.sheet_names[0]

            df = pd.read_excel(uploaded_file, sheet_name=sheet_name, header=0)
            date_fmt = '%d/%m/%Y'

        elif data_format == "Format 4: CSV Long Format (Tanggal, Komoditas, Harga)":
            df = pd.read_csv(uploaded_file, sep=',', header=0)
            # Validate long format columns
            required_cols = ['Tanggal', 'Komoditas', 'Harga']
            if not all(col in df.columns for col in required_cols):
                st.error(f"❌ Format Long harus memiliki kolom: {required_cols}")
                st.stop()

            # Parse dates and clean prices
            df['Tanggal'] = pd.to_datetime(df['Tanggal'], errors='coerce')
            df['Harga'] = pd.to_numeric(df['Harga'], errors='coerce')
            df_long = df.dropna()

            # Skip data processing since it's already in long format
            komoditas_list = df_long['Komoditas'].unique()
            selected_komoditas = st.selectbox("Pilih Komoditas", komoditas_list)

        elif data_format == "Format 5: Custom Format":
            if separator == "\t":
                df = pd.read_csv(uploaded_file, sep='\t', header=header_row)
            else:
                df = pd.read_csv(uploaded_file, sep=separator, header=header_row)
            date_fmt = date_format # Use date_format from custom settings

            # Ask user to select the identifier column
            all_columns = df.columns.tolist()
            id_columns = st.multiselect(
                "Pilih semua kolom yang merupakan **identifier** (bukan kolom tanggal)",
                all_columns,
                default=[all_columns[0]] if all_columns else [],
                help="Pilih kolom seperti 'Kode', 'Nama Komoditas', 'Keterangan', dll.",
                key="custom_id_cols" # Changed key to avoid conflict if any
            )

            if not id_columns:
                st.warning("⚠️ Harap pilih setidaknya satu kolom identifier untuk melanjutkan.")
                st.stop()

            # Melt the dataframe
            df_long = df.melt(id_vars=id_columns, var_name="Tanggal_str", value_name="Harga_str")

            # Create a single 'Komoditas' column for consistency, handling single or multiple identifiers
            if len(id_columns) > 1:
                df_long['Komoditas'] = df_long[id_columns].astype(str).agg(' - '.join, axis=1)
            else:
                df_long = df_long.rename(columns={id_columns[0]: 'Komoditas'})

            # Convert 'Tanggal' with user-provided format
            df_long["Tanggal"] = pd.to_datetime(df_long["Tanggal_str"], format=date_fmt, errors="coerce")
            failed_dates_mask = df_long['Tanggal'].isnull()
            failed_dates_count = failed_dates_mask.sum()
            if failed_dates_count > 0:
                example_failed_date = df_long.loc[failed_dates_mask, 'Tanggal_str'].iloc[0]
                st.error(
                    f"❌ {failed_dates_count} dari {len(df_long)} tanggal di header gagal diproses. "
                    f"Baris-baris ini akan diabaikan.\n\n"
                    f"**Contoh header yang gagal:** `{example_failed_date}`\n\n"
                    f"**Pastikan 'Format Tanggal' Anda (`{date_fmt}`) sudah benar.**\n\n"
                    f"Lihat panduan format tanggal untuk menemukan kode yang tepat."
                )

            # Clean and convert 'Harga'
            df_long['Harga'] = (df_long['Harga_str'].astype(str)
                                 .str.replace('.', '', regex=False)
                                 .str.replace(',', '.', regex=False)
                                 .str.replace(' ', '', regex=False))
            df_long['Harga'] = pd.to_numeric(df_long['Harga'], errors='coerce')
            failed_prices_mask = df_long['Harga'].isnull() & df_long['Harga_str'].notna()
            failed_prices_count = failed_prices_mask.sum()
            if failed_prices_count > 0:
                example_failed_price = df_long.loc[failed_prices_mask, 'Harga_str'].iloc[0]
                st.warning(f"⚠️ {failed_prices_count} nilai harga gagal diubah menjadi angka dan akan diabaikan. **Contoh nilai yang gagal:** `{example_failed_price}`")

            # Bersihkan NaN
            df_long = df_long.dropna(subset=["Tanggal", "Harga"])
            komoditas_list = df_long['Komoditas'].unique()
            selected_komoditas = st.selectbox("Pilih Komoditas", komoditas_list)

        elif data_format == "Format 6: CSV dengan Tanggal di Header":
            if separator_f6 == "\t":
                df = pd.read_csv(uploaded_file, sep='\t', header=0) # Header is row 0
            else:
                df = pd.read_csv(uploaded_file, sep=separator_f6, header=0) # Header is row 0
            
            # Ask user to select the identifier column
            all_columns = df.columns.tolist()
            id_columns = st.multiselect(
                "Pilih semua kolom yang merupakan **identifier** (bukan kolom tanggal)",
                all_columns,
                default=[all_columns[0]] if all_columns else [],
                help="Pilih kolom seperti 'Kode', 'Nama Komoditas', 'Keterangan', dll.",
                key="f6_id_cols_select" # Changed key to avoid conflict
            )

            if not id_columns:
                st.warning("⚠️ Harap pilih setidaknya satu kolom identifier untuk melanjutkan.")
                st.stop()

            # Melt the dataframe
            df_long = df.melt(id_vars=id_columns, var_name="Tanggal_str", value_name="Harga_str")

            # Create a single 'Komoditas' column for consistency, handling single or multiple identifiers
            if len(id_columns) > 1:
                df_long['Komoditas'] = df_long[id_columns].astype(str).agg(' - '.join, axis=1)
            else:
                df_long = df_long.rename(columns={id_columns[0]: 'Komoditas'})

            # Convert 'Tanggal' with user-provided format
            df_long["Tanggal"] = pd.to_datetime(df_long["Tanggal_str"], format=date_format_f6, errors="coerce")
            failed_dates_mask = df_long['Tanggal'].isnull()
            failed_dates_count = failed_dates_mask.sum()
            if failed_dates_count > 0:
                # Show a specific example of a header that failed to parse
                example_failed_date = df_long.loc[failed_dates_mask, 'Tanggal_str'].iloc[0]
                st.error(
                    f"❌ {failed_dates_count} dari {len(df_long)} tanggal di header gagal diproses. "
                    f"Baris-baris ini akan diabaikan.\n\n"
                    f"**Contoh header yang gagal:** `{example_failed_date}`\n\n"
                    f"**Pastikan 'Format Tanggal di Header' Anda (`{date_format_f6}`) sudah benar.**\n\n"
                    f"Lihat panduan format tanggal untuk menemukan kode yang tepat."
                )

            # Clean and convert 'Harga'
            df_long['Harga'] = (df_long['Harga_str'].astype(str)
                                 .str.replace('.', '', regex=False)
                                 .str.replace(',', '.', regex=False)
                                 .str.replace(' ', '', regex=False))
            df_long['Harga'] = pd.to_numeric(df_long['Harga'], errors='coerce')
            failed_prices_mask = df_long['Harga'].isnull() & df_long['Harga_str'].notna()
            failed_prices_count = failed_prices_mask.sum()
            if failed_prices_count > 0:
                example_failed_price = df_long.loc[failed_prices_mask, 'Harga_str'].iloc[0]
                st.warning(f"⚠️ {failed_prices_count} nilai harga gagal diubah menjadi angka dan akan diabaikan. **Contoh nilai yang gagal:** `{example_failed_price}`")

            # Bersihkan NaN
            df_long = df_long.dropna(subset=["Tanggal", "Harga"])
            komoditas_list = df_long['Komoditas'].unique()
            selected_komoditas = st.selectbox("Pilih Komoditas", komoditas_list)

        # Process data if not already in long format (Applies to Format 1, 2, 3)
        if data_format not in [
            "Format 4: CSV Long Format (Tanggal, Komoditas, Harga)",
            "Format 5: Custom Format", # Now Format 5 also produces df_long directly
            "Format 6: CSV dengan Tanggal di Header", # Now Format 6 also produces df_long directly
            "Format 7: SP2KP"
        ]:

            # Show data preview
            st.subheader("👀 Preview Data")
            st.dataframe(df.head())

            # Date column selection
            date_columns = df.columns.tolist()
            date_col = st.selectbox("Pilih kolom tanggal", date_columns)

            # Format tanggal
            df[date_col] = pd.to_datetime(df[date_col], format=date_fmt, errors='coerce')
            df_cleaned = df.dropna(subset=[date_col]).copy()

            # Rename date column to standard name
            df_cleaned = df_cleaned.rename(columns={date_col: 'Tanggal'})

            # Ambil kolom numerik (exclude date and total columns)
            numeric_cols = df_cleaned.columns.drop('Tanggal')
            exclude_keywords = ['total', 'grand', 'sum', 'jumlah']
            numeric_cols = [col for col in numeric_cols if not any(keyword in col.lower() for keyword in exclude_keywords)]

            # Allow user to select which columns to include
            st.subheader("📊 Pilih Kolom Komoditas")
            selected_cols = st.multiselect("Pilih kolom komoditas yang akan dianalisis", numeric_cols, default=numeric_cols)

            if not selected_cols:
                st.warning("⚠️ Pilih minimal satu kolom komoditas!")
                st.stop()

            # Bersihin harga
            for col in selected_cols:
                df_cleaned[col] = (
                    df_cleaned[col]
                    .astype(str)
                    .str.replace('.', '', regex=False)  # hapus titik ribuan
                    .str.replace(',', '.', regex=False)  # ubah koma ke titik
                    .str.replace(' ', '', regex=False)   # hapus spasi
                )
                df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')

            # Reshape jadi long format
            df_long = pd.melt(df_cleaned, id_vars=["Tanggal"], value_vars=selected_cols, var_name="Komoditas", value_name="Harga")
            df_long = df_long.dropna(subset=["Harga"])

            # Dropdown pilih komoditas
            komoditas_list = df_long['Komoditas'].unique()
            selected_komoditas = st.selectbox(
                "Pilih komoditas untuk prediksi:", 
                sorted(komoditas_list), 
                key="generic_komoditas_select"
            )

    except Exception as e:
        st.error(f"❌ Gagal proses data: {e}")
        st.info("💡 Tips: Pastikan format file dan pengaturan yang dipilih sesuai dengan dataset Anda")

# Pilihan model & forecast horizon
col1, col2 = st.columns(2)
with col1:
    model_type = st.selectbox("🧠 Pilih Model", ["XGBoost", "RandomForest", "Prophet"])
with col2:
    forecast_horizon = st.slider("⏳ Rentang bulan prediksi: ", 1, 12, 6)

    forecast_output_granularity = st.radio(
        "📅 Format tampilan hasil prediksi:",
        ["Per Hari", "Per Bulan"],
        horizontal=True
    )

# EDA Options
eda_col1, eda_col2 = st.columns(2)

with eda_col1:
    plot_style = st.selectbox(
        "📈 Pilih Style Plot:",
        ["Subplot Grid (Multiple)", "Individual Plots (Separate)", "Single Combined Plot"]
        )

with eda_col2:
    show_statistics = st.checkbox("📋 Tampilkan Statistik", value=True)

# EDA Button
if st.button("🔍 Jalankan EDA"):
    if df_long is not None and not df_long.empty:
        st.subheader("📊 Exploratory Data Analysis (EDA)")

        if show_statistics:
            st.write("#### 📈 Statistik Deskriptif")
            pivot_df = df_long.pivot_table(index='Tanggal', columns='Komoditas', values='Harga', aggfunc='mean')
            
            desc_df = pivot_df.describe().transpose()
            for col in ['mean', 'std', 'min', 'max', '25%', '50%', '75%']:
                if col in desc_df.columns:
                    desc_df[col] = desc_df[col].apply(lambda x: f'Rp {x:,.2f}' if pd.notna(x) else '-')
            
            st.dataframe(desc_df)


        st.write("#### 📉 Time Series Harga per Komoditas")
        komoditas_list = df_long['Komoditas'].unique()

        if plot_style == "Individual Plots (Separate)":
            # Create individual plots for each commodity (like your example)
            fig, axes = plt.subplots(nrows=len(komoditas_list), ncols=1, figsize=(14, 3*len(komoditas_list)))

            # Handle single commodity case
            if len(komoditas_list) == 1:
                axes = [axes]

            for i, komoditas in enumerate(komoditas_list):
                data_subset = df_long[df_long['Komoditas'] == komoditas].sort_values('Tanggal')

                axes[i].plot(data_subset['Tanggal'], data_subset['Harga'], linewidth=2, alpha=0.8)
                axes[i].set_title(f'{komoditas}', fontsize=12, fontweight='bold', loc='right')
                axes[i].set_ylabel('Harga', fontsize=10)
                axes[i].grid(True, alpha=0.3)
                axes[i].tick_params(axis='x', rotation=0, labelsize=9)
                axes[i].tick_params(axis='y', labelsize=9)

                axes[i].yaxis.set_major_formatter(currency_fmt)

                if i < len(komoditas_list) - 1:
                    axes[i].set_xticklabels([])
                else:
                    axes[i].set_xlabel('Tanggal', fontsize=10)

            plt.tight_layout()
            st.pyplot(fig)

        elif plot_style == "Single Combined Plot":
            # All commodities in one plot
            fig, ax = plt.subplots(figsize=(14, 8))

            colors = plt.cm.Set3(np.linspace(0, 1, len(komoditas_list)))

            for i, komoditas in enumerate(komoditas_list):
                data_subset = df_long[df_long['Komoditas'] == komoditas].sort_values('Tanggal')
                ax.plot(data_subset['Tanggal'], data_subset['Harga'],
                                 label=komoditas, linewidth=2, color=colors[i], alpha=0.8)

            ax.set_title('Perbandingan Harga Semua Komoditas', fontsize=14, fontweight='bold')
            ax.set_xlabel('Tanggal', fontsize=12)
            ax.set_ylabel('Harga', fontsize=12)
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis='x', rotation=45)
            # Apply the new currency formatter
            ax.yaxis.set_major_formatter(currency_fmt)

            plt.tight_layout()
            st.pyplot(fig)

        else:  # Subplot Grid (Multiple)
            # Original subplot grid style
            n_plots = len(komoditas_list)
            n_cols = min(3, n_plots)
            n_rows = (n_plots + n_cols - 1) // n_cols

            fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(6*n_cols, 4*n_rows))

            if n_plots == 1:
                axes = [axes]
            elif n_rows == 1:
                axes = axes if n_cols > 1 else [axes]
            else:
                axes = axes.flatten()

            for i, komoditas in enumerate(komoditas_list):
                data_subset = df_long[df_long['Komoditas'] == komoditas].sort_values('Tanggal')

                axes[i].plot(data_subset['Tanggal'], data_subset['Harga'], linewidth=2, marker='o', markersize=3)
                axes[i].set_title(f'{komoditas}', fontsize=12, fontweight='bold')
                axes[i].set_xlabel('Tanggal', fontsize=10)
                axes[i].set_ylabel('Harga', fontsize=10)
                axes[i].grid(True, alpha=0.3)
                axes[i].tick_params(axis='x', rotation=45, labelsize=8)
                axes[i].tick_params(axis='y', labelsize=8)

                # Apply the new currency formatter
                axes[i].yaxis.set_major_formatter(currency_fmt)

            # Remove empty subplots
            for j in range(n_plots, len(axes)):
                fig.delaxes(axes[j])

            plt.tight_layout(pad=3.0)
            st.pyplot(fig)

        # Correlation heatmap (no price formatting needed here, it's correlations)
        st.write("#### 🔥 Korelasi Antar Komoditas")
        correlation_matrix = pivot_df.corr()
        fig_corr, ax_corr = plt.subplots(figsize=(12, 10))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", ax=ax_corr)
        ax_corr.set_title('Correlation Matrix of Commodity Prices')
        st.pyplot(fig_corr)

        # Price distribution
        st.write("#### 📊 Distribusi Harga")
        fig_dist, ax_dist = plt.subplots(figsize=(12, 6))
        for komoditas in komoditas_list:
            data_subset = df_long[df_long['Komoditas'] == komoditas]
            sns.histplot(data_subset['Harga'], kde=True, label=komoditas, ax=ax_dist) # Use histplot for better visuals
        ax_dist.set_xlabel('Harga')
        ax_dist.set_ylabel('Frequency')
        ax_dist.set_title('Price Distribution by Commodity')
        ax_dist.legend()
        # Apply the new currency formatter for x-axis
        ax_dist.xaxis.set_major_formatter(currency_fmt)
        st.pyplot(fig_dist)

    else:
        st.warning("⚠️ Upload dan proses data terlebih dahulu untuk melakukan EDA!")

# Feature Engineering Analysis Section (as a separate expander)
if df_long is not None and not df_long.empty:
    with st.expander("🛠️ Lihat Analisis Fitur (Feature Engineering)", expanded=False):
        st.write("Visualisasi fitur yang dibuat untuk model.")

        # Initialize variables
        provinsi_for_features = None
        komoditas_for_features = None
        df_komoditas = None

        # --- LOGIC FOR SP2KP FORMAT (with province selection) ---
        if 'Provinsi' in df_long.columns:
            use_prediction_selection = st.checkbox(
                "Gunakan pilihan yang sama dengan prediksi",
                value=True,
                help=f"Jika dicentang, analisis fitur akan menggunakan pilihan utama: {selected_provinsi} & {selected_komoditas}."
            )

            if use_prediction_selection:
                provinsi_for_features = selected_provinsi
                komoditas_for_features = selected_komoditas
                st.info(f"Analisis fitur ditampilkan untuk **{komoditas_for_features}** di **{provinsi_for_features}**.")
            else:
                st.write("Pilih data kustom untuk analisis fitur:")
                col1_feat, col2_feat = st.columns(2)
                with col1_feat:
                    all_provinsi_list = sorted(df_long["Provinsi"].unique())
                    # Safely find the index of the pre-selected province
                    try:
                        prov_index = all_provinsi_list.index(selected_provinsi)
                    except (ValueError, NameError):
                        prov_index = 0
                    provinsi_for_features = st.selectbox(
                        "Pilih Provinsi:",
                        all_provinsi_list,
                        index=prov_index,
                        key="feature_provinsi_select"
                    )
                with col2_feat:
                    komoditas_in_prov = sorted(df_long[df_long["Provinsi"] == provinsi_for_features]["Komoditas"].unique())
                    # Safely find the index of the pre-selected commodity
                    try:
                        kom_index = komoditas_in_prov.index(selected_komoditas)
                    except (ValueError, NameError):
                        kom_index = 0
                    komoditas_for_features = st.selectbox(
                        "Pilih Komoditas:",
                        komoditas_in_prov,
                        index=kom_index,
                        key="feature_komoditas_select"
                    )
            
            # Filter data based on province and commodity
            if provinsi_for_features and komoditas_for_features:
                df_komoditas = df_long[
                    (df_long['Provinsi'] == provinsi_for_features) &
                    (df_long['Komoditas'] == komoditas_for_features)
                ].copy()
        else:
            komoditas_list = df_long['Komoditas'].unique()
            komoditas_for_features = st.selectbox(
                "Pilih Komoditas untuk melihat visualisasi fitur:",
                komoditas_list,
                index=0,
                key="feature_komoditas_select_generic"
            )
            # Filter data based on commodity only
            if komoditas_for_features:
                df_komoditas = df_long[df_long['Komoditas'] == komoditas_for_features].copy()

        if df_komoditas is not None and not df_komoditas.empty:
            df_komoditas = df_komoditas.sort_values('Tanggal')
            
            # Determine the title suffix based on whether a province was selected
            title_suffix = f" untuk {komoditas_for_features}"
            if provinsi_for_features:
                title_suffix += f" di {provinsi_for_features}"

            # 1. Create and Visualize Rolling Features
            st.write("#### 🌀 Fitur Rolling Mean")
            st.write("Fitur ini membantu model memahami tren dan volatilitas harga dengan menghaluskan data.")
            df_rolling = create_rolling_features(df_komoditas.copy(), windows=[7, 30])
            
            fig_roll, ax_roll = plt.subplots(figsize=(12, 6))
            ax_roll.plot(df_rolling['Tanggal'], df_rolling['Harga'], label='Harga Aktual', alpha=0.8, color='blue')
            if 'Harga_rolling_mean_7' in df_rolling.columns:
                ax_roll.plot(df_rolling['Tanggal'], df_rolling['Harga_rolling_mean_7'], label='Rolling Mean (7 hari)', linestyle='--', color='orange')
            if 'Harga_rolling_mean_30' in df_rolling.columns:
                ax_roll.plot(df_rolling['Tanggal'], df_rolling['Harga_rolling_mean_30'], label='Rolling Mean (30 hari)', linestyle=':', color='green')
            ax_roll.set_title(f'Harga vs Rolling Mean{title_suffix}')
            ax_roll.set_xlabel('Tanggal')
            ax_roll.set_ylabel('Harga')
            ax_roll.legend()
            ax_roll.grid(True, alpha=0.3)
            ax_roll.yaxis.set_major_formatter(currency_fmt)
            st.pyplot(fig_roll)

            # 2. Create and Visualize Lag Features
            st.write("#### 🕒 Fitur Lag (Keterlambatan)")
            st.write("Fitur ini membantu model melihat hubungan harga hari ini dengan harga di hari-hari sebelumnya (autokorelasi).")
            df_lag = create_lag_features(df_komoditas.copy(), n_lags=3)
            df_lag.dropna(inplace=True)
            if not df_lag.empty:
                fig_lag, ax_lag = plt.subplots(figsize=(8, 6))
                sns.regplot(x='Harga_lag1', y='Harga', data=df_lag, ax=ax_lag, scatter_kws={'alpha': 0.5})
                ax_lag.set_title(f'Autokorelasi: Harga vs Harga Hari Sebelumnya (Lag 1){title_suffix}')
                ax_lag.set_xlabel('Harga (t-1)')
                ax_lag.set_ylabel('Harga (t)')
                ax_lag.grid(True, alpha=0.3)
                ax_lag.xaxis.set_major_formatter(currency_fmt)
                ax_lag.yaxis.set_major_formatter(currency_fmt)
                st.pyplot(fig_lag)
            else:
                st.info("Tidak cukup data setelah membuat fitur lag untuk visualisasi.")

            # 3. Create and Visualize Date Features
            st.write("#### 📅 Fitur Berbasis Tanggal")
            st.write("Fitur ini membantu model menangkap pola musiman (bulanan, kuartalan).")
            df_date = create_date_features(df_komoditas.copy())
            
            fig_date, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            sns.boxplot(x='month', y='Harga', data=df_date, ax=ax1)
            ax1.set_title(f'Distribusi Harga per Bulan{title_suffix}')
            ax1.set_xlabel('Bulan')
            ax1.set_ylabel('Harga')
            ax1.yaxis.set_major_formatter(currency_fmt)

            sns.boxplot(x='quarter', y='Harga', data=df_date, ax=ax2)
            ax2.set_title(f'Distribusi Harga per Kuartal{title_suffix}')
            ax2.set_xlabel('Kuartal')
            ax2.set_ylabel('Harga')
            ax2.yaxis.set_major_formatter(currency_fmt)

            plt.tight_layout()
            st.pyplot(fig_date)
        else:
            st.warning("Tidak ada data yang tersedia untuk kombinasi yang dipilih.")

# Prediction Button
if st.button("🔮 Jalankan Prediksi"):
    st.session_state.prediction_results = None # Reset hasil setiap kali tombol ditekan
    if uploaded_file and selected_komoditas and df_long is not None and not df_long.empty:
        try:
            spinner_text = f"🔄 Melatih model {model_type} dan melakukan fine-tuning hyperparameter... Ini mungkin butuh waktu lebih lama."
            with st.spinner(spinner_text):
                # --- FIX: Prepare data for prediction universally ---
                # This logic now works for ALL data formats by correctly filtering the data.
                if data_format == "Format 7: SP2KP" and 'df_filtered' in locals():
                    data_for_prediction = df_filtered
                else:
                    data_for_prediction = df_long[df_long['Komoditas'] == selected_komoditas].copy()

                if data_for_prediction.empty:
                    st.error(f"Tidak ada data yang ditemukan untuk komoditas '{selected_komoditas}' dengan filter yang dipilih. Prediksi dibatalkan.")
                    st.stop()

                fig, rmse, mae, mape, forecast_table = train_and_predict(data_for_prediction, selected_komoditas, model_type, forecast_horizon)

            # Simpan semua hasil ke session state agar tidak hilang saat rerun
            st.session_state.prediction_results = {
                "fig": fig,
                "rmse": rmse,
                "mae": mae,
                "mape": mape, # Simpan MAPE agar bisa ditampilkan
                "forecast_table": forecast_table,
                "selected_komoditas": selected_komoditas,
                "model_type": model_type,
                "selected_provinsi": selected_provinsi if 'selected_provinsi' in locals() else None,
                "data_format": data_format,
                "granularity": forecast_output_granularity
            }
            
            # --- Revisi tampilan default grafik: hanya 7 hari prediksi pertama ---


        except Exception as e:
            st.error(f"❌ Terjadi kesalahan saat melakukan prediksi: {e}")
            st.info("💡 Pastikan data yang dipilih cukup dan bersih untuk prediksi.")
    else:
        st.warning("⚠️ Upload dan proses data, lalu pilih komoditas dan model untuk menjalankan prediksi!")

# --- Tampilkan Hasil Prediksi (jika ada di session state) ---
if st.session_state.prediction_results:
    results = st.session_state.prediction_results
    
    st.subheader("📈 Hasil Prediksi")
    col1, col2, col3 = st.columns(3) #mark 
    with col1:
        st.metric("📊 RMSE", f"{results['rmse']:,.2f}")
    with col2:
        st.metric("📈 MAE", f"{results['mae']:,.2f}")

    forecast_df = results['forecast_table'].copy()
    granularity = results.get('granularity', 'Per Hari')

    if granularity == "Per Bulan":
        # Buat agregasi per bulan
        forecast_df['Bulan'] = forecast_df['Tanggal'].dt.to_period('M')
        df_monthly = forecast_df.groupby('Bulan')['Forecast'].mean().reset_index()
        df_monthly['Bulan'] = df_monthly['Bulan'].dt.to_timestamp()

        fig_granular = px.line(
            df_monthly,
            x='Bulan',
            y='Forecast',
            title=f"Prediksi Rata-Rata Harga Bulanan: {results['selected_komoditas']} - {results['selected_provinsi']}",
            markers=True,
            labels={'Forecast': 'Harga (Rp)'}
        )
    else:
        forecast_daily = expand_monthly_to_daily(forecast_df)
        # harian tanpa ageregasi 
        fig_granular = px.line(
            forecast_daily,
            x='Tanggal',
            y='Forecast',
            title=f"Prediksi Harga Harian: {results['selected_komoditas']} - {results['selected_provinsi']}",
            markers=True,
            labels={'Forecast': 'Harga (Rp)'}
        )

    fig_granular.update_layout(
        hovermode="x unified",
        template="plotly_white",
        yaxis_tickprefix="Rp ",
        yaxis_tickformat=",.0f"
    )


    st.plotly_chart(fig_granular, use_container_width=True, key="final_forecast_plot")

    st.subheader("📋 Tabel Forecast")
    forecast_display = results['forecast_table'].copy()
    forecast_display['Tanggal'] = forecast_display['Tanggal'].dt.strftime('%Y-%m-%d')
    forecast_display['Forecast'] = forecast_display['Forecast'].apply(lambda x: f'Rp {x:,.2f}')
    st.dataframe(forecast_display, use_container_width=True)

    csv = forecast_display.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Tabel Forecast (CSV)",
        data=csv,
        file_name=f"forecast_{results['selected_komoditas']}_{results['model_type']}.csv",
        mime="text/csv",
    )
    info_text = "<p style='text-align: center;'>ℹ️ Setiap prediksi dijalankan dengan proses fine-tuning hyperparameter (Grid Search) untuk mencari model terbaik berdasarkan data yang Anda pilih. ℹ️</p>"
    st.markdown(info_text, unsafe_allow_html=True)

    # --- PETA HASIL PREDIKSI ---
    # Tampilkan peta hanya jika geojson ada DAN format data saat prediksi adalah SP2KP
    if geojson_kabkota_data and results['data_format'] == "Format 7: SP2KP":
        selected_provinsi_res = results['selected_provinsi']
        selected_komoditas_res = results['selected_komoditas'] # Ambil komoditas yang dipilih
        forecast_table_res = results['forecast_table']
        
        st.subheader(f"🗺️ Peta Sebaran Prediksi per Kabupaten/Kota di {selected_provinsi_res}")

        # --- LOGIKA BARU: Gunakan rata-rata historis per kabupaten untuk pewarnaan ---
        # 1. Filter data untuk provinsi DAN komoditas yang spesifik
        df_provinsi_data = df_long[
            (df_long['Provinsi'] == selected_provinsi_res) &
            (df_long['Komoditas'] == selected_komoditas_res)
        ]
        # 2. Hitung rata-rata harga historis untuk setiap kabupaten di provinsi terpilih
        df_kab_avg = df_provinsi_data.groupby('kab_normalized')['Harga'].mean().reset_index()
        df_kab_avg = df_kab_avg.rename(columns={'Harga': 'RataRataHargaHistoris'})

        # --- FIX: Handle kabupaten/kota yang tidak punya data (N/A) ---
        # a. Hitung rata-rata historis untuk seluruh provinsi sebagai nilai default (sekarang sudah benar terfilter)
        provincial_hist_avg = df_provinsi_data['Harga'].mean() if not df_provinsi_data.empty else 0
        
        # b. Dapatkan semua kab/kota di provinsi tersebut dari GeoJSON
        norm_prov_name = normalize_province_name(selected_provinsi_res)
        all_kab_in_prov_geojson = {
        f['properties']['kab_normalized'].upper().replace("KAB. ", "").replace("KOTA ", "").strip()
        for f in geojson_kabkota_data['features']
        if f['properties'].get('prov_normalized') == norm_prov_name
        }

        # Normalisasi kab_normalized agar cocok dengan GeoJSON
        df_kab_avg["kab_normalized"] = (
            df_kab_avg["kab_normalized"]
            .str.upper()
            .str.replace("KAB. ", "", regex=False)
            .str.replace("KOTA ", "", regex=False)
            .str.strip()
        )

        kab_with_data = set(df_kab_avg['kab_normalized'])
        missing_kab = all_kab_in_prov_geojson - kab_with_data

        # d. Tambahkan kab/kota yang hilang ke dataframe peta dengan nilai rata-rata provinsi
        if missing_kab:
            missing_kab_df = pd.DataFrame({'kab_normalized': list(missing_kab), 'RataRataHargaHistoris': provincial_hist_avg})
            df_kab_avg = pd.concat([df_kab_avg, missing_kab_df], ignore_index=True)

        # 2. Dapatkan nilai prediksi tunggal untuk provinsi
        avg_pred_price = forecast_table_res['Forecast'].mean()
        start_date = df_provinsi_data['Tanggal'].min().strftime('%d %B %Y')
        end_date = df_provinsi_data['Tanggal'].max().strftime('%d %B %Y')
        n_records = len(df_provinsi_data)

                 
        mape = results.get('mape', None)  # Ambil nilai MAPE dari session_state kalau tersedia

        st.markdown(f"""
        🗺️ **Interpretasi Peta Prediksi**
        - Peta menunjukkan **rata-rata harga historis** per kabupaten/kota di **{selected_provinsi_res}** untuk komoditas **{selected_komoditas}**.
        - List wilayah yang tidak memiliki data historis: **{', '.join(missing_kab)}**
        - Wilayah tanpa data diestimasi dengan **rata-rata provinsi**.
        - Prediksi menggunakan model **{model_type}** dengan horizon **{forecast_horizon} bulan**.
        - Data historis berasal dari periode **{start_date} s.d. {end_date}** (**{n_records}** data).
        - Nilai prediksi rata-rata provinsi: **{currency_formatter(avg_pred_price, None)}**  
        {"- Tingkat kepercayaan model (MAPE): **{:.2f}%**".format(mape) if mape is not None else ""}
        """)
        
        # 3. Siapkan data untuk tooltip di GeoJSON
        hist_avg_map = df_kab_avg.set_index('kab_normalized')['RataRataHargaHistoris'].to_dict()
        
        # --- NEW: Pre-calculate forecast trend details for the conclusion ---
        conclusion_text = "Tidak ada data prediksi"
        if not forecast_table_res.empty:
            # Expand monthly forecast to daily for more granular insights
            daily_forecast_table = expand_monthly_to_daily(forecast_table_res)
            
            if not daily_forecast_table.empty:
                first_pred = daily_forecast_table['Forecast'].iloc[0]
                peak_price = daily_forecast_table['Forecast'].max()
                trough_price = daily_forecast_table['Forecast'].min()
                
                peak_date = daily_forecast_table.loc[daily_forecast_table['Forecast'].idxmax()]['Tanggal']
                trough_date = daily_forecast_table.loc[daily_forecast_table['Forecast'].idxmin()]['Tanggal']
                start_date_pred = daily_forecast_table['Tanggal'].iloc[0]
                
                # Add 1 to be more intuitive (e.g., "in 1 day" instead of "in 0 days")
                days_to_peak = (peak_date - start_date_pred).days + 1
                days_to_trough = (trough_date - start_date_pred).days + 1

                # Check for stability first
                stability_threshold = 0.05 # 5% relative range is considered stable
                relative_range = (peak_price - trough_price) / first_pred if first_pred > 0 else 0
                if relative_range < stability_threshold:
                    # --- NEW: Find how long it stays stable ---
                    stable_band_upper = first_pred * (1 + stability_threshold / 2)
                    stable_band_lower = first_pred * (1 - stability_threshold / 2)
                    
                    # Find the first day the price breaks the stability band, starting from the second day
                    break_day_index = -1
                    for i in range(1, len(daily_forecast_table)):
                        price = daily_forecast_table['Forecast'].iloc[i]
                        if not (stable_band_lower <= price <= stable_band_upper):
                            break_day_index = i
                            break
                            
                    if break_day_index != -1:
                        conclusion_text = f"Stabil hingga hari ke-{break_day_index} ➖"
                    else:
                        conclusion_text = f"Cenderung Stabil selama {len(daily_forecast_table)} hari ➖"
                elif days_to_peak == 1 and days_to_trough > 1:
                    conclusion_text = f"Turun dari puncak, lembah dalam {days_to_trough} hari 📉"
                elif days_to_trough == 1 and days_to_peak > 1:
                    conclusion_text = f"Naik dari lembah, puncak dalam {days_to_peak} hari 📈"
                elif days_to_peak < days_to_trough:
                    conclusion_text = f"Naik, puncak dalam {days_to_peak} hari 📈"
                else: # days_to_trough <= days_to_peak
                    conclusion_text = f"Turun, lembah dalam {days_to_trough} hari 📉"

        for f in geojson_kabkota_data["features"]:
            # Reset properties for each run to avoid stale data
            f['properties']['harga_pred_display'] = "Tidak Diprediksi"
            f['properties']['harga_hist_display'] = "-"
            f['properties']['kesimpulan'] = "-"

            # Cek apakah fitur ini ada di provinsi yang dipilih
            if f['properties'].get('prov_normalized') == normalize_province_name(selected_provinsi_res):
                f['properties']['harga_pred_display'] = f"{currency_formatter(avg_pred_price, None)} (Prediksi Provinsi)"
                
                # --- NEW: Assign the pre-calculated conclusion ---
                f['properties']['kesimpulan'] = conclusion_text

                kab_norm = f['properties'].get('kab_normalized')
                hist_avg = hist_avg_map.get(kab_norm) # Sekarang seharusnya selalu ada nilai
                if hist_avg:
                    # Bedakan tooltip untuk data asli vs data rata-rata provinsi
                    is_imputed = kab_norm in missing_kab if 'missing_kab' in locals() else False
                    if is_imputed:
                        f['properties']['harga_hist_display'] = f"{currency_formatter(df_filtered['Harga'].mean(), None)} (Rata-rata Provinsi)"
                    else:
                        f['properties']['harga_hist_display'] = f"{currency_formatter(hist_avg, None)} (Historis Kab.)"
                else:
                    f['properties']['harga_hist_display'] = "N/A"

        # 5. Buat Tooltip
        # --- Create the map and choropleth for kabupaten/kota prediction map ---
        m_pred = folium.Map(location=[-2.5, 117], zoom_start=6, tiles="CartoDB positron")
        cp_pred = folium.Choropleth(
            geo_data=geojson_kabkota_data,
            data=df_kab_avg,
            columns=['kab_normalized', 'RataRataHargaHistoris'],
            key_on='feature.properties.kab_normalized',
            fill_color='YlOrRd',
            fill_opacity=0.8,
            line_opacity=0.3,
            legend_name=f'Rata-rata Harga Historis per Kabupaten/Kota',
            highlight=True,
            nan_fill_color="white",
            nan_fill_opacity=0.0
        )
        cp_pred.add_to(m_pred)

        folium.GeoJsonTooltip(
            ['kabkot_id', 'name', 'prov_name', 'harga_hist_display', 'harga_pred_display', 'kesimpulan'], 
            aliases=['ID:', 'Kabupaten/Kota:', 'Provinsi:', 'Rata-rata Historis:', 'Prediksi Provinsi:', 'Kesimpulan:'],
            style=(
                "background-color: white; color: #333333; font-family: arial; font-size: 12px; padding: 10px;"
            )
        ).add_to(cp_pred.geojson)

        # --- FIX: Auto-zoom to encompass all kab/kota in the predicted province ---
        if 'selected_provinsi' in results and results['selected_provinsi']:
            norm_prov_name = normalize_province_name(results['selected_provinsi'])
            
            # 1. Collect all features (geometries) for the selected province
            province_features = {
                "type": "FeatureCollection",
                "features": [
                    f for f in geojson_kabkota_data['features']
                    if f['properties'].get('prov_normalized') == norm_prov_name
                ]
            }
            
            # 2. If we found features, calculate the bounding box for all of them
            if province_features["features"]:
                bounds = folium.GeoJson(province_features).get_bounds()
                m_pred.fit_bounds(bounds)

        # Now, render the fully configured map
        st_folium(m_pred, use_container_width=True, returned_objects=[])

        # Salin objek hasil prediksi
        fig_all = results['fig']

        # Tombol untuk tampilkan full horizon
        with st.expander("🔎 Lihat Seluruh Rentang Prediksi berdasarkan pola"):
            st.plotly_chart(fig_all, use_container_width=True, key="full_forecast_chart")
        

# # --- Twitter Mini Feed: Komoditas & Provinsi ---
# Catatan : API Twitter /X tidak lagi gratis, jadi bagian ini hanya untuk referensi
# import datetime

# # Waktu UTC sekarang
# now_utc = datetime.datetime.now(datetime.timezone.utc)

# # Hitung 7 hari lalu
# seven_days_ago = now_utc - datetime.timedelta(days=7)

# # start_time: minimal 7 hari lalu, maksimal sekarang - 1 menit
# start_time = max(seven_days_ago, now_utc - datetime.timedelta(minutes=1))

# # end_time: minimal 10 detik sebelum sekarang
# end_time = now_utc - datetime.timedelta(seconds=10)

# # Pastikan dalam format ISO 8601 UTC (Z)
# start_time_str = start_time.isoformat().replace("+00:00", "Z")
# end_time_str = end_time.isoformat().replace("+00:00", "Z")

# # Compose query safely
# if hasattr(st.session_state, 'prediction_results') and st.session_state.prediction_results:
#     results = st.session_state.prediction_results
#     query_terms = []
#     if results.get('selected_komoditas'):
#         query_terms.append(str(results['selected_komoditas']))
#     if results.get('selected_provinsi'):
#         query_terms.append(str(results['selected_provinsi']))
#     query_terms += ['harga', 'komoditas']
#     query = ' '.join(query_terms) + ' lang:id -is:retweet'
# else:
#     query = 'harga komoditas lang:id -is:retweet'

# @st.cache_data(ttl=900)  # cache 15 menit
# def get_tweets():
#     return client.search_recent_tweets(
#         query=query,
#         tweet_fields=["created_at", "author_id", "text"],
#         expansions=["author_id"],
#         max_results=10,  # min 10, max 100
#         start_time=start_time_str,
#         end_time=end_time_str
#     )

# # Tombol refresh feed
# refresh = st.button("🔄 Refresh Feed")

# try:
#     if refresh:
#         st.cache_data.clear()  # hapus cache biar ambil data baru

#     response = get_tweets()
#     users = {u["id"]: u for u in getattr(response, "includes", {}).get("users", [])}

#     st.info("⚠️ Twitter/X API punya batas bulanan (100 post/bulan untuk free tier) dan batas per menit/jam. Sekarang hanya ambil 1 tweet per request untuk hemat kuota.")

#     if response.data:
#         for tweet in response.data:
#             user = users.get(tweet.author_id)
#             username = getattr(user, 'username', "unknown")
#             displayname = getattr(user, 'name', "unknown")
#             created_at = tweet.created_at.strftime('%d %b %Y %H:%M') if hasattr(tweet, 'created_at') else ""
#             tweet_url = f"https://twitter.com/{username}/status/{tweet.id}"

#             st.markdown(f"""
#             <div style='border:1px solid #eee; border-radius:8px; padding:10px; margin-bottom:10px; background:#fafbfc;'>
#                 <b>🧑‍💼 <a href='https://twitter.com/{username}' target='_blank'>{displayname}</a></b> 
#                 <span style='color:#888;'>@{username} · {created_at}</span><br>
#                 <span style='font-size:15px;'>{tweet.text}</span><br>
#                 <a href='{tweet_url}' target='_blank' style='font-size:12px;color:#1da1f2;'>Lihat di Twitter</a>
#             </div>
#             """, unsafe_allow_html=True)
#     else:
#         st.info("Tidak ada tweet relevan minggu ini tentang harga komoditas di wilayah ini.")

# except Exception as e:
#     if "429" in str(e) or getattr(getattr(e, "response", None), "status_code", None) == 429:
#         st.warning("🚦 Rate limit Twitter API tercapai (429 Too Many Requests). Menampilkan data terakhir yang tersimpan...")
#         with st.expander("Lihat detail error teknis"):
#             st.error(f"Detail error: {e}")
#     else:
#         st.warning("⚠️ Feed Twitter tidak dapat dimuat.")
#         with st.expander("Lihat detail error teknis"):
#             st.error(f"Gagal mengambil data Twitter: {e}")

# Footer
st.markdown("---", unsafe_allow_html=True)

# # Custom CSS for footer with Kemendag background (cleaned)
footer_css = """
<style>
    .footer-hero {
      position: relative;
      width: 100%;
      height: 360px;
      margin-top: 30px;
      overflow: hidden;
      border-radius: 16px;
      font-family: 'Segoe UI', sans-serif;
    }
    .footer-hero::before {
      content: "";
      background: url('https://satudata.kemendag.go.id/depan/images/bg-hero2.jpg') center center / cover no-repeat;
      position: absolute;
      top: 0; left: 0;
      width: 100%; height: 100%;
      z-index: 0;
      opacity: 0.5;
    }
    .footer-hero video {
      position: absolute;
      top: 0; left: 0;
      width: 100%; height: 100%;
      object-fit: cover;
      z-index: 0;
      opacity: 0.4;
      transition: opacity 0.5s ease-in-out;
    }
    .footer-hero-content {
      position: relative;
      z-index: 1;
      padding: 40px 20px;
      color: white;
      text-align: center;
    }
    .footer-hero-content h1 {
      font-size: 28px;
      font-weight: bold;
      margin-bottom: 8px;
      color: #fff;
      text-shadow: 1px 1px 3px rgba(0,0,0,0.6);
    }
    .footer-hero-content p {
      font-size: 16px;
      color: #e0e0e0;
    }
    .footer-hero .social-icons img {
      width: 36px;
      margin: 10px 8px 0;
      filter: drop-shadow(0 0 2px white);
      transition: transform 0.2s ease;
    }
    .footer-hero .social-icons img:hover {
      transform: scale(1.2);
    }
</style>
"""
st.markdown(footer_css, unsafe_allow_html=True)

footer_html = """
<div class="footer-hero">
  <video autoplay muted loop playsinline>
    <source src="https://satudata.kemendag.go.id/depan/video/beranda-hero.webm" type="video/webm">
  </video>
  <div class="footer-hero-content">
    <h1>#AyoDagang</h1>
    <div class="custom-footer">
      <a href="https://satudata.kemendag.go.id/">
        <img src="https://satudata.kemendag.go.id/brand/logo/footer-light.svg" class="main-logo" alt="Satu Data Affiliated Logo">
      </a>
      <br>
      <p>Jl. M. I. Ridwan Rais No. 5, Gambir, Kecamatan Gambir, Kota Jakarta Pusat, 
         Daerah Khusus Ibukota Jakarta 10110, Indonesia</p>
      <p>Created by <b>Afebrio</b> - Kementerian Perdagangan RI</p>
      <div class="social-icons">
        <a href="https://instagram.com/afebrioo" target="_blank">
          <img src="https://img.icons8.com/ios-filled/50/ffffff/instagram-new.png" alt="Instagram"/>
        </a>
        <a href="https://www.linkedin.com/in/afebrioo/" target="_blank">
          <img src="https://img.icons8.com/ios-filled/50/ffffff/linkedin.png" alt="LinkedIn"/>
        </a>
        <a href="https://github.com/afebrioo" target="_blank">
          <img src="https://img.icons8.com/ios-filled/50/ffffff/github.png" alt="GitHub"/>
        </a>
      </div>
    </div>
  </div>
</div>
"""
st.markdown(footer_html, unsafe_allow_html=True)
