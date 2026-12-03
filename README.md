# SurfaceLab
Dicky Ikhwal | 2126640019 | 1 EA STr-LJ | PENS

## Deployment
1. Ekstrak ZIP, unggah isi folder ke root repository GitHub (jangan unggah ZIP saja).
2. Buka https://share.streamlit.io/ dan hubungkan GitHub.
3. Create app, pilih repository dan branch main, main file path app.py. Pilih Python 3.11 pada Advanced settings. Deploy.
4. Uji Home, Upload JPG/PNG, semua menu evaluasi, histori dan PDF. Atur akses aplikasi untuk dosen.

## Lokal
Python 3.11: `pip install -r requirements.txt` lalu `streamlit run app.py`.

## Catatan
Model asli tidak dilatih ulang. Versi scikit-learn 1.6.1 ditemukan dalam model; versi paket lain dipilih untuk kompatibilitas Python 3.11, belum diuji pada hosting. Dataset asli tidak ada dalam unggahan. Upload gambar tetap tersedia; Dataset Explorer dan contoh segmentasi individual memerlukan file citra/mask sesuai struktur sample_images. Grafik dan CSV evaluasi asli disertakan. Histori hanya selama sesi. Jangan publikasikan dataset tanpa memeriksa lisensi MVTec AD. Jangan gunakan model joblib dari sumber tidak tepercaya.
