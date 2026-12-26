# BlurGuard — Masaüstü Arayüzü ve Uygulama Fazları

## 1. Masaüstü Kontrol Penceresi (`ui/control_window.py`)
- Kompakt PySide6 kontrol paneli (Dark / Light tema ve TR / EN dil desteği).
- **Durum Kartı:** Aktif donanım (`CUDA` / `CPU`), yüklü vektör sayısı, engellenen içerik sayacı, sunucu durumu ve koruma durumu (`Aktif` / `Pasif` / `Duraklatıldı`) + tek tıkla `Duraklat` / `Devam Et` ve sistem tepsisi entegrasyonu.
- **Çoklu Profil Kartları:** Her profilde özel çizimli `ToggleSwitch` (en az 1 açık ve vektörlü profil = `enabled=true`), profil bazlı bulanıklaştırma modu (`Yüz` / `Tümü`), ses engelleme anahtarı, `+ Medya`, `Yeniden İşle`, `Kayıtlı Fotoğraflar` ve `Sil` işlemleri.
- **`+ Yeni Kişi Ekle` Akışı:** Ayrı `QThread` içinde eğitim, iptal desteği ve ön denetim diyalogları.
- **Ayarlar:** Yüz benzerlik eşiği (`%35 - %65`, arka planda `0.35 - 0.65`), önbelleği temizleme ve eklenti klasörü erişimi.

## 2. Uygulama Fazları ve Kabul Kriterleri
1. **Faz 1 — Altyapı, Veritabanı ve AI Motoru:** `requirements.txt`, `config.py`, `core/logger.py`, `core/database.py`, `core/face_engine.py`, `core/image_fetcher.py`. Model `data/models/` altına iner, `CUDAExecutionProvider` veya `CPUExecutionProvider` yüklenir, SQLite WAL modunda tablolar oluşur.
2. **Faz 2 — İki Aşamalı Eğitim Motoru:** `core/trainer.py`. Boş klasörlerde çökmeden anlamlı hata döner; çok yüzlü çapa fotoğrafını atlar; videodan eşleşen yüzleri çıkarıp L2-normalize `(N, 512)` embedding üretir.
3. **Faz 3 — Yerel API ve Masaüstü Arayüzü:** `core/api_server.py`, `ui/control_window.py`, `main.py`. `127.0.0.1:8765/status` geçerli JSON döner; kapanışta zombi süreç kalmaz.
4. **Faz 4 — Tarayıcı Eklentisi ve Uçtan Uca Test:** `extension/`. Brave/Chromium'da paketlenmemiş öğe olarak yüklenir; Google Görseller, YouTube ve sosyal medya akışlarında 0-kare kaydırmayla yalnızca hedef kişiyi blurlar.
