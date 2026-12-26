"""
BlurGuard - Çok Dilli Arayüz Çeviri Yöneticisi (ui/i18n.py).

Bu modül; masaüstü arayüzündeki tüm başlık, etiket, buton, tooltip, durum
mesajı, diyalog ve arka plan işçi bildirimlerini Türkçe ('tr') ve İngilizce ('en')
olarak merkezi bir sözlükte tutar. Dil değiştirildiğinde `language_changed`
sinyali yayılarak uygulamanın yeniden başlatılmadan anında güncellenmesini sağlar.
"""

from typing import Any, Optional

from PySide6.QtCore import QObject, Signal

from config import DEFAULT_LANGUAGE, SUPPORTED_LANGUAGES

# Türkçe ve İngilizce çeviri tabloları (anahtar kümeleri birebir aynıdır)
TRANSLATIONS: dict[str, dict[str, str]] = {
    "tr": {
        # --- Üst Başlık ve Canlı Durum ---
        "header.status_active_one": "Aktif · 1 kişi",
        "header.status_active_many": "Aktif · {count} kişi",
        "header.status_loading_model": "Model yükleniyor...",
        "header.status_paused": "Duraklatıldı",
        "header.status_global_paused": "Duraklatıldı · Devam Et",
        "header.btn_pause": "Duraklat",
        "header.btn_resume": "Devam Et",
        "header.btn_pause_disabled_tip": "Duraklatmak için en az bir kişi profili açık olmalıdır",
        "header.status_badge_tip": "Canlı koruma durumu",
        "header.to_tray_tip": "Tepsiye küçült",
        "header.status_toggle_pause_tip": "Tüm korumayı duraklat / devam ettir",
        "header.status_paused_tip": (
            "Tarayıcı eklentisinden duraklatıldı. Sürdürmek için bir anahtarı kapatıp açın."
        ),
        "header.status_inactive": "Pasif",
        "header.theme_to_light_tip": "Aydınlık moda geç",
        "header.theme_to_dark_tip": "Karanlık moda geç",
        "header.lang_tr_tip": "Türkçe arayüz",
        "header.lang_en_tip": "İngilizce arayüz",
        # --- Sistem Tepsisi (System Tray) ---
        "tray.show": "BlurGuard'ı Göster",
        "tray.pause": "Korumayı Duraklat",
        "tray.resume": "Korumayı Devam Et",
        "tray.quit": "Tamamen Çıkış",
        "tray.minimized_notice_title": "BlurGuard",
        "tray.minimized_notice_body": (
            "BlurGuard arka planda çalışmaya devam ediyor. Tamamen kapatmak için sağ alttaki simgeye sağ tıklayın."
        ),
        # --- Profiller Bölümü ve Kartlar ---
        "profiles.section_title": "Kişi Profilleri",
        "profiles.search_placeholder": "Kişi ara...",
        "profiles.search_clear_tip": "Aramayı temizle",
        "profiles.search_no_results": "Eşleşen kişi bulunamadı",
        "profiles.add_btn": "+ Yeni Kişi Ekle",
        "profiles.add_btn_tip": "Yeni bir kişi profili oluşturup fotoğraf/video ekleyin.",
        "profiles.empty_title": "Henüz kayıtlı kişi profili yok",
        "profiles.empty_subtitle": "Koruma başlatmak için '+ Yeni Kişi Ekle' butonunu kullanın.",
        "card.meta": "{blocked} engellendi · Havuz {pool}/{max_pool}",
        "card.block_label": "Engelle",
        "card.block_tip": "Açıkken bu kişinin yüzü web sayfalarında otomatik bulanıklaştırılır.",
        "card.block_accessible": "Engelleme anahtarı",
        "card.mute_label": "Sesi Engelle",
        "card.mute_tip": "Açıkken bu kişi videoda göründüğünde sekmenin sesi otomatik susturulur.",
        "card.mute_accessible": "Sesi engelle anahtarı",
        "card.btn_media": "+ Foto/Video",
        "card.btn_media_tip": (
            "Bu kişi için ek fotoğraf veya video ekleyerek tanıma doğruluğunu artırır."
        ),
        "card.btn_retrain": "Yeniden İşle",
        "card.btn_retrain_tip": (
            "Eklenen yeni fotoğraf/videoları ve otomatik havuzu işleyerek profili günceller."
        ),
        "card.btn_delete": "Sil",
        "card.btn_delete_tip": "Bu profili ve diskteki tüm medya dosyalarını kalıcı olarak siler.",
        "card.blur_face": "Yüz",
        "card.blur_face_tip": "Bu kişi için yalnızca eşleşen yüz bölgesini bulanıklaştırır.",
        "card.blur_full": "Tümü",
        "card.blur_full_tip": "Bu kişi için görselin veya videonun tamamını bulanıklaştırır.",
        # --- Alt Ayarlar Kartı ve Alt Çubuk ---
        "settings.blur_mode_label": "Bulanıklaştırma Modu",
        "settings.blur_mode_face": "Sadece Yüz",
        "settings.blur_mode_face_tip": "Yalnızca eşleşen yüz bölgesini bulanıklaştırır.",
        "settings.blur_mode_full": "Tüm İçerik",
        "settings.blur_mode_full_tip": "Eşleşen yüzün bulunduğu görselin veya videonun tamamını bulanıklaştırır.",
        "settings.threshold_label": "Yüz Benzerlik Eşiği",
        "settings.threshold_hint": "Yüksek = Daha Seçici",
        "settings.threshold_tip": (
            "Bir yüzün engellenmesi için gereken minimum benzerlik. "
            "Yüksek değer daha seçicidir (daha az yanlış eşleşme)."
        ),
        "settings.start_with_windows": "Windows ile birlikte başlat",
        "settings.start_with_windows_tip": (
            "Etkinleştirildiğinde Windows oturumu açıldığında BlurGuard arka planda otomatik başlar."
        ),
        "footer.clear_cache_btn": "Önbelleği Temizle",
        "footer.clear_cache_tip": "Kaydedilmiş görsel analiz önbelleğini sıfırlar.",
        "footer.cancel_btn": "İptal",
        # --- Durum Bildirim Satırı ---
        "status.ready": "Sistem hazır.",
        "status.loading_model": "Yapay zeka modeli arka planda yükleniyor...",
        "status.migrated_processing": "'{name}' profili {model} modeliyle işleniyor...",
        "status.switch_update_failed": "Kişi anahtarı güncellenemedi.",
        "status.profile_enabled_active": (
            "'{name}' engelleniyor · {count} kişi korumada."
        ),
        "status.profile_disabled_still_active": (
            "'{name}' kapatıldı · {count} kişi korumada."
        ),
        "status.profile_missing_vectors": (
            "'{name}' açıldı ancak henüz yüz bilgisi hazır değil; 'Yeniden İşle' çalıştırın."
        ),
        "status.all_disabled": "'{name}' kapatıldı · Tüm anahtarlar kapalı (pasif).",
        "status.mute_update_failed": "Ses engelleme ayarı güncellenemedi.",
        "status.mute_enabled": "'{name}' için ses engelleme açıldı.",
        "status.mute_disabled": "'{name}' için ses engelleme kapatıldı.",
        "status.copying_media": "'{name}' profiline medya kopyalanıyor...",
        "status.media_added": "{photos} fotoğraf ve {videos} video profile eklendi.",
        "status.retraining": "'{name}' profili yeniden işleniyor...",
        "status.cancelling": "İşlem iptal ediliyor...",
        "status.profile_deleted": "'{name}' profili ve tüm dosyaları diskten silindi.",
        "status.profile_delete_failed": "Profil silinemedi.",
        "status.threshold_updated": "Benzerlik eşiği {percent} yapıldı; önbellek temizlendi.",
        "status.blur_mode_updated": "Bulanıklaştırma modu '{mode}' olarak güncellendi.",
        "status.profile_blur_mode_updated": "'{name}' için bulanıklaştırma modu '{mode}' yapıldı.",
        "status.profile_blur_mode_failed": "Bulanıklaştırma modu güncellenemedi.",
        "status.media_photo_feedback": "{total} fotoğraftan {detected} tanesinde yüz algılandı, {failed} tanesinde algılanamadı.",
        "status.media_photo_video_feedback": "{total} fotoğraftan {detected} tanesinde yüz algılandı, {failed} tanesinde algılanamadı · {videos} video işlendi.",
        "status.media_video_only_feedback": "{videos} video profil için işlendi.",
        "status.cache_cleared": "Görsel önbelleği temizlendi ({count} kayıt silindi).",
        "status.cache_clear_failed": "Önbellek temizlenemedi.",
        "status.global_paused_on": "Tüm koruma geçici olarak duraklatıldı.",
        "status.global_paused_off": "Koruma yeniden devam ediyor.",
        "status.startup_enabled": "Windows ile otomatik başlatma etkinleştirildi.",
        "status.startup_disabled": "Windows ile otomatik başlatma kapatıldı.",
        # --- Onay ve Uyarı Diyalogları ---
        "dialog.busy_title": "İşlem Sürüyor",
        "dialog.busy_wait_profile": "Lütfen devam eden profil işlemesi bitene kadar bekleyin.",
        "dialog.busy_wait_any": "Lütfen devam eden işlem bitene kadar bekleyin.",
        "dialog.busy_wait_train": "Zaten devam eden bir eğitim işlemi var.",
        "dialog.vector_not_ready_title": "Profil Hazır Değil",
        "dialog.vector_not_ready_body": (
            "'{name}' için henüz yüz tanıma bilgisi oluşturulmamış.\n"
            "Önce '+ Foto/Video' ile fotoğraf ekleyip 'Yeniden İşle' butonuna basın."
        ),
        "dialog.model_not_ready_title": "Motor Hazır Değil",
        "dialog.model_not_ready_body": "Yüz tanıma motoru henüz yüklenemedi.",
        "dialog.model_loading_title": "Model Yükleniyor",
        "dialog.model_loading_body": "Yapay zeka modeli henüz hazırlanıyor. Lütfen birkaç saniye bekleyin.",
        "dialog.pick_media_title": "'{name}' için Fotoğraf / Video Seç",
        "dialog.pick_media_filter": (
            "Fotoğraf ve Videolar ({images} {videos});;"
            "Fotoğraflar ({images});;"
            "Videolar ({videos})"
        ),
        "dialog.unsupported_title": "Desteklenmeyen Dosya",
        "dialog.unsupported_body": "Seçilen dosyaların hiçbiri desteklenmiyor.",
        "dialog.media_copy_error_title": "Medya Eklenemedi",
        "dialog.media_copy_error_body": "Kopyalama sırasında hata: {error}",
        "dialog.retrain_prompt_title": "Yeniden İşlensin mi?",
        "dialog.retrain_prompt_body": (
            "{photos} fotoğraf (anchor/) ve {videos} video (raw_videos/) eklendi.\n\n"
            "Yeni medyanın engellemeye dahil olması için profil şimdi yeniden işlensin mi?"
        ),
        "dialog.retrain_failed_title": "Yeniden İşleme Başarısız",
        "dialog.delete_title": "Profili Sil",
        "dialog.delete_body": (
            "'{name}' profilini silmek istediğinize emin misiniz?\n\n"
            "Bu işlem profilin tüm fotoğraflarını, videolarını, avatarını ve "
            "vektörlerini ({path}) diskten kalıcı olarak siler."
        ),
        "dialog.delete_error_title": "Silme Hatası",
        "dialog.delete_error_body": "Profil silinemedi: {error}",
        "dialog.startup_error_title": "Başlangıç Ayarı Güncellenemedi",
        "dialog.startup_error_body": "Windows başlangıç ayarı kaydedilemedi: {error}",
        # --- Yeni Kişi Ekle Diyaloğu ---
        "add_dialog.title": "Yeni Kişi Ekle",
        "add_dialog.mode_auto": "Otomatik Bul (İsimle)",
        "add_dialog.mode_manual": "Manuel Yükle (Foto/Video)",
        "add_dialog.name_label": "Kişi Adı",
        "add_dialog.name_placeholder": "Uygulamada görünecek adı yazın...",
        "add_dialog.guide": (
            "En iyi sonuç için farklı açılardan 10-15 net, tek kişilik fotoğraf "
            "(şapkalı, gözlüklü, kulaklıklı halleri dahil) seçin. "
            "İsteğe bağlı olarak yalnızca bu kişinin göründüğü birkaç kısa video da ekleyebilirsiniz."
        ),
        "add_dialog.pick_photos_btn": "Fotoğraf Seç",
        "add_dialog.pick_photos_dialog": "Kişi Fotoğraflarını Seç",
        "add_dialog.pick_photos_filter": "Görseller ({patterns})",
        "add_dialog.photos_count": "{count} fotoğraf seçildi",
        "add_dialog.pick_videos_btn": "Video Seç (İsteğe Bağlı)",
        "add_dialog.pick_videos_dialog": "Videoları Seç (İsteğe Bağlı)",
        "add_dialog.pick_videos_filter": "Videolar ({patterns})",
        "add_dialog.videos_count": "{count} video seçildi",
        "add_dialog.initial_status": "Fotoğrafları seçip 'İşle ve Kaydet' butonuna basın.",
        "add_dialog.cancel_btn": "Vazgeç",
        "add_dialog.abort_btn": "İptal Et",
        "add_dialog.save_btn": "İşle ve Kaydet",
        "add_dialog.cancelling": "İptal ediliyor, lütfen bekleyin...",
        "add_dialog.name_required_title": "Kişi Adı Gerekli",
        "add_dialog.name_required_body": "Lütfen kişi için bir ad girin.",
        "add_dialog.photos_required_title": "Fotoğraf Gerekli",
        "add_dialog.photos_required_body": "Lütfen en az 1 adet net, tek kişilik fotoğraf seçin.",
        "add_dialog.failed_title": "İşlem Tamamlanamadı",
        # --- Medya Ekle Diyaloğu ---
        "media_dialog.title": "Medya Ekle — {name}",
        "media_dialog.guide": (
            "Tanıma doğruluğunu artırmak için algılanmayan açılardan (sağ/sol/yukarı/aşağı, "
            "yatık açı, gözlüklü, şapkalı) net ve tek kişilik fotoğraf seçin. "
            "İsteğe bağlı olarak yalnızca bu kişinin göründüğü birkaç kısa video da ekleyebilirsiniz."
        ),
        "media_dialog.pick_photos_btn": "Fotoğraf Seç",
        "media_dialog.pick_videos_btn": "Video Seç (İsteğe Bağlı)",
        "media_dialog.initial_status": "Eklemek istediğiniz fotoğraf veya videoları seçip 'Ekle ve İşle' butonuna basın.",
        "media_dialog.cancel_btn": "Vazgeç",
        "media_dialog.abort_btn": "İptal Et",
        "media_dialog.save_btn": "Ekle ve İşle",
        "media_dialog.media_required_title": "Medya Gerekli",
        "media_dialog.media_required_body": "Lütfen en az 1 adet fotoğraf veya video seçin.",
        "media_dialog.cancelled": "Medya ekleme işlemi iptal edildi.",
        "media_dialog.checking_photos": "Fotoğraflar kontrol ediliyor...",
        "media_dialog.no_media_after_skip": "Eklenecek fotoğraf veya video kalmadı.",
        "media_dialog.tab_add": "Medya Ekle",
        "media_dialog.tab_auto": "İsimle Otomatik Ekle",
        "media_dialog.tab_saved": "Kayıtlı Fotoğraflar ({count})",
        "media_dialog.saved_empty": "Henüz kayıtlı fotoğraf bulunmuyor.",
        "media_dialog.delete_photo_tip": "Bu fotoğrafı sil ve profili güncelle",
        "media_dialog.deleting_photo": "Fotoğraf siliniyor ve profil güncelleniyor...",
        "media_dialog.photo_deleted": "Fotoğraf silindi ve profil güncellendi.",
        "media_dialog.last_photo_title": "Son Fotoğraf Silinemez",
        "media_dialog.last_photo_body": (
            "Profilin en az 1 geçerli fotoğrafı kalmalıdır. Kişiyi tamamen "
            "kaldırmak için profil kartındaki 'Sil' butonunu kullanabilirsiniz."
        ),
        # --- Atlanan Fotoğraflar Önizleme Diyaloğu ---
        "skipped_dialog.title": "Atlanan Fotoğraflar",
        "skipped_dialog.subtitle": "Uygun yüz algılanamayan {count} fotoğraf otomatik atlandı:",
        "skipped_dialog.reason_no_face": "Yüz bulunamadı",
        "skipped_dialog.reason_multi_face": "Birden fazla yüz var",
        "skipped_dialog.reason_blurry": "Çok bulanık",
        "skipped_dialog.continue_btn": "Tamam, Geçerli Fotoğraflarla Devam Et",
        # --- Farklı Kişi Olabilir Önizleme Diyaloğu ---
        "suspicious_dialog.title": "Farklı Kişi Olabilir",
        "suspicious_dialog.body": (
            "Bu fotoğraf mevcut '{name}' profiline pek benzemiyor "
            "(farklı bir kişi olabilir). Yine de eklensin mi?"
        ),
        "suspicious_dialog.new_profile_body": (
            "Bu fotoğraf diğer seçtiklerinize pek benzemiyor, farklı bir kişi olabilir. "
            "Yine de eklensin mi?"
        ),
        "suspicious_dialog.skip_btn": "Atla",
        "suspicious_dialog.add_btn": "Evet, Ekle",
        # --- 2 Fotoğraf Farklı Kişi Onay Diyaloğu ---
        "two_photo_dialog.title": "Farklı Kişiler Olabilir",
        "two_photo_dialog.body": (
            "Seçtiğiniz bu 2 fotoğraf farklı kişilere ait görünüyor. "
            "Yine de ikisi birlikte eklensin mi?"
        ),
        "two_photo_dialog.cancel_btn": "Vazgeç",
        "two_photo_dialog.accept_btn": "Evet, İkisini de Ekle",
        # --- Otomatik Fotoğraf Bulucu ve Onay Penceresi ---
        "autofind.query_label": "Arama Terimi (Ad / Lakap)",
        "autofind.query_placeholder": "İnternette aranacak ad, soyad veya lakap...",
        "autofind.guide_new": (
            "Kişinin adını veya bilinen lakabını yazın; internetten farklı açılardan "
            "(düz, yan, şapkalı, gözlüklü) aday fotoğraflar otomatik bulunup onayınıza sunulur."
        ),
        "autofind.guide_existing": (
            "'{name}' profilini zenginleştirmek için internetten farklı açılardan yeni "
            "fotoğraflar bulun ve tek tek onaylayarak ekleyin."
        ),
        "autofind.initial_status": "Arama terimini yazıp 'Fotoğrafları Ara' butonuna basın.",
        "autofind.search_btn": "Fotoğrafları Ara",
        "autofind.query_required_title": "Arama Terimi Gerekli",
        "autofind.query_required_body": "Lütfen internetten aranacak bir kişi adı veya lakap girin.",
        "autofind.status_searching": "İnternetten aranıyor...",
        "autofind.status_searching_fallback": "Ek kaynaklardan aranıyor...",
        "autofind.status_downloading": "Görseller indiriliyor ({done}/{total})...",
        "autofind.status_analyzing": "Görseller analiz ediliyor: {done}/{total}...",
        "autofind.status_ranking": "Farklı açılar ve çeşitlilik sıralanıyor...",
        "autofind.cancelled": "Otomatik fotoğraf arama iptal edildi.",
        "autofind.no_results_title": "Uygun Fotoğraf Bulunamadı",
        "autofind.no_results_body": (
            "'{query}' için uygun tek kişilik, net yüz fotoğrafı bulunamadı. "
            "Farklı bir arama terimi deneyebilir veya manuel yükleyebilirsiniz."
        ),
        "autofind.review_cancelled": "Fotoğraf seçimi iptal edildi.",
        "review_dialog.title": "Otomatik Fotoğraf Onayı — {name}",
        "review_dialog.counter": "Onaylanan: {approved} / {target}",
        "review_dialog.remaining": "Kalan aday: {remaining}",
        "review_dialog.question": "Bu fotoğraf '{name}' kişisine mi ait?",
        "review_dialog.pool_exhausted": (
            "Bulunan tüm adaylar incelendi. Onaylanan {approved} fotoğrafı kaydedebilirsiniz."
        ),
        "review_dialog.no_approved_title": "Onaylanan Fotoğraf Yok",
        "review_dialog.no_approved_body": "Hiçbir fotoğraf onaylanmadığı için işlem sonlandırıldı.",
        "review_dialog.btn_no": "Hayır (←)",
        "review_dialog.btn_yes": "Evet (→)",
        "review_dialog.btn_no_tip": "Bu fotoğrafı atla ve sıradaki adaya geç (Sol Ok)",
        "review_dialog.btn_yes_tip": "Bu fotoğrafı onayla ve listeye ekle (Sağ Ok)",
        "review_dialog.btn_finish_early": "Bu Kadar Yeterli, Kaydet ({count})",
        "review_dialog.btn_cancel": "Vazgeç",
        # --- Arka Plan İşçileri ve Eğitim Mesajları ---
        "worker.copying_photos": "{count} fotoğraf ekleniyor...",
        "worker.copying_videos": "{count} video ekleniyor...",
        "worker.copy_done": "Dosyalar hazırlandı.",
        "worker.creating_profile": "'{name}' profili oluşturuluyor...",
        "worker.db_create_failed": "Profil kaydı oluşturulamadı.",
        "worker.copying_selected": "Seçilen fotoğraf ve videolar hazırlanıyor...",
        "worker.add_cancelled": "Yeni kişi ekleme işlemi iptal edildi.",
        "worker.add_error": "Profil işlenirken bir sorun oluştu: {error}",
        "worker.train_error": "İşlem sırasında beklenmeyen bir sorun oluştu: {error}",
        "trainer.starting": "Profil hazırlanıyor...",
        "trainer.model_failed": (
            "Yüz tanıma motoru başlatılamadı. Lütfen uygulamayı yeniden başlatıp tekrar deneyin."
        ),
        "trainer.cancelled": "İşlem iptal edildi.",
        "trainer.no_photos": (
            "Henüz fotoğraf bulunamadı. Lütfen kişinin yüzünün net göründüğü, "
            "tek kişilik fotoğraflar ekleyin."
        ),
        "trainer.no_usable_face": (
            "Seçilen fotoğraflarda uygun yüz bulunamadı. "
            "(Yüz bulunamayan: {no_face}, birden fazla kişi: {multi_face}, bulanık: {blurry}). "
            "Lütfen kişinin yüzünün net göründüğü, tek kişilik fotoğraflar seçin."
        ),
        "trainer.analyzing_photo": "Fotoğraflar inceleniyor ({idx}/{total})...",
        "trainer.scanning_video": "Video taranıyor ({idx}/{total})...",
        "trainer.scanning_pool": "Kayıtlı yüzler güncelleniyor ({idx}/{total})...",
        "trainer.saving": "Profil kaydediliyor...",
        "trainer.save_failed": "Profil kaydedilirken bir sorun oluştu. Lütfen tekrar deneyin.",
        "trainer.done": "Profil güncellendi: {photos} fotoğraf işlendi.",
        "trainer.done_with_videos": (
            "Profil güncellendi: {photos} fotoğraf ve {video_faces} video karesi işlendi."
        ),
    },
    "en": {
        # --- Header & Live Status ---
        "header.status_active_one": "Active · 1 person",
        "header.status_active_many": "Active · {count} people",
        "header.status_loading_model": "Loading AI model...",
        "header.status_paused": "Paused",
        "header.status_global_paused": "Paused · Resume",
        "header.btn_pause": "Pause",
        "header.btn_resume": "Resume",
        "header.btn_pause_disabled_tip": "Enable at least one profile to pause protection",
        "header.status_badge_tip": "Live protection status",
        "header.to_tray_tip": "Minimize to system tray",
        "header.status_toggle_pause_tip": "Pause / resume all protection",
        "header.status_paused_tip": (
            "Paused from browser extension. Toggle any profile switch to resume."
        ),
        "header.status_inactive": "Inactive",
        "header.theme_to_light_tip": "Switch to light mode",
        "header.theme_to_dark_tip": "Switch to dark mode",
        "header.lang_tr_tip": "Switch to Turkish",
        "header.lang_en_tip": "Switch to English",
        # --- System Tray ---
        "tray.show": "Show BlurGuard",
        "tray.pause": "Pause Protection",
        "tray.resume": "Resume Protection",
        "tray.quit": "Quit Completely",
        "tray.minimized_notice_title": "BlurGuard",
        "tray.minimized_notice_body": (
            "BlurGuard continues running in the background. Right-click the tray icon in the bottom-right corner to quit completely."
        ),
        # --- Profiles Section & Cards ---
        "profiles.section_title": "Profiles",
        "profiles.search_placeholder": "Search profiles...",
        "profiles.search_clear_tip": "Clear search",
        "profiles.search_no_results": "No matching profiles",
        "profiles.add_btn": "+ Add Person",
        "profiles.add_btn_tip": "Create a new person profile with photos or videos.",
        "profiles.empty_title": "No profiles added yet",
        "profiles.empty_subtitle": "Click '+ Add Person' above to start protection.",
        "card.meta": "{blocked} blocked · Pool {pool}/{max_pool}",
        "card.block_label": "Block",
        "card.block_tip": "When enabled, this person's face is automatically blurred on web pages.",
        "card.block_accessible": "Block toggle switch",
        "card.mute_label": "Mute Audio",
        "card.mute_tip": "When enabled, tab audio is muted automatically while this person appears in video.",
        "card.mute_accessible": "Mute audio toggle switch",
        "card.btn_media": "+ Photo/Video",
        "card.btn_media_tip": "Add more photos or videos to improve recognition accuracy for this person.",
        "card.btn_retrain": "Reprocess",
        "card.btn_retrain_tip": "Re-process newly added photos/videos and the auto-collected pool.",
        "card.btn_delete": "Delete",
        "card.btn_delete_tip": "Permanently delete this profile and all its media files from disk.",
        "card.blur_face": "Face",
        "card.blur_face_tip": "Blur only the matched face region for this person.",
        "card.blur_full": "Full",
        "card.blur_full_tip": "Blur the entire image or video for this person.",
        # --- Settings Card & Footer ---
        "settings.blur_mode_label": "Blur Mode",
        "settings.blur_mode_face": "Face Only",
        "settings.blur_mode_face_tip": "Blur only the matched face region.",
        "settings.blur_mode_full": "Full Content",
        "settings.blur_mode_full_tip": "Blur the entire image or video containing the matched face.",
        "settings.threshold_label": "Similarity Threshold",
        "settings.threshold_hint": "Higher = Stricter",
        "settings.threshold_tip": (
            "Minimum cosine similarity required to block a face. "
            "Higher values are stricter (fewer false positives)."
        ),
        "settings.start_with_windows": "Start with Windows",
        "settings.start_with_windows_tip": (
            "When enabled, BlurGuard launches automatically when you sign in to Windows."
        ),
        "footer.clear_cache_btn": "Clear Cache",
        "footer.clear_cache_tip": "Clear cached image analysis results.",
        "footer.cancel_btn": "Cancel",
        # --- Status Bar Messages ---
        "status.ready": "Ready.",
        "status.loading_model": "Loading AI model in the background...",
        "status.migrated_processing": "Processing '{name}' profile with {model}...",
        "status.switch_update_failed": "Failed to update profile switch.",
        "status.profile_enabled_active": "Blocking '{name}' · {count} profile(s) protected.",
        "status.profile_disabled_still_active": "'{name}' disabled · {count} profile(s) protected.",
        "status.profile_missing_vectors": (
            "'{name}' enabled, but face data is not ready yet; run 'Reprocess'."
        ),
        "status.all_disabled": "'{name}' disabled · All switches off (inactive).",
        "status.mute_update_failed": "Failed to update audio mute setting.",
        "status.mute_enabled": "Audio mute enabled for '{name}'.",
        "status.mute_disabled": "Audio mute disabled for '{name}'.",
        "status.copying_media": "Copying media to '{name}' profile...",
        "status.media_added": "Added {photos} photo(s) and {videos} video(s) to profile.",
        "status.retraining": "Reprocessing '{name}' profile...",
        "status.cancelling": "Cancelling...",
        "status.profile_deleted": "'{name}' profile and all files deleted from disk.",
        "status.profile_delete_failed": "Failed to delete profile.",
        "status.threshold_updated": "Similarity threshold set to {percent}; cache cleared.",
        "status.blur_mode_updated": "Blur mode updated to '{mode}'.",
        "status.profile_blur_mode_updated": "Blur mode for '{name}' set to '{mode}'.",
        "status.profile_blur_mode_failed": "Failed to update blur mode.",
        "status.media_photo_feedback": "Face detected in {detected} of {total} photo(s), not detected in {failed}.",
        "status.media_photo_video_feedback": "Face detected in {detected} of {total} photo(s), not detected in {failed} · {videos} video(s) processed.",
        "status.media_video_only_feedback": "{videos} video(s) processed for profile.",
        "status.cache_cleared": "Image cache cleared ({count} entries removed).",
        "status.cache_clear_failed": "Failed to clear cache.",
        "status.global_paused_on": "All protection paused temporarily.",
        "status.global_paused_off": "Protection resumed.",
        "status.startup_enabled": "Start with Windows enabled.",
        "status.startup_disabled": "Start with Windows disabled.",
        # --- Confirmation & Alert Dialogs ---
        "dialog.busy_title": "Operation in Progress",
        "dialog.busy_wait_profile": "Please wait until the current profile operation finishes.",
        "dialog.busy_wait_any": "Please wait until the current operation finishes.",
        "dialog.busy_wait_train": "A training job is already running.",
        "dialog.vector_not_ready_title": "Profile Not Ready",
        "dialog.vector_not_ready_body": (
            "Face recognition data has not been created for '{name}' yet.\n"
            "Add photos via '+ Photo/Video' and run 'Reprocess' first."
        ),
        "dialog.model_not_ready_title": "Engine Not Ready",
        "dialog.model_not_ready_body": "The face recognition engine is not loaded yet.",
        "dialog.model_loading_title": "Loading AI Model",
        "dialog.model_loading_body": "The AI model is still initializing. Please wait a few seconds.",
        "dialog.pick_media_title": "Select Photos / Videos for '{name}'",
        "dialog.pick_media_filter": (
            "Photos and Videos ({images} {videos});;"
            "Photos ({images});;"
            "Videos ({videos})"
        ),
        "dialog.unsupported_title": "Unsupported Files",
        "dialog.unsupported_body": "None of the selected files are supported.",
        "dialog.media_copy_error_title": "Failed to Add Media",
        "dialog.media_copy_error_body": "Error while copying files: {error}",
        "dialog.retrain_prompt_title": "Reprocess Now?",
        "dialog.retrain_prompt_body": (
            "Added {photos} photo(s) (anchor/) and {videos} video(s) (raw_videos/).\n\n"
            "Reprocess this profile now to include the new media?"
        ),
        "dialog.retrain_failed_title": "Reprocessing Failed",
        "dialog.delete_title": "Delete Profile",
        "dialog.delete_body": (
            "Are you sure you want to delete '{name}'?\n\n"
            "This permanently removes all photos, videos, avatar, and embeddings "
            "({path}) from disk."
        ),
        "dialog.delete_error_title": "Delete Error",
        "dialog.delete_error_body": "Could not delete profile: {error}",
        "dialog.startup_error_title": "Startup Setting Failed",
        "dialog.startup_error_body": "Could not update Windows startup setting: {error}",
        # --- Add Profile Dialog ---
        "add_dialog.title": "Add Person",
        "add_dialog.mode_auto": "Auto Find (By Name)",
        "add_dialog.mode_manual": "Manual Upload (Photo/Video)",
        "add_dialog.name_label": "Person Name",
        "add_dialog.name_placeholder": "Enter display name for the app...",
        "add_dialog.guide": (
            "For best accuracy, select 10-15 clear single-person photos from different angles "
            "(including hats, glasses, headphones). "
            "Optionally, you can also add a few short videos featuring only this person."
        ),
        "add_dialog.pick_photos_btn": "Select Photos",
        "add_dialog.pick_photos_dialog": "Select Person Photos",
        "add_dialog.pick_photos_filter": "Images ({patterns})",
        "add_dialog.photos_count": "{count} photo(s) selected",
        "add_dialog.pick_videos_btn": "Select Videos (Optional)",
        "add_dialog.pick_videos_dialog": "Select Videos (Optional)",
        "add_dialog.pick_videos_filter": "Videos ({patterns})",
        "add_dialog.videos_count": "{count} video(s) selected",
        "add_dialog.initial_status": "Select photos and click 'Process & Save'.",
        "add_dialog.cancel_btn": "Cancel",
        "add_dialog.abort_btn": "Abort",
        "add_dialog.save_btn": "Process & Save",
        "add_dialog.cancelling": "Cancelling, please wait...",
        "add_dialog.name_required_title": "Name Required",
        "add_dialog.name_required_body": "Please enter a name for the person.",
        "add_dialog.photos_required_title": "Photos Required",
        "add_dialog.photos_required_body": "Please select at least 1 clear single-person photo.",
        "add_dialog.failed_title": "Operation Failed",
        # --- Add Media Dialog ---
        "media_dialog.title": "Add Media — {name}",
        "media_dialog.guide": (
            "To improve recognition accuracy, add clear single-person photos from undetected "
            "angles (left/right/up/down, tilted, with glasses or hats). "
            "Optionally, you can also add a few short videos featuring only this person."
        ),
        "media_dialog.pick_photos_btn": "Select Photos",
        "media_dialog.pick_videos_btn": "Select Videos (Optional)",
        "media_dialog.initial_status": "Select photos or videos and click 'Add & Process'.",
        "media_dialog.cancel_btn": "Cancel",
        "media_dialog.abort_btn": "Abort",
        "media_dialog.save_btn": "Add & Process",
        "media_dialog.media_required_title": "Media Required",
        "media_dialog.media_required_body": "Please select at least 1 photo or video.",
        "media_dialog.cancelled": "Add media operation was cancelled.",
        "media_dialog.checking_photos": "Checking photos...",
        "media_dialog.no_media_after_skip": "No photos or videos left to add.",
        "media_dialog.tab_add": "Add Media",
        "media_dialog.tab_auto": "Auto Add by Name",
        "media_dialog.tab_saved": "Saved Photos ({count})",
        "media_dialog.saved_empty": "No saved photos found.",
        "media_dialog.delete_photo_tip": "Delete this photo and update profile",
        "media_dialog.deleting_photo": "Deleting photo and updating profile...",
        "media_dialog.photo_deleted": "Photo deleted and profile updated.",
        "media_dialog.last_photo_title": "Cannot Delete Last Photo",
        "media_dialog.last_photo_body": (
            "At least 1 valid photo must remain for this profile. "
            "To remove this person completely, use the 'Delete' button on the profile card."
        ),
        # --- Skipped Photos Preview Dialog ---
        "skipped_dialog.title": "Skipped Photos",
        "skipped_dialog.subtitle": "{count} photo(s) without a usable face were skipped:",
        "skipped_dialog.reason_no_face": "No face found",
        "skipped_dialog.reason_multi_face": "Multiple faces",
        "skipped_dialog.reason_blurry": "Too blurry",
        "skipped_dialog.continue_btn": "OK, Continue with Valid Photos",
        # --- Suspicious Face Preview Dialog ---
        "suspicious_dialog.title": "Different Person?",
        "suspicious_dialog.body": (
            "This photo doesn't closely match the '{name}' profile "
            "(it may be a different person). Add it anyway?"
        ),
        "suspicious_dialog.new_profile_body": (
            "This photo doesn't closely match the others you selected and may be a "
            "different person. Add it anyway?"
        ),
        "suspicious_dialog.skip_btn": "Skip",
        "suspicious_dialog.add_btn": "Yes, Add",
        # --- Two-Photo Mismatch Confirmation Dialog ---
        "two_photo_dialog.title": "Different People?",
        "two_photo_dialog.body": (
            "These 2 selected photos appear to belong to different people. "
            "Add both anyway?"
        ),
        "two_photo_dialog.cancel_btn": "Cancel",
        "two_photo_dialog.accept_btn": "Yes, Add Both",
        # --- Auto Photo Finder & Review Dialog ---
        "autofind.query_label": "Search Query (Name / Alias)",
        "autofind.query_placeholder": "Name, surname, or nickname to search online...",
        "autofind.guide_new": (
            "Enter the person's name or known alias; diverse candidate photos "
            "(frontal, side, with hat or glasses) will be fetched for your review."
        ),
        "autofind.guide_existing": (
            "Find new photos from different angles on the web to enrich '{name}' "
            "and approve them one by one."
        ),
        "autofind.initial_status": "Enter a search query and click 'Search Photos'.",
        "autofind.search_btn": "Search Photos",
        "autofind.query_required_title": "Search Query Required",
        "autofind.query_required_body": "Please enter a name or alias to search online.",
        "autofind.status_searching": "Searching online...",
        "autofind.status_searching_fallback": "Searching additional sources...",
        "autofind.status_downloading": "Downloading images ({done}/{total})...",
        "autofind.status_analyzing": "Analyzing images: {done}/{total}...",
        "autofind.status_ranking": "Ranking diverse angles and views...",
        "autofind.cancelled": "Automatic photo search was cancelled.",
        "autofind.no_results_title": "No Suitable Photos Found",
        "autofind.no_results_body": (
            "No clear single-person face photos were found for '{query}'. "
            "Try another query or upload photos manually."
        ),
        "autofind.review_cancelled": "Photo review was cancelled.",
        "review_dialog.title": "Auto Photo Review — {name}",
        "review_dialog.counter": "Approved: {approved} / {target}",
        "review_dialog.remaining": "Remaining: {remaining}",
        "review_dialog.question": "Does this photo belong to '{name}'?",
        "review_dialog.pool_exhausted": (
            "All candidates reviewed. You can save the {approved} approved photo(s)."
        ),
        "review_dialog.no_approved_title": "No Photos Approved",
        "review_dialog.no_approved_body": "No photos were approved, so the operation was cancelled.",
        "review_dialog.btn_no": "No (←)",
        "review_dialog.btn_yes": "Yes (→)",
        "review_dialog.btn_no_tip": "Skip this photo and show the next candidate (Left Arrow)",
        "review_dialog.btn_yes_tip": "Approve and add this photo (Right Arrow)",
        "review_dialog.btn_finish_early": "Save Approved ({count})",
        "review_dialog.btn_cancel": "Cancel",
        # --- Background Workers & Training Messages ---
        "worker.copying_photos": "Adding {count} photo(s)...",
        "worker.copying_videos": "Adding {count} video(s)...",
        "worker.copy_done": "Files prepared.",
        "worker.creating_profile": "Creating '{name}' profile...",
        "worker.db_create_failed": "Could not create profile record.",
        "worker.copying_selected": "Preparing selected photos and videos...",
        "worker.add_cancelled": "Add person operation was cancelled.",
        "worker.add_error": "Something went wrong while processing the profile: {error}",
        "worker.train_error": "An unexpected error occurred: {error}",
        "trainer.starting": "Preparing profile...",
        "trainer.model_failed": (
            "Could not start the face recognition engine. Please restart the app and try again."
        ),
        "trainer.cancelled": "Operation cancelled.",
        "trainer.no_photos": (
            "No photos found yet. Please add clear single-person photos "
            "where the face is clearly visible."
        ),
        "trainer.no_usable_face": (
            "No usable face was found in the selected photos. "
            "(No face found: {no_face}, multiple people: {multi_face}, blurry: {blurry}). "
            "Please choose clear single-person photos."
        ),
        "trainer.analyzing_photo": "Analyzing photos ({idx}/{total})...",
        "trainer.scanning_video": "Scanning video ({idx}/{total})...",
        "trainer.scanning_pool": "Updating saved faces ({idx}/{total})...",
        "trainer.saving": "Saving profile...",
        "trainer.save_failed": "Something went wrong while saving the profile. Please try again.",
        "trainer.done": "Profile updated: {photos} photo(s) processed.",
        "trainer.done_with_videos": (
            "Profile updated: {photos} photo(s) and {video_faces} video frame(s) processed."
        ),
    },
}


class I18nManager(QObject):
    """
    Uygulama genelinde aktif dili yöneten ve dil değişiminde `language_changed`
    sinyali yayan yerelleştirme yöneticisi.
    """

    language_changed = Signal(str)

    def __init__(self, language: str = DEFAULT_LANGUAGE) -> None:
        super().__init__()
        self._language = self._normalize_language(language)

    @staticmethod
    def _normalize_language(language: Optional[str]) -> str:
        code = (language or "").strip().lower()
        return code if code in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE

    @property
    def language(self) -> str:
        """Aktif dil kodunu ('tr' veya 'en') döner."""
        return self._language

    def set_language(self, language: str) -> bool:
        """
        Aktif dili günceller; değişiklik varsa `language_changed` sinyalini yayar.
        """
        normalized = self._normalize_language(language)
        changed = normalized != self._language
        self._language = normalized
        if changed:
            self.language_changed.emit(normalized)
        return True

    def translate(self, key: str, **kwargs: Any) -> str:
        """
        Anahtara karşılık gelen çeviri metnini aktif dilde döndürür.
        Eksik anahtar durumunda varsayılan dile, o da yoksa anahtar adına düşer.
        """
        table = TRANSLATIONS.get(self._language) or TRANSLATIONS[DEFAULT_LANGUAGE]
        template = table.get(key)
        if template is None:
            template = TRANSLATIONS[DEFAULT_LANGUAGE].get(key, key)
        if kwargs:
            try:
                return template.format(**kwargs)
            except Exception:
                return template
        return template


# Uygulama genelinde paylaşılan tekil yerelleştirme yöneticisi
i18n = I18nManager(DEFAULT_LANGUAGE)


def tr(key: str, **kwargs: Any) -> str:
    """Aktif dil için çeviri döndüren kısa yardımcı fonksiyon."""
    return i18n.translate(key, **kwargs)


def format_percent(percent_int: int, lang: Optional[str] = None) -> str:
    """Yüzdesel eşik değerini dile uygun biçimler (TR: '%45', EN: '45%')."""
    active = (lang or i18n.language).strip().lower()
    value = int(percent_int)
    return f"%{value}" if active == "tr" else f"{value}%"
