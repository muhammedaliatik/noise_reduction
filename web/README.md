# SonicLab web uygulaması

Ses dosyası yükleme, mikrofon kaydı, giriş/çıkış dinleme, dalga formu ve spektrogram, canlı gürültü azaltma ve deney karşılaştırması için yerel web uygulaması.

## Çalıştırma

Proje kök dizininde PowerShell ile:

```powershell
& .\web\start.ps1
```

Arayüzü [http://127.0.0.1:7860](http://127.0.0.1:7860) adresinden aç. Başka bir Python kurulumu için `SONICLAB_PYTHON`, başka bir port için `SONICLAB_PORT` ortam değişkenini ayarlayabilirsin.

## Model bağlantıları

| Yöntem | Çıkarım | Kaynak ağırlık |
| --- | --- | --- |
| Spectral Gating | `noisereduce` ve ortak `spectral_gating_lock.json` ayarları | Gerekmiyor |
| U-Net | Projedeki `unet/model.py` | [Scratch best](https://drive.google.com/file/d/15vIrYG0PfLDyyUO184r3H4kDxXlOc0hb/view) |
| Demucs | `denoiser.pretrained.dns48(pretrained=False)` | [E6 best](https://drive.google.com/file/d/1NbuCa0_N-1TDe0SWNTD-gTnvAqW-yt6z/view) |
| GTCRN | [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) ve eğitim notebook'undaki STFT ayarları | [E4 best](https://drive.google.com/file/d/1LnW7G67k4tTqG3SbhXpvUDpHpB-5Xwol/view) |

Bu bilgisayarda model ağırlıkları ve gerekli paketler `web/.runtime/` altında hazırlanmıştır. Büyük ağırlık dosyaları Git dışında tutulur. Başka bir bilgisayarda kurulum için bağımlılıkları `web/requirements.txt` ile yükle, belirtilen üç ağırlığı aşağıdaki adlarla yerleştir ve GTCRN deposunu klonla.

```text
web/.runtime/model_weights/unet_scratch_best.pt
web/.runtime/model_weights/demucs_E6_best.pt
web/.runtime/model_weights/gtcrn_E4_best.pt
```

```powershell
git clone https://github.com/Xiaobin-Rong/gtcrn.git web/.runtime/gtcrn-source
git -C web/.runtime/gtcrn-source checkout 502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73
```

`GET /api/models` gerçek model yükleme kontrolünü yapar. `POST /api/enhance` multipart `audio` (PCM16, 16 kHz, mono WAV) ve `model` alanlarını kabul eder, WAV çıktısını işlem süresi ve RTF başlıklarıyla döndürür. Tarayıcı desteklediği ses biçimlerini 16 kHz mono WAV formatına dönüştürür. Uzun sesler örtüşmeli parçalar halinde işlenir. Yüklenen dosyalar sunucu tarafından diske kaydedilmez.

Deney sayfasındaki skorlar yerel sonuç dosyaları ve [Drive doğrulama](https://drive.google.com/drive/folders/1ojEUkycTOLnCtybUha1zC_G-F1uzC5H4), [Demucs test](https://drive.google.com/drive/folders/1TRKfJj3YfSNzOa-a7TUUDa7te20uuqNj), [GTCRN test](https://drive.google.com/drive/folders/1d9yJ40H0pzbRy3EmmWGYeB2Uuzmi-eSc) özetlerinden alınmıştır. Canlı ses işleminde yalnızca işlem süresi ve RTF ölçülür. PESQ, STOI ve SI-SDR skorları temiz referans gerektiren veri kümesi ölçümleridir.

Örnek ses ve temiz referans, kullanıcı tarafından sağlanan SonicLab HTML dosyasının içindeki sentetik demo sesleridir.
