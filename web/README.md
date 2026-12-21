# SonicLab web uygulaması

Ses dosyası yükleme, mikrofon kaydı, giriş/çıkış dinleme, dalga formu ve spektrogram, canlı gürültü azaltma ve deney karşılaştırması için yerel web uygulaması.

## Çalıştırma

Proje kök dizininde PowerShell ile:

```powershell
& .\web\start.ps1
```

Arayüzü [http://127.0.0.1:7860](http://127.0.0.1:7860) adresinden aç. Başka bir Python kurulumu için `SONICLAB_PYTHON`, başka bir port için `SONICLAB_PORT` ortam değişkenini ayarlayabilirsin.

Başlatma scripti eksik model ağırlıklarını aşağıdaki Drive bağlantılarından otomatik indirir. İndirilen dosyaların SHA-256 özeti doğrulanır ve ağırlıklar `web/.runtime/model_weights/` altında saklanır. Mevcut ağırlıklar tekrar indirilmez. Sadece ağırlıkları hazırlamak için `python web/model_weights.py` komutunu da kullanabilirsin. Drive erişimi başarısız olursa uygulama mevcut modellerle açılır ve terminal ilgili dosyanın bağlantısını gösterir.

## Model bağlantıları

| Yöntem | Çıkarım | Kaynak ağırlık |
| --- | --- | --- |
| Spectral Gating | `noisereduce` ve ortak `spectral_gating_lock.json` ayarları | Gerekmiyor |
| U-Net | Projedeki `unet/model.py` | [Scratch best](https://drive.google.com/file/d/15vIrYG0PfLDyyUO184r3H4kDxXlOc0hb/view) |
| Demucs | `denoiser.pretrained.dns48(pretrained=False)` | [E6 best](https://drive.google.com/file/d/1NbuCa0_N-1TDe0SWNTD-gTnvAqW-yt6z/view) |
| GTCRN | [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) ve eğitim notebook'undaki STFT ayarları | [E4 best](https://drive.google.com/file/d/1LnW7G67k4tTqG3SbhXpvUDpHpB-5Xwol/view) |
| GTCRN E6 (epoch 5) | Aynı GTCRN mimarisi ve STFT ayarları | [E6 epoch 5 best](https://drive.google.com/file/d/13xdu9U0hJoz8V_duH4ssVGkxbY4IdM8u/view) |

Bu bilgisayarda model ağırlıkları ve gerekli paketler `web/.runtime/` altında hazırlanmıştır. Büyük ağırlık dosyaları Git dışında tutulur. Başka bir bilgisayarda kurulum için bağımlılıkları `web/requirements.txt` ile yükle ve GTCRN deposunu klonla. Başlatma scripti ağırlıkları aşağıdaki adlarla kaydeder. Gerekirse aynı konuma elle de yerleştirilebilirler.

```text
web/.runtime/model_weights/unet_scratch_best.pt
web/.runtime/model_weights/demucs_E6_best.pt
web/.runtime/model_weights/gtcrn_E4_best.pt
web/.runtime/model_weights/gtcrn_dns3_E6_adamw_lr5e-5_fixed_s42_b5_ep05_best.pt
```

GTCRN E5, E6 ve E7 doğrulama özetleri `results/val/gtcrn_dns3/` dizinindedir. E6 epoch 5, mevcut yeni deneylerin en yüksek doğrulama PESQ değerine (2.2154) sahiptir ve laboratuvarda ayrı seçenek olarak kullanılabilir. Ortak test sonuçlarında önceki E4 ağırlığının ölçümleri yer alır. E6'nın ortak test ölçümü henüz yapılmadı.

```powershell
git clone https://github.com/Xiaobin-Rong/gtcrn.git web/.runtime/gtcrn-source
git -C web/.runtime/gtcrn-source checkout 502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73
```

`GET /api/models` gerçek model yükleme kontrolünü yapar. `POST /api/enhance` multipart `audio` (PCM16, 16 kHz, mono WAV) ve `model` alanlarını kabul eder, WAV çıktısını işlem süresi ve RTF başlıklarıyla döndürür. Tarayıcı desteklediği ses biçimlerini 16 kHz mono WAV formatına dönüştürür. Uzun sesler örtüşmeli parçalar halinde işlenir. Yüklenen dosyalar sunucu tarafından diske kaydedilmez.

Deney sayfasındaki skorlar yerel sonuç dosyaları ve [Drive doğrulama](https://drive.google.com/drive/folders/1ojEUkycTOLnCtybUha1zC_G-F1uzC5H4), [Demucs test](https://drive.google.com/drive/folders/1TRKfJj3YfSNzOa-a7TUUDa7te20uuqNj), [GTCRN test](https://drive.google.com/drive/folders/1d9yJ40H0pzbRy3EmmWGYeB2Uuzmi-eSc) özetlerinden alınmıştır. Canlı ses işleminde yalnızca işlem süresi ve RTF ölçülür. PESQ, STOI ve SI-SDR skorları temiz referans gerektiren veri kümesi ölçümleridir.

Laboratuvardaki **Gürültü örnekleri** menüsünde VoiceBank + DEMAND veri setinin eğitimde kullanılan on gürültü türünden birer örnek ve eski sentetik oda uğultusu demosu bulunur. Veri seti örneklerinin tamamı proje manifestosunda `val`, `p230` konuşmacısı ve 5 dB SNR ile etiketlenmiştir. Her kaydın eşleşen temiz ve gürültülü WAV dosyaları `web/static/demo/` altında tutulur. Varsayılan örnek trafik kaydıdır.

| Gürültü | Örnek ID | Hugging Face `train` satırı (0 tabanlı) |
| --- | --- | ---: |
| Trafik | `p230_297` | 1381 |
| Kalabalık konuşması (babble) | `p230_344` | 1425 |
| Kafeterya | `p230_306` | 1389 |
| Araba | `p230_225` | 1313 |
| Mutfak | `p230_391` | 1470 |
| Toplantı | `p230_234` | 1321 |
| Metro | `p230_323` | 1405 |
| Restoran | `p230_201` | 1289 |
| Konuşma spektrumlu gürültü (SSN) | `p230_411` | 1489 |
| İstasyon | `p230_377` | 1457 |

16 kHz ses çiftleri [JacobLinCool/VoiceBank-DEMAND-16k](https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k) veri setinden [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) lisansı ile alınmıştır. Orijinal çalışma: Cassia Valentini-Botinhao (2017), *Noisy speech database for training speech enhancement algorithms and TTS models, 2016*, University of Edinburgh, [DOI 10.7488/ds/2117](https://doi.org/10.7488/ds/2117).

Oda örneği, kullanıcı tarafından sağlanan SonicLab HTML dosyasının içindeki sentetik oda uğultusu ve temiz referansıdır.

Örneklerde model çıktısının SI-SDR skoru eşleşen temiz referans kullanılarak hesaplanır. Kullanıcı ses dosyası yüklediğinde veya mikrofon kaydı yaptığında temiz referans bulunmadığı için bu alan gösterilmez. Orijinal giriş WAV dosyası, kaynak kartındaki indirme düğmesiyle alınabilir.
