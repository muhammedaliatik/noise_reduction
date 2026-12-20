# Ortak test değerlendirmesi

Dört yöntem, değiştirilmemiş eğitimli model ağırlıkları ve kilitli ayarlarla 824 resmî VoiceBank + DEMAND test kaydı üzerinde yeniden ölçüldü. Tüm kayıtlar 16 kHz, 16 bit PCM, mono. Test konuşmacıları `p232` ve `p257`. Toplam süre 2072.03125 saniye.

| Yöntem | PESQ (WB) ↑ | STOI ↑ | SI-SDR (dB) ↑ | CPU RTF ↓ | GPU RTF ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gürültülü giriş | 1.9707 | 0.9210 | 8.4455 | — | — |
| Spectral Gating | 2.3432 | 0.9150 | 9.3718 | 0.010860 | — |
| 2D STFT U-Net | 2.7190 | 0.9390 | 19.1503 | 0.031257 | 0.008537 |
| Demucs E6 | 2.7911 | 0.9457 | 19.7962 | 0.053890 | 0.011900 |
| GTCRN E4 | 2.6660 | 0.9328 | 18.4660 | 0.032329 | 0.006758 |

Her yöntem için geçerli kayıt sayısı 824, başarısız kayıt sayısı 0. Gürültülü giriş, Spectral Gating, U-Net ve Demucs'ta kırpılmış çıktı yok. GTCRN'de 5 kırpılmış çıktı kaydedildi.

## Ortak hız protokolü

- CPU: Intel Core i5-11400H. PyTorch CPU iş parçacığı sınırı 4, interop 1, OMP/MKL/OpenBLAS kitaplık iş parçacığı sınırı 1.
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU.
- PyTorch 2.11.0+cu128. Değişken ses uzunluklarında oneDNN çalışma zamanı ek maliyetini önlemek için sinir ağlarının tümünde native CPU hesaplama kullanıldı (`mkldnn.enabled=False`). Bu çalışma zamanı ayarı doğrulama örnekleriyle belirlendi.
- Batch boyutu 1. Tam ses kaydı işlenir. Her model ve donanım için ilk 5 kayıt ısınma amaçlı çalıştırılır.
- Model hesaplaması, STFT/iSTFT ve GPU veri aktarımı süreye dahil. WAV okuma/yazma, model yükleme, ısınma ve metrik hesaplama süreleri hariç.
- PESQ, STOI ve SI-SDR değerleri ortak CPU çıktılarından `shared/evaluate.py` ile hesaplandı. GPU RTF yalnız üç sinir ağı için raporlanır.

[RTF benchmark kaydı](rtf_benchmark.json), özet JSON dosyaları ve kayıt bazlı CSV dosyaları bu dizindedir.

Hazırlanmış test manifestosu ve üç kilitli model ağırlığı mevcutken ölçüm şu şekilde yeniden çalıştırılabilir:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python shared/benchmark_final_models.py --manifest web/.runtime/final_test/test_manifest.csv --work-dir web/.runtime/final_test --results-dir results/test_vb/fair_comparison --threads 4 --workers 6 --disable-mkldnn
```

Test verisinin kaynağı [VoiceBank-DEMAND-16k](https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k), veri seti revizyonu `19218a41c7f6e2fc16f70154d00e255dbdf3d095`. Test manifestosu ortak proje Drive klasöründen alındı.
