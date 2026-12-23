# Uçtan Uca Makine Öğrenmesi Projesi (ML Final Ödev)

## Amaç

Türkiye Yapay Zeka Akademisi Makine Öğrenmesi Final Ödevi kapsamında; veri inceleme, eksik değer ve IQR aykırı değer yönetimi, öznitelik mühendisliği, korelasyon tabanlı öznitelik seçimi, train/validation/test bölme, 3 model karşılaştırması, GridSearchCV ile hiperparametre ayarlama ve açıklanabilirlik adımlarını tek dosyada uygulamak.

## Veri Seti ve Problem Türü

İkili sınıflandırma (`risk_durumu`: 0 = düşük risk, 1 = yüksek risk) için sabit `seed` ile üretilmiş 260 satırlık müşteri/risk veri seti (`yas`, `gelir`, `abonelik_ayi`, `destek_talebi`, `aylik_harcama`, `sehir`, `uyelik_tipi`).

## Çalıştırma

```bash
pip install -r requirements.txt
python final_ml_projesi.py
```
