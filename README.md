# Veri Analizi Ödevi – Çok Değişkenli Regresyon

İki veri seti üzerinde çoklu lineer ve ikili lojistik regresyon analizi, varsayım testleriyle birlikte.

| Model | Veri seti | Kaynak |
|---|---|---|
| Çoklu lineer regresyon | Capital Bikeshare günlük kiralama (2011–2012, 731 gün) | https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset |
| İkili lojistik regresyon | Pima Indians Diabetes (768 kişi) | https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database |

## Çalıştırma

```bash
pip install -r requirements.txt
python serdar_regresyon_analizi.py
```

Kod çalışınca `sekiller/` (grafikler) ve `ciktilar/` (katsayı tabloları, `sonuclar.json`) klasörleri oluşturulur.

## İçerik

- Ön işleme: eksik veri, IQR ile aykırı değerler, One-Hot / Label kodlama
- Lineer model: doğrusallık, normallik (Shapiro-Wilk, KS), eşvaryanslılık (Breusch-Pagan, White), VIF, Durbin-Watson; AR(1)-GLS ve HAC düzeltmeleri
- Lojistik model: sınıf dengesi, Box-Tidwell, VIF, Cook's Distance ve standartlaştırılmış artıklar
- Performans: R², düzeltilmiş R², RMSE, MAE, F testi; karmaşıklık matrisi, Accuracy, Precision, Recall, F1, ROC-AUC
