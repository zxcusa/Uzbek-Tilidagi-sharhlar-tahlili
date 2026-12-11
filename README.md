# GuestPulse — O'zbek tilidagi sharhlar tahlili (ML & Biznes Dashboard)

**GuestPulse** — do'kon va restoranlar uchun o'zbek tilidagi mijozlar sharhlarini mashinaviy o'qitish (Machine Learning / NLP) yordamida tahlil qiluvchi hamda biznes qarorlari qabul qilish uchun qulay analitik dashboard taqdim etuvchi tizim.

## Asosiy imkoniyatlar
- **O'zbekcha matnni qayta ishlash (NLP):** O'zbek tilidagi apostrof variantlari (`o'`, `o‘`, `g'`, `g‘`), inkor qo'shimchalari va so'zlarni (`emas`, `yo'q`) hisobga oluvchi maxsus preprotsessing (`src/ml/preprocessing.py`).
- **3 sinfli Sentiment Klassifikatsiya:** Sharhlarni `Ijobiy`, `Neytral` va `Salbiy` toifalarga ajratish (`Word TF-IDF + Char_wb TF-IDF` hamda 4 ta ML modelini taqqoslash: Logistic Regression, Linear SVM, Multinomial Naive Bayes, Random Forest).
- **Biznes Aspektlarini Aniqlash:** Sharhda aynan nima haqida gap ketayotganini aniqlash (*Taom va ichimlik*, *Xizmat va muomala*, *Narx va kassa*, *Tezlik va yetkazib berish*, *Tozalik va muhit*, *Mahsulot sifati*).
- **Interaktiv Biznes Dashboard:** Do'kon va restoranlar kesimida KPI, oylik dinamika, aspektlar tahlili, bizneslar reytingi, jonli sharh tekshirish, CSV orqali ommaviy tahlil va ML model hisoboti (`Confusion Matrix`, `F1-Score`).

## Loyiha tuzilishi
```text
GuestPulse/
├── app/
│   ├── main.py              # FastAPI backend va REST API
│   └── static/              # Biznes Dashboard (HTML, CSS, JS, Chart.js)
├── data/
│   └── uzbek_reviews.csv    # 600 ta o'zbekcha do'kon va restoran sharhlari
├── models/
│   ├── sentiment_pipeline.joblib
│   └── metrics.json         # Modellar taqqoslash va test metrikalari
├── src/
│   ├── data/generate_dataset.py
│   └── ml/
│       ├── preprocessing.py # O'zbekcha NLP normalizatsiya va aspektlar
│       └── train.py         # Model o'qitish va baholash
├── tests/
│   └── test_guestpulse.py   # Avtomatik testlar
└── requirements.txt
```

## Ishga tushirish
```bash
# 1. Kutubxonalarni o'rnatish
pip install -r requirements.txt

# 2. (Ixtiyoriy) Dataset va ML modelni qayta o'qitish
python src/data/generate_dataset.py
python src/ml/train.py

# 3. Dashboard va API serverni ishga tushirish
uvicorn app.main:app --reload
```
Brauzerda ochish: `http://127.0.0.1:8000`
