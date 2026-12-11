"""Generate a diverse, realistic Uzbek-language customer reviews dataset (Latin & Cyrillic)."""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

SEED = 42

BUSINESSES = {
    "Restoran": [
        ("Rayhon Milliy Taomlar", "Milliy taomlar"),
        ("Beshqozon Osh Markazi", "Milliy taomlar"),
        ("Oqtepa Lavash", "Fast Food"),
        ("Evos", "Fast Food"),
        ("Safia Qandolatchilik", "Kafe & Qandolat"),
        ("Bon! Kafe", "Kafe & Qandolat"),
        ("Chorsu Choyxonasi", "Milliy taomlar"),
        ("Tandir House", "Milliy taomlar"),
    ],
    "Do'kon": [
        ("Korzinka", "Supermarket"),
        ("Makro", "Supermarket"),
        ("Havas", "Supermarket"),
        ("Texnomart", "Elektronika"),
        ("Mediapark", "Elektronika"),
        ("Terra Pro", "Kiyim-kechak"),
        ("Respect Kiyim Do'koni", "Kiyim-kechak"),
        ("Baraka Market", "Supermarket"),
    ],
}

REST_POS_CLAUSES = [
    ["Ovqatlari juda mazali", "Osh va shashliklari og'izda eriydi", "Taomlari issiq va xushbo'y", "Kaboblari yumshoq va sersuv", "Lavash va burgerlari juda to'yimli", "Kofe va shirinliklari a'lo darajada", "Manti va somsalari uy taomidek mazali"],
    ["ofitsiantlar juda xushmuomala va chaqqon", "xizmat ko'rsatish darajasi yuqori", "buyurtmamiz 10 daqiqada tayyor bo'ldi", "yetkazib berish juda tez ishladi", "xodimlar tabassum bilan kutib olishadi", "stollar har doim toza va ozoda"],
    ["narxlari hamyonbop", "interyeri shinam va yorug'", "oilaviy tushlik qilish uchun ajoyib joy", "albatta yana kelamiz", "hammaga tavsiya qilaman", "do'stlar bilan borishga zo'r joy"],
]

REST_NEU_CLAUSES = [
    ["Ovqatlari yomon emas", "Taomlar ta'mi o'rtacha", "Menyuda tanlov yetarli", "Kofesi oddiyroq", "Porsiyasi me'yorida", "Lavashi yaxshi chiqqan", "Taomlari mazali"],
    ["lekin narxlari biroz balandroq", "ammo buyurtma sal kechikib keldi", "biroq dam olish kunlari joy topish qiyin", "faqat musiqa biroz baland qo'yilgan", "lekin xodimlar soni kamroq ko'rindi", "ammo avtoturargoh kichkina ekan"],
    ["umuman olganda bo'ladi", "kundalik tushlik uchun normal", "alohida ajralib turadigan jihati yo'q", "o'rtacha baho qo'ysa bo'ladi", "shunchaki oddiy joy"],
]

REST_NEG_CLAUSES = [
    ["Ovqatlari umuman mazali emas", "Taom sovuq va sho'r bo'lib keldi", "Go'shti yaxshi pishmagan ekan", "Kofesi suvdek bemaza", "Oshning guruchi ezilib ketgan", "Taom sifati juda yomon", "Ovqatlar yaxshi emas"],
    ["ofitsiantni 25 daqiqa kutdik", "xizmat ko'rsatish juda sekin va yomon", "administrator qo'pol muomala qildi", "yetkazib berish bir yarim soatga kechikdi", "stollar kir va idishlar yaxshi yuvilmagan", "hisobda ortiqcha summa qo'shib yozishibdi"],
    ["narxiga umuman arzimaydi", "boshqa bu yerga kelmaymiz", "juda hafsalamiz pir bo'ldi", "tavsiya qilmayman", "asabimiz buzildi"],
]

SHOP_POS_CLAUSES = [
    ["Mahsulotlar har doim yangi va sarxil", "Meva-sabzavotlar sifati a'lo", "Kiyimlarning matosi sifatli va tikilishi chiroyli", "Texnika mahsulotlariga rasmiy kafolat berishdi", "Non va pishiriqlar bo'limi juda zo'r", "Assortimenti juda keng"],
    ["kassada navbat yo'q", "sotuvchilar juda muloyim va yordamga tayyor", "narxlar hamyonbop va chegirmalar ko'p", "do'kon ichi keng va tartibli", "onlayn buyurtma o'sha kuni yetib keldi", "bo'lib to'lash shartlari qulay"],
    ["doim shu do'kondan xarid qilaman", "hammaga tavsiya qilaman", "xariddan juda mamnunman", "rahmat, barakalla!", "sifatiga gap yo'q"],
]

SHOP_NEU_CLAUSES = [
    ["Do'kon assortimenti yomon emas", "Mahsulotlar sifati o'rtacha", "Oddiy supermarket", "Kiyimlar ko'rinishi yaxshi", "Narxlar bozor bilan deyarli bir xil", "Tovarlar yangi"],
    ["lekin kechqurun kassada biroz navbat bo'ladi", "ammo mening o'lchamim tugab qolgan ekan", "biroq ba'zi narsalar sal qimmatroq", "faqat sotuvchilar biroz band ko'rindi", "lekin yetkazib berish vaqti aniq emas"],
    ["uyga yaqin bo'lgani uchun kirib turaman", "kundalik xaridlar uchun bo'ladi", "o'rtacha xizmat", "yomon ham emas, zo'r ham emas"],
]

SHOP_NEG_CLAUSES = [
    ["Muddati o'tgan mahsulotni sotishayotgan ekan", "Meva-sabzavotlar ezilgan va sifatsiz", "Kiyim bir yuvishda rangi chiqib ketdi", "Sotib olgan texnikam 2 kunda buzilib qoldi", "Mahsulot sifati umuman yaxshi emas", "Tovarlar eskirib qolgan"],
    ["kassada 25 daqiqa navbatda turdik", "sotuvchi mijoz bilan qo'pol gaplashdi", "peshtaxtadagi narx bilan kassadagi narx mos kelmadi", "qaytarib berish xizmati juda yomon", "do'kon ichi tartibsiz va yoqimsiz hid bor"],
    ["narxlari haddan tashqari qimmat", "boshqa bu do'konga kirmayman", "mijozlarga hurmat yo'q ekan", "pulga achinadi odam", "tavsiya qilmayman"],
]

# Real-world short, colloquial, and Cyrillic reviews (for genuine generalization)
REALISTIC_EXTRAS = [
    ("Restoran", "positive", 5, "Zo'r joy, oshga gap yo'q!"),
    ("Restoran", "positive", 5, "Овқатлари жуда мазали, хизмат аъло даражада!"),
    ("Restoran", "positive", 4, "Kabob va salatlar mazali, tez olib kelishdi."),
    ("Restoran", "positive", 5, "Чойхона тоза ва шинам, оилавий боришга зўр."),
    ("Restoran", "neutral", 3, "Yomon emas, lekin narxi qimmatroq."),
    ("Restoran", "neutral", 3, "Овқати яхши, фақат официантни озроқ кутдик."),
    ("Restoran", "neutral", 3, "O'rtacha kafe, alohida maqtaydigan joyi yo'q."),
    ("Restoran", "negative", 1, "Mazasi yo'q, sovuq olib kelishdi."),
    ("Restoran", "negative", 1, "Официант қўпол муомала қилди, бошқа келмаймиз."),
    ("Restoran", "negative", 2, "Narxi juda qimmat, porsiyasi kichkina."),
    ("Do'kon", "positive", 5, "Mahsulotlar yangi, kassa tez ishlaydi."),
    ("Do'kon", "positive", 5, "Дўкон жуда тартибли, нархлари ҳамёнбоп."),
    ("Do'kon", "positive", 4, "Chegirmalar zo'r, xizmat ko'rsatish yaxshi."),
    ("Do'kon", "neutral", 3, "Oddiy do'kon, ba'zi narsalar qimmat."),
    ("Do'kon", "neutral", 3, "Кассада бироз навбат бор, лекин умуман яхши."),
    ("Do'kon", "neutral", 4, "Assortiment yaxshi, faqat avtoturargoh tor."),
    ("Do'kon", "negative", 1, "Muddati o'tgan mahsulot chiqdi, juda yomon!"),
    ("Do'kon", "negative", 1, "Нархлар жуда қиммат, сотувчилар эътиборсиз."),
    ("Do'kon", "negative", 2, "Sifati past, qaytarib berish muammo bo'ldi."),
]

APOSTROPHE_VARIANTS = ["'", "‘", "’"]


def vary_apostrophes(text: str, rng: random.Random) -> str:
    """Randomly vary Uzbek apostrophe style to mimic real user input."""
    choice = rng.choice(APOSTROPHE_VARIANTS)
    return text if choice == "'" else text.replace("'", choice)


def compose_review(clauses: list[list[str]], rng: random.Random) -> str:
    """Combine 2 or 3 independent clauses with natural punctuation."""
    c1 = rng.choice(clauses[0])
    c2 = rng.choice(clauses[1])
    use_third = rng.random() < 0.65
    if use_third:
        c3 = rng.choice(clauses[2])
        sep1 = rng.choice([", ", ". ", " — "])
        sep2 = rng.choice([", ", ". "])
        text = f"{c1}{sep1}{c2}{sep2}{c3}."
    else:
        sep = rng.choice([", ", ". "])
        text = f"{c1}{sep}{c2}."
    return vary_apostrophes(text, rng)


def build_dataset(target_per_group: int = 110) -> pd.DataFrame:
    """Build a diverse, balanced Uzbek review dataset across Restoran and Do'kon."""
    rng = random.Random(SEED)
    end_date = datetime(2026, 12, 10)
    start_date = end_date - timedelta(days=180)

    pools = {
        ("Restoran", "positive"): (REST_POS_CLAUSES, [5, 5, 5, 4]),
        ("Restoran", "neutral"): (REST_NEU_CLAUSES, [3, 3, 4, 3]),
        ("Restoran", "negative"): (REST_NEG_CLAUSES, [1, 1, 2, 1]),
        ("Do'kon", "positive"): (SHOP_POS_CLAUSES, [5, 5, 4, 5]),
        ("Do'kon", "neutral"): (SHOP_NEU_CLAUSES, [3, 3, 4, 3]),
        ("Do'kon", "negative"): (SHOP_NEG_CLAUSES, [1, 1, 2, 1]),
    }

    rows = []
    seen_texts = set()
    review_id = 1

    # Add realistic short & Cyrillic examples first
    for category, sentiment, rating, text in REALISTIC_EXTRAS:
        business_name, subcategory = rng.choice(BUSINESSES[category])
        days_offset = rng.randint(0, 180)
        date_str = (start_date + timedelta(days=days_offset)).strftime("%Y-%m-%d")
        seen_texts.add(text.lower())
        rows.append(
            {
                "id": review_id,
                "date": date_str,
                "business_name": business_name,
                "category": category,
                "subcategory": subcategory,
                "rating": rating,
                "review_text": text,
                "sentiment": sentiment,
            }
        )
        review_id += 1

    for (category, sentiment), (clauses, rating_choices) in pools.items():
        count = sum(1 for r in rows if r["category"] == category and r["sentiment"] == sentiment)
        attempts = 0
        while count < target_per_group and attempts < target_per_group * 30:
            attempts += 1
            text = compose_review(clauses, rng)
            norm_key = text.lower()
            if norm_key in seen_texts:
                continue
            seen_texts.add(norm_key)

            business_name, subcategory = rng.choice(BUSINESSES[category])
            days_offset = rng.randint(0, 180)
            date_str = (start_date + timedelta(days=days_offset)).strftime("%Y-%m-%d")
            rating = rng.choice(rating_choices)

            rows.append(
                {
                    "id": review_id,
                    "date": date_str,
                    "business_name": business_name,
                    "category": category,
                    "subcategory": subcategory,
                    "rating": rating,
                    "review_text": text,
                    "sentiment": sentiment,
                }
            )
            review_id += 1
            count += 1

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df["id"] = range(1, len(df) + 1)
    return df


def main() -> None:
    out_path = Path(__file__).resolve().parents[2] / "data" / "uzbek_reviews.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = build_dataset(target_per_group=110)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} reviews to {out_path}")
    print(df.groupby(["category", "sentiment"]).size())


if __name__ == "__main__":
    main()
