# Yakuniy loyiha: kartalar shartlari

## Umumiy shartlar (barcha kartalar uchun)

- Bitta karta tanlanadi. Karta tanlashga 5 daqiqa, ishga 55 daqiqa, keyin himoya.
- `KARTA`, `metrika`, `ishlat`, `xatolar` nomlari o'zgartirilmaydi.
- Kod har bir qadamdagi izoh ostiga yoziladi.
- 1-qadam: `KARTA` ga 1 dan 7 gacha butun son yoziladi.
- 2-qadam: fayl o'qiladi va ko'rsatiladi (nechta qator, qanday ustunlar).
- 3-qadam: model yaratiladi va o'rgatiladi.
- 4-qadam: `metrika` (son) va `metrika_nomi` (matn) yaratiladi.
- 5-qadam: `ishlat` funksiyasi yoziladi.
- 6-qadam: kamida 2 ta xato misol `xatolar` ro'yxatiga yig'iladi.
- 7-qadam: "Model qayerda va nega adashadi?" (2 ta misol va sababi) hamda 3 gaplik xulosa (qaysi model yaxshi, metrika nimani anglatadi, nimani yaxshilash mumkin). Raqam va misollar o'z natijalaringizdan olinadi.

## Baholash (10 ball)

| Qism | Ball |
|---|---|
| 4 ta test: karta, metrika, ishlat, xatolar | 4 |
| "Model qayerda va nega adashadi?" | 2 |
| Xulosa | 1 |
| Himoya: `ishlat` jonli ishlaydi (1) + 2 savol (2) | 3 |

Oxirida daftar saqlanadi va Submit bosiladi.

---

## 1-karta. Imtihon bali bashoratchisi

- **Ma'lumot:** `df = pd.read_csv("data/imtihon.csv")`
- **Model:** avval `train_test_split`, keyin `LinearRegression` va `DecisionTreeRegressor` (ikkalasi o'rgatiladi)
- **Metrika:** MAE, ya'ni o'rtacha xato (ball). Ikki modeldan yaxshisi tanlanadi
- **ishlat:** `ishlat(5, 80)` → son (ball)
- **Xatolar:** testda xatosi eng katta 3 ta qator

## 2-karta. Yetkazish kechikadimi?

- **Ma'lumot:** `pd.read_csv("data/yetkazish.csv")`, keyin `df["kechikdi"] = (df["daqiqa"] > 30).astype(int)`
- **Model:** avval `train_test_split`, keyin `LogisticRegression`, `DecisionTreeClassifier`, `KNeighborsClassifier` (uchalasi o'rgatiladi)
- **Metrika:** `accuracy_score`. Uch modeldan yaxshisi tanlanadi
- **ishlat:** `ishlat(8)` → 0 yoki 1
- **Xatolar:** testda bashorat haqiqatdan farq qilgan qatorlar (kamida 2 ta)

## 3-karta. Ekspert tizim: kompyuter nosozligi

- **Ma'lumot:** fayl yo'q. `QOIDALAR` ro'yxati o'zingiz tomonidan yoziladi (kamida 8 ta qoida)
- **Model:** `xulosa_chiqar(faktlar)`: to'g'ri zanjir, yangi fakt chiqmay qolguncha qoidalar qo'llanadi, izoh bilan
- **Metrika:** o'z sinov misollaringizda to'g'ri javoblar ulushi (kamida 5 ta misol)
- **ishlat:** `ishlat({"ekran qora", ...})` → tavsiyalar ro'yxati. Test `ishlat([])` deb chaqiradi
- **Xatolar:** tizim noto'g'ri javob bergan yoki javob topolmagan holatlar (kamida 2 ta)

## 4-karta. Kafe sharhlari: yaxshi yoki yomon

- **Ma'lumot:** `df = pd.read_csv("data/kafe.csv")`
- **Model:** avval `train_test_split`, keyin `CountVectorizer` (so'zlar qopi) + `LogisticRegression`
- **Metrika:** `accuracy_score`
- **ishlat:** `ishlat("Ovqat juda mazali")` → 0 yoki 1
- **Xatolar:** testda bashorat haqiqatdan farq qilgan qatorlar (kamida 2 ta)

## 5-karta. Python xatolari bo'yicha FAQ-bot

- **Ma'lumot:** `df = pd.read_csv("data/xatolar_faq.csv")`
- **Model:** `TfidfVectorizer` + `cosine_similarity`: eng o'xshash savolni topish
- **Metrika:** to'g'ri javoblar ulushi (kamida 6 ta misol, ulardan 2 tasi mavzuga aloqasiz)
- **ishlat:** `ishlat("NameError nima?")` → javob matni
- **Xatolar:** noto'g'ri javob berilgan yoki javob topilmagan savollar (kamida 2 ta)

## 6-karta. Hujjat bo'yicha savol-javob (RAG)

- **Ma'lumot:** `open("data/python_qollanma.txt", encoding="utf-8").read().split("\n\n")` (bo'laklar)
- **Model:** `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))` + `cosine_similarity`
- **Metrika:** to'g'ri javoblar ulushi (kamida 6 ta misol, ulardan 2 tasi mavzuga aloqasiz)
- **ishlat:** `ishlat("Funksiya nima?")` → javob + manba (test bo'sh bo'lmagan matn kutadi)
- **Xatolar:** noto'g'ri javob berilgan yoki javob topilmagan savollar (kamida 2 ta)

## 7-karta. Labirint agenti

- **Ma'lumot:** `open("data/labirint.txt", encoding="utf-8").read().split()` (labirint qatorlari)
- **Model:** `bfs` (eng qisqa yo'l), keyin Q-learning agentini o'rgatish
- **Metrika:** agent qadamlari soni minus BFS qadamlari soni (0 eng yaxshi)
- **ishlat:** `ishlat()` → agent yo'li (kataklar ro'yxati, kamida 2 ta katak)
- **Xatolar:** agent maqsadga yetolmaydigan boshlang'ich kataklar (kamida 2 ta)
