# Barcha topshiriqlar

- 04-klass-va-regressiya (topshiriq.ipynb)
- 06-ekspert-tizim (topshiriq.ipynb)
- 10-tayyor-model (Tayyor_model.ipynb)
- 11-tayyor-model-hf (Tayyor_model.ipynb)
- 15-savol-javob (Savol_javob.ipynb)
- 16-pytorch-asoslari (PyTorch_asoslari.ipynb)
- 17-agent (Agent.ipynb)
- 19-embedding-rag (RAG.ipynb)
- 20-yakuniy-loyiha (Yakuniy_loyiha.ipynb)


---

# 04-klass-va-regressiya — topshiriq.ipynb

**[Ishni topshirish](/jupyter/services/school/submit-page/l/4)**

# Klassifikatsiya va regressiya algoritmlarini bitta datasetda qiyoslash

**Sunʼiy intellekt texnologiyalari (SIT404) · Laboratoriya mashgʻuloti**

Shu paytgacha model **son** bashorat qildi: narx, ball. Bugun model **sinf** ham bashorat qiladi: «oʻtdi» yoki «oʻtmadi». Bitta maʼlumotda uchta algoritmni ikkala masalada solishtiramiz va qaysi biri yaxshiroq ekanini test qismdagi baho bilan aniqlaymiz.

Tartib: Asosiy tushunchalar → Namuna → 1–5-bosqichlar. Topshiriqlar avtomatik tekshiriladi, jami **10 ball**. Katakchalarni yuqoridan pastga tartib bilan ishga tushiring. «Tekshiruv» katakchalarini oʻzgartirmang.

## Atamalar lugʻati

Darsda uchraydigan barcha atamalar shu yerda jamlangan. Biror soʻz tushunarsiz boʻlsa, shu jadvalga qayting.

### Maʼlumot va model

| Atama | Maʼnosi | Misol |
|---|---|---|
| Maʼlumot (dataset) | Jadval koʻrinishidagi misollar toʻplami. Odatda CSV faylda saqlanadi. | `imtihon.csv` — 120 talaba haqidagi jadval. |
| Misol (qator) | Jadvalning bitta qatori — bitta obyekt haqidagi yozuv. | Bitta talaba: 5.5 soat, 84% davomat, 69 ball. |
| Ustun | Barcha misollar uchun bitta xususiyat. | `soat`, `davomat`, `ball`. |
| Belgi | Model bashorat uchun foydalanadigan ustun. Yangi misolda u **oldindan maʼlum** boʻladi. Odatda `X` harfi bilan belgilanadi. | `soat` — talaba necha soat tayyorlangani. |
| Javob (maqsad) | Model topishi kerak boʻlgan ustun. Odatda `y` harfi bilan belgilanadi. | `ball` yoki `otdi`. |
| Model | Belgidan javobni topadigan qoida. Qoidani odam yozmaydi: model uni misollardan oʻzi topadi. | Masalan, «ball ≈ 6 × soat + 30» koʻrinishidagi qoida. |
| Algoritm | Qoidani topish usuli. Har xil algoritm har xil koʻrinishdagi qoida topadi. | Chiziqli model, qoʻshnilar usuli, qaror daraxti. |
| Oʻqitish (`fit`) | Modelga misollar va ularning javoblarini berib, qoidani topdirish. | `model.fit(X_train, y_train)` |
| Bashorat (`predict`) | Oʻqitilgan modeldan yangi misol uchun javob soʻrash. | `model.predict(X_test)` |
| Oʻquv qism (train) | Model oʻqitiladigan misollar. | 120 ta misoldan 90 tasi. |
| Test qism (test) | Model **koʻrmagan** misollar. Modelga baho faqat shu yerda qoʻyiladi — imtihonda oldin koʻrilmagan savol berilgani kabi. | Qolgan 30 tasi. |
| Yodlash (overfitting) | Model oʻquv misollarini yod olib qoʻyadi: oʻquv qismda deyarli adashmaydi, yangi misollarda esa yomon ishlaydi. | Juda chuqur daraxt (5-bosqich). |

### Masala turlari

| Atama | Maʼnosi | Misol |
|---|---|---|
| Regressiya | Javob — son. U istalgan qiymatni olishi mumkin. | Ball: 73 yoki 58.5; yetkazish vaqti: 27 daqiqa. |
| Klassifikatsiya | Javob — bir nechta tayyor variantdan biri (sinf). | Oʻtdi / oʻtmadi; kechikdi / kechikmadi. |
| Sinf | Klassifikatsiyadagi javob varianti. Kompyuter sonlar bilan ishlagani uchun sinflarni 1 va 0 bilan yozamiz. | 1 — oʻtdi, 0 — oʻtmadi. |
| Chegara | Sonni sinfga aylantiradigan qiymat. | 60 va undan koʻp ball — oʻtdi (1), kam — oʻtmadi (0). |

### Baholash

| Atama | Maʼnosi | Misol |
|---|---|---|
| Xato | Bitta misolda haqiqiy javob bilan bashorat orasidagi farq. Ishorasi olinmaydi: −5 ham, +5 ham — 5 birlik xato. | Haqiqiy ball 70, bashorat 65 → xato 5. |
| MAE (Mean Absolute Error — oʻrtacha mutlaq xato) | Regressiya bahosi: barcha xatolarning oʻrtachasi, yaʼni model oʻrtacha necha birlikka adashadi. **Qancha kichik boʻlsa, shuncha yaxshi.** | MAE = 4.2 — model balni oʻrtacha 4.2 ballga adashtiradi. |
| Aniqlik (accuracy) | Klassifikatsiya bahosi: toʻgʻri javoblar ulushi, 0 dan 1 gacha. **Qancha katta boʻlsa, shuncha yaxshi.** | 0.9 — 10 ta javobdan 9 tasi toʻgʻri. |

### Algoritmlar va ularning sozlamalari

| Atama | Maʼnosi |
|---|---|
| Chiziqli model (`LinearRegression`) | Nuqtalar orasidan eng mos toʻgʻri chiziqni oʻtkazadi: `javob = w × belgi + b`. `w` — belgi 1 ga oshganda javob qanchaga oʻzgarishi, `b` — belgi 0 boʻlgandagi javob. Faqat son beradi. |
| Qoʻshnilar usuli (KNN, k-Nearest Neighbors — k ta eng yaqin qoʻshni) | Yangi misolga eng yaqin `k` ta oʻquv misolini topadi. Regressiyada ularning javoblari oʻrtachasini, klassifikatsiyada koʻpchilik tanlagan sinfni beradi. |
| Qaror daraxti (Decision Tree) | Ketma-ket «ha / yoʻq» savollar beradi (masalan, `soat <= 5.4`) va oxirgi savoldan keyin javob aytadi. Savollarni model oʻzi topadi. |
| Giperparametr | Model oʻzi topmaydigan, biz oldindan beradigan sozlama. Masalan, `n_neighbors=5`, `max_depth=2`. |
| `n_neighbors` | Qoʻshnilar usulida nechta qoʻshniga qarash (`k`). |
| `max_depth` | Daraxtda ketma-ket eng koʻpi bilan nechta savol berish mumkin (daraxt chuqurligi). |
| `random_state` | Tasodifiylikni «muzlatadigan» son: bir xil son — har safar bir xil natija. Sonning oʻzi muhim emas, lekin topshiriqlarda koʻrsatilgan sonni oʻzgartirmang, aks holda natija tekshiruvga mos kelmaydi. |
| `...Regressor` / `...Classifier` | Algoritm nomining oxiri: `Regressor` — son beradi, `Classifier` — sinf beradi. |

## Asosiy tushunchalar

| Tushuncha | Pythonda | Maʼnosi |
|---|---|---|
| Regressiya | `...Regressor`, `LinearRegression` | Javob — **son**: ball 73, narx 25000. Baho — MAE (oʻrtacha necha birlikka adashadi). |
| Klassifikatsiya | `...Classifier` | Javob — **sinf**: oʻtdi / oʻtmadi, kechikdi / kechikmadi. Sinflarni 1 va 0 bilan yozamiz. |
| Aniqlik (accuracy) | `accuracy_score(y_test, bashorat)` | Toʻgʻri javoblar ulushi: 0.9 — 10 tadan 9 tasi toʻgʻri. Qancha katta boʻlsa, shuncha yaxshi. |
| Chiziq + chegara | `(model.predict(X) >= 60).astype(int)` | Regressiya modeli sonni topadi, keyin uni chegara bilan solishtiramiz: 60 va undan koʻp — oʻtdi. |
| Qoʻshnilar usuli (KNN) | `KNeighborsRegressor(n_neighbors=5)`, `KNeighborsClassifier(n_neighbors=5)` | 5 ta eng yaqin misolga qaraydi. Regressiyada — ularning oʻrtachasi, klassifikatsiyada — koʻpchilik ovozi. |
| Qaror daraxti | `DecisionTreeRegressor(max_depth=2)`, `DecisionTreeClassifier(max_depth=2)` | if-else savollar zanjiri. Savollarni model oʻzi topadi. `max_depth` — ketma-ket savollar soni (chuqurlik). |

**Eslatma:** algoritm nomining oxiriga qarang: `Regressor` — son beradi, `Classifier` — sinf beradi. Chiziqli model kechagidek son beradi.

**Chiziqli model** — oʻtgan darsdagi model: u nuqtalar orasidan eng mos toʻgʻri chiziqni oʻtkazadi, `ball = w × soat + b`. `w` va `b` ni model misollardan oʻzi topadi.

**Ish tartibi har doim bir xil:** maʼlumotni oʻquv va test qismga boʻlamiz → modelni oʻquv qismda oʻqitamiz (`fit`) → test qism uchun bashorat olamiz (`predict`) → bashoratni haqiqiy javob bilan solishtirib, baho qoʻyamiz (MAE yoki aniqlik). Algoritm oʻzgarsa ham, shu toʻrt qadam oʻzgarmaydi.

### Qoʻlda: aniqlik

Model 5 ta talaba uchun «oʻtdi» (1) yoki «oʻtmadi» (0) deb bashorat qildi. Nechtasi toʻgʻri?

```python
import numpy as np
import pandas as pd

haqiqiy = np.array([1, 0, 1, 1, 0])
bashorat = np.array([1, 0, 0, 1, 1])
print("To'g'rimi:", haqiqiy == bashorat)
print("Aniqlik:", (haqiqiy == bashorat).mean())
```

5 tadan 3 tasi toʻgʻri — aniqlik 0.6. `True` 1 deb, `False` 0 deb sanaladi, shuning uchun `.mean()` toʻgʻri javoblar ulushini beradi.

### Qoʻlda: MAE

Regressiyada javob — son, shuning uchun «toʻgʻri / notoʻgʻri» deb sanab boʻlmaydi: 64 ball 65 ga juda yaqin, lekin teng emas. Shuning uchun model **qanchaga** adashganini oʻlchaymiz. Model 3 ta talabaning balini bashorat qildi:

```python
haqiqiy_ball = np.array([70, 50, 80])
bashorat_ball = np.array([65, 55, 90])
xato = np.abs(haqiqiy_ball - bashorat_ball)
print("Xatolar:", xato)
print("MAE:", round(xato.mean(), 2))
```

Xatolar: 5, 5 va 10. Ayirma manfiy chiqsa ham (50 − 55 = −5) xato sifatida 5 olinadi — mutlaq qiymat (`abs`) shuning uchun kerak. Aks holda +5 va −5 bir-birini yoʻqqa chiqarib, model adashmagandek koʻrinar edi. MAE = (5 + 5 + 10) / 3 ≈ 6.67: model balni oʻrtacha 6.67 ballga adashtiradi.

### Qoʻlda: qoʻshnilar usuli

**Qanday ishlaydi.** Qoʻshnilar usuli «menga oʻxshaganlar nima qilgan boʻlsa, men ham shunday qilaman» degan fikrga asoslanadi:

1. Yangi misoldan har bir oʻquv misoligacha **masofani** hisoblaymiz. Belgi bitta boʻlsa, masofa — oddiy farq (ishorasiz): `|soat − 5|`.
2. Misollarni masofa boʻyicha saralaymiz va eng yaqin `k` tasini olamiz (`k` — `n_neighbors`).
3. Regressiyada javob — shu `k` ta qoʻshni javoblarining oʻrtachasi. Klassifikatsiyada — ular orasida koʻp uchragan sinf (koʻpchilik ovozi).

Bu usul oʻqitish paytida hech qanday qoida hisoblamaydi: u oʻquv misollarini eslab qoladi, asosiy ish esa bashorat paytida bajariladi. `k` kichik boʻlsa (masalan, 1), model bitta qoʻshniga ishonadi va tasodifiy misollarga aldanadi. `k` juda katta boʻlsa, uzoqdagi misollar ham hisobga kiradi va javob hamma uchun deyarli bir xil boʻlib qoladi. Klassifikatsiyada ovozlar teng chiqmasligi uchun `k` odatda toq olinadi (3, 5).

8 ta talaba bor. Yangi talaba 5 soat tayyorlandi. Unga soati boʻyicha eng yaqin 5 talabani topamiz.

```python
import numpy as np
import pandas as pd
kichik = pd.DataFrame({
    "soat": [1.0, 2.5, 3.5, 4.0, 4.5, 5.5, 6.0, 8.0],
    "ball": [35, 45, 50, 58, 62, 66, 70, 80],
})
kichik["otdi"] = (kichik["ball"] >= 60).astype(int)
kichik["masofa"] = (kichik["soat"] - 5.0).abs()
yaqin = kichik.sort_values("masofa").head(5)
print(yaqin)
print("Regressiya — o'rtacha ball:", yaqin["ball"].mean())
print("Klassifikatsiya — o'tganlar ovozi:", yaqin["otdi"].sum(), "/ 5")
```

Masofa — soatlar farqi. Eng yaqin 5 talabaning oʻrtacha bali 61.2 — bu regressiya javobi. 5 tadan 3 tasi oʻtgan — koʻpchilik «oʻtdi» dedi, bu klassifikatsiya javobi. Endi xuddi shu ishni tayyor model bajaradi:

Kodda: `fit` — modelga oʻquv misollarini va javoblarni beradi, `predict` — yangi misol uchun javob soʻraydi. Belgini ikki qavs bilan olamiz — `kichik[["soat"]]`, chunki model belgilarni jadval koʻrinishida kutadi. Yangi misol ham jadval boʻlishi kerak, shuning uchun `yangi` ni `pd.DataFrame` bilan yasaymiz.

```python
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier

yangi = pd.DataFrame({"soat": [5.0]})

r = KNeighborsRegressor(n_neighbors=5)
r.fit(kichik[["soat"]], kichik["ball"])
print("Model — ball:", r.predict(yangi)[0])

k = KNeighborsClassifier(n_neighbors=5)
k.fit(kichik[["soat"]], kichik["otdi"])
print("Model — o'tdimi:", k.predict(yangi)[0])
```

Javoblar qoʻlda hisoblaganimiz bilan bir xil. Kechagi «yodlovchi» model ham shu usul edi, faqat 1 ta qoʻshni bilan.

### Qoʻlda: qaror daraxti

**Qanday ishlaydi.** Qaror daraxti — «ha / yoʻq» savollar zanjiri, xuddi «Oʻylagan narsamni top» oʻyinidagi kabi. Har bir savol misollarni ikki guruhga ajratadi: savolga «ha» deb javob berganlar va «yoʻq» deganlar.

- **Savol (tugun)** — `soat <= 4.25` kabi shart.
- **Barg** — savollar tugagan joy; u yerda javob aytiladi. Klassifikatsiyada bu bargga tushgan oʻquv misollari orasida koʻp uchragan sinf, regressiyada — ularning oʻrtacha javobi.
- **Chuqurlik** (`max_depth`) — tepadan bargga qadar eng koʻpi bilan nechta savol beriladi.

Savolni model qanday tanlaydi? U barcha mumkin boʻlgan chegaralarni sinab koʻradi (har ikki qoʻshni qiymatning oʻrtasi: masalan, 4.0 va 4.5 → 4.25) va guruhlarni eng **toza** qiladiganini oladi. Toza guruhda deyarli bitta sinf misollari boʻladi: masalan, hammasi oʻtgan yoki hammasi oʻtmagan. Regressiyada esa guruh ichidagi javoblar bir-biriga imkon qadar yaqin boʻlishi kerak. Chuqurlik juda katta boʻlsa, daraxt deyarli har bir oʻquv misoliga alohida barg ajratib, ularni yod olishi mumkin.

Daraxt maʼlumotga qarab savol tuzadi. Eng sodda daraxt — bitta savol (`max_depth=1`).

```python
from sklearn.tree import DecisionTreeClassifier, export_text

d = DecisionTreeClassifier(max_depth=2, random_state=0)
d.fit(kichik[["soat"]], kichik["otdi"])
print(export_text(d, feature_names=["soat"]))
```

Natijani oʻqish: har bir `|---` qatori — daraxtning bitta tarmogʻi. `soat <= 4.25` — savolning «ha» tarmogʻi, `soat >  4.25` — «yoʻq» tarmogʻi. Chuqurroq tarmoqlar oʻngroqqa surib yoziladi.

`class: 0` — oʻtmadi, `class: 1` — oʻtdi. Model 8 ta misoldan oʻzi topgan qoida — oddiy if-else:

```python
if soat <= 4.25:
    javob = 0    # o'tmadi
else:
    javob = 1    # o'tdi
```

Yangi talaba 5 soat tayyorlandi: 5 > 4.25 → oʻtdi. `max_depth=2` boʻlsa, daraxt har bir javobdan keyin yana bitta savol beradi.

## Pythonda uchraydigan buyruqlar

Namuna va topshiriqlardagi kod shu buyruqlardan tuziladi. Kodni oʻqiyotganda biror qator tushunarsiz boʻlsa, shu jadvalga qayting.

### NumPy va pandas

| Buyruq | Nima qiladi |
|---|---|
| `import numpy as np` | NumPy kutubxonasini `np` qisqa nomi bilan ulaydi. NumPy sonlar massivlari bilan ishlaydi. |
| `import pandas as pd` | pandas kutubxonasini `pd` qisqa nomi bilan ulaydi. pandas jadvallar bilan ishlaydi. |
| `np.array([1, 0, 1])` | Sonlar massivi. Massivlar element-element hisoblanadi: `a == b` har bir juftni alohida solishtiradi, `a - b` har bir juftning ayirmasini beradi. |
| `pd.read_csv("data/imtihon.csv")` | CSV fayldan jadval (DataFrame) oʻqiydi. |
| `pd.DataFrame({...})` | Lugʻatdan jadval yasaydi: kalit — ustun nomi, qiymat — ustundagi qiymatlar. |
| `df.head()` | Jadvalning birinchi 5 qatorini koʻrsatadi. |
| `df["ball"]` | Bitta qavs — bitta ustun (Series). Javob `y` shunday olinadi. |
| `df[["soat"]]` | Ikki qavs — bitta ustundan iborat **jadval**. Belgilar `X` doim jadval boʻlishi kerak, chunki belgilar bir nechta boʻlishi mumkin: `df[["soat", "davomat"]]`. |
| `df["ball"] >= 60` | Har bir qator uchun `True` (ha) yoki `False` (yoʻq). |
| `.astype(int)` | `True` ni 1 ga, `False` ni 0 ga aylantiradi. |
| `.mean()` | Oʻrtacha qiymat. `True` / `False` qatorida bu `True` lar ulushi. |
| `.abs()`, `np.abs()` | Mutlaq qiymat (ishorasiz son): −5 → 5. |
| `.value_counts()` | Har bir qiymat necha marta uchraganini sanaydi: nechta 1 va nechta 0. |
| `.sort_values("masofa")` | Qatorlarni ustun boʻyicha oʻsish tartibida saralaydi. |
| `np.arange(0.5, 10.01, 0.1)` | 0.5 dan 10 gacha 0.1 qadam bilan sonlar ketma-ketligi. Grafikda silliq chiziq chizish uchun kerak. |

### scikit-learn

| Buyruq | Nima qiladi |
|---|---|
| `from sklearn... import ...` | scikit-learn (`sklearn`) — mashinali oʻqitish kutubxonasi. Undan kerakli algoritm va funksiyalarni ulaymiz. |
| `train_test_split(df, test_size=0.25, random_state=3)` | Jadvalni tasodifiy ikki qismga boʻladi: 25% — test, 75% — oʻquv. Ikki natija qaytaradi, shuning uchun `train, test = ...` deb yoziladi. |
| `model = LinearRegression()` | Hali oʻqitilmagan model yaratadi. |
| `model.fit(X, y)` | Oʻqitish: model `X` va `y` dan qoida topadi. |
| `model.predict(X)` | `X` ning har bir qatori uchun bashorat qaytaradi (massiv). |
| `mean_absolute_error(haqiqiy, bashorat)` | MAE ni hisoblaydi. |
| `accuracy_score(haqiqiy, bashorat)` | Aniqlikni hisoblaydi. Avval haqiqiy javoblar, keyin bashorat beriladi. |
| `export_text(daraxt, feature_names=["soat"])` | Daraxt topgan savollarni matn koʻrinishida chiqaradi. |

### Lugʻat va sikl

| Buyruq | Nima qiladi |
|---|---|
| `{"Chiziq": LinearRegression(), ...}` | Lugʻat (dict): har bir kalitga (nomga) bitta qiymat (model) mos keladi. |
| `mae = {}` | Boʻsh lugʻat. `mae["Chiziq"] = 4.2` unga yangi kalit va qiymat qoʻshadi. |
| `for nom, model in regressorlar.items():` | Sikl: lugʻatdagi har bir juft uchun ichki (surib yozilgan) kod bir marta bajariladi. `nom` — kalit, `model` — qiymat. |
| `round(x, 2)` | Sonni verguldan keyin 2 xonagacha yaxlitlaydi. |

### Grafik (matplotlib)

| Buyruq | Nima qiladi |
|---|---|
| `import matplotlib.pyplot as plt` | Grafik chizish kutubxonasini `plt` nomi bilan ulaydi. |
| `plt.scatter(x, y)` | Nuqtalar grafigi: har bir misol — bitta nuqta. |
| `plt.plot(x, y)` | Nuqtalarni chiziq bilan tutashtiradi. Model bashoratini chizish uchun ishlatamiz. |
| `plt.axhline(60)` | 60 balandlikda gorizontal chiziq chizadi. |
| `plt.xlabel(...)`, `plt.ylabel(...)` | Gorizontal va vertikal oʻqlarning nomi. |
| `label="..."`, `plt.legend()` | Har bir chiziqqa nom beradi va nomlar roʻyxatini grafikda koʻrsatadi. |
| `plt.show()` | Grafikni koʻrsatadi. |

## Namuna: qadamma-qadam

`data/imtihon.csv` — kechagi maʼlumot, endi 120 talaba. Bitta belgi — `soat`. Ikki masala: balni bashorat qilish (regressiya) va «oʻtdi / oʻtmadi» ni bashorat qilish (klassifikatsiya).

**1-qadam. Maʼlumot va sinf ustuni.** 60 va undan koʻp ball — oʻtdi (1).

```python
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, export_text
from sklearn.metrics import mean_absolute_error, accuracy_score

df = pd.read_csv("data/imtihon.csv")
df["otdi"] = (df["ball"] >= 60).astype(int)
print(df.head())
print(df["otdi"].value_counts())
```

**2-qadam. Ikki qismga boʻlish.** Butun jadvalni boʻlamiz: `train` va `test` ikkala javob ustunini (`ball`, `otdi`) oʻzida saqlaydi.

`test_size=0.25` — misollarning chorak qismi (120 tadan 30 tasi) testga ajratiladi. Qatorlar tasodifiy tanlanadi; `random_state=3` tasodifni «muzlatadi» — kodni qayta ishga tushirsangiz ham boʻlinish oʻzgarmaydi. `X_train` va `X_test` — belgilar (ikki qavs bilan olingan jadval). Javobni esa kerakli paytda olamiz: regressiya uchun `train["ball"]`, klassifikatsiya uchun `train["otdi"]`.

```python
train, test = train_test_split(df, test_size=0.25, random_state=3)
X_train = train[["soat"]]
X_test = test[["soat"]]
print("O'quv:", len(train), " Test:", len(test))
```

**3-qadam. Regressiya: uch algoritm, javob — ball.** Modellarni lugʻatga joylab, sikl bilan oʻqitamiz.

Lugʻatning kaliti — model nomi, qiymati — modelning oʻzi. `for nom, model in regressorlar.items():` sikli har bir model uchun bir xil uch ishni bajaradi: modelni oʻquv qismda oʻqitadi, test qism uchun bashorat oladi va MAE ni `mae` lugʻatiga model nomi bilan yozadi. Bir xil kodni uch marta yozish oʻrniga sikl ishlatamiz.

```python
regressorlar = {
    "Chiziq": LinearRegression(),
    "Qo'shnilar": KNeighborsRegressor(n_neighbors=5),
    "Daraxt": DecisionTreeRegressor(max_depth=2, random_state=0),
}
mae = {}
for nom, model in regressorlar.items():
    model.fit(X_train, train["ball"])
    mae[nom] = mean_absolute_error(test["ball"], model.predict(X_test))
    print(nom, "— MAE:", round(mae[nom], 1))
```

**4-qadam. Grafik.** Chiziq — toʻgʻri chiziq, qoʻshnilar va daraxt — zinapoya. Qizil chiziq — oʻtish chegarasi.

`x` — 0.5 dan 10 soatgacha 0.1 qadamli qiymatlar jadvali. Har bir model shu qiymatlar uchun bashorat qiladi, `plt.plot` esa bashoratlarni chiziq qilib tutashtiradi — shunda modelning «qoidasi» koʻrinadi. Zinapoya shunday paydo boʻladi: qoʻshnilar usuli va daraxt bir-biriga yaqin soatlar uchun bir xil javob beradi, javob faqat maʼlum nuqtalarda sakrab oʻzgaradi.

```python
x = pd.DataFrame({"soat": np.arange(0.5, 10.01, 0.1)})
plt.scatter(train["soat"], train["ball"], color="lightgray", label="O'quv qism")
for nom, model in regressorlar.items():
    plt.plot(x["soat"], model.predict(x), label=nom)
plt.axhline(60, color="red", linestyle="--", label="O'tish chegarasi")
plt.xlabel("Tayyorlanish, soat")
plt.ylabel("Ball")
plt.legend()
plt.show()
```

**5-qadam. Klassifikatsiya: uch algoritm, javob — oʻtdi / oʻtmadi.** Chiziqli model uchun yangi model kerak emas: balni bashorat qilib, 60 bilan solishtiramiz.

`chiziq.predict(X_test) >= 60` har bir bashorat qilingan ballni 60 bilan solishtiradi (`True` / `False`), `.astype(int)` esa ularni 1 / 0 ga aylantiradi. Qoʻshnilar usuli va daraxt uchun `...Classifier` modellarini toʻgʻridan-toʻgʻri `otdi` ustunida oʻqitamiz — ular darhol 0 yoki 1 beradi.

```python
aniqlik = {}

chiziq = regressorlar["Chiziq"]
bashorat = (chiziq.predict(X_test) >= 60).astype(int)
aniqlik["Chiziq"] = accuracy_score(test["otdi"], bashorat)

qoshni = KNeighborsClassifier(n_neighbors=5)
qoshni.fit(X_train, train["otdi"])
aniqlik["Qo'shnilar"] = accuracy_score(test["otdi"], qoshni.predict(X_test))

daraxt = DecisionTreeClassifier(max_depth=1, random_state=0)
daraxt.fit(X_train, train["otdi"])
aniqlik["Daraxt"] = accuracy_score(test["otdi"], daraxt.predict(X_test))

for nom in aniqlik:
    print(nom, "— aniqlik:", round(aniqlik[nom], 2))
```

**6-qadam. Daraxt qanday qaror qiladi?** Model topgan savollarni oʻqiymiz. 5 soat tayyorlangan talaba uchun yoʻlni yuqoridan pastga kuzating.

```python
print(export_text(daraxt, feature_names=["soat"]))
print("5 soat uchun javob:", daraxt.predict(pd.DataFrame({"soat": [5.0]}))[0])
```

Birinchi savol: `soat <= 5.40`. Ikkinchi savollar javobni oʻzgartirmaydi — ikkala tomonda ham sinf bir xil. Daraxt guruhlarni «tozaroq» qilish uchun savol berdi, lekin javob shu birinchi savoldayoq aniq: 5.4 soatdan kam — oʻtmadi, koʻp — oʻtdi. 5 soat uchun: 5 ≤ 5.4 → oʻtmadi.

**7-qadam. Yakuniy jadval — qiyoslash.**

`pd.DataFrame({...})` ikki lugʻatdan jadval yasaydi: lugʻat kalitlari (model nomlari) qatorlarga, biz bergan sarlavhalar esa ustunlarga aylanadi. `.round(2)` — 2 xonagacha yaxlitlash. Jadvalni oʻqishda esda tuting: MAE ustunida eng **kichik** son yaxshi, aniqlik ustunida — eng **katta**.

```python
jadval = pd.DataFrame({"Regressiya: MAE": mae, "Klassifikatsiya: aniqlik": aniqlik})
print(jadval.round(2))
```

**Xulosa.** Regressiyada uchala algoritm yaqin, chiziq biroz yaxshiroq. Klassifikatsiyada eng yaxshisi — daraxt. Demak, «eng yaxshi algoritm» degan narsa yoʻq: har bir masalada test qismdagi baho bilan tekshirib tanlanadi. Yana bir xulosa: maʼlumot oddiy boʻlsa (ball soatga deyarli chiziqli bogʻliq), oddiy chiziq ham murakkab algoritmlardan qolishmaydi.

## Topshiriqlar: `data/yetkazish.csv`

120 ta ovqat yetkazish buyurtmasi: `km` — masofa, `daqiqa` — yetkazish vaqti. Agar yetkazish 30 daqiqadan oshsa — **kechikdi** (1). Belgi — faqat `km`. Avval quyidagi katakchani ishga tushiring.

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, export_text
from sklearn.metrics import mean_absolute_error, accuracy_score

df = pd.read_csv("data/yetkazish.csv")
df["kechikdi"] = (df["daqiqa"] > 30).astype(int)
train, test = train_test_split(df, test_size=0.25, random_state=7)
X_train = train[["km"]]
X_test = test[["km"]]
print(df.head())
print("O'quv:", len(train), " Test:", len(test))
```

### 1-bosqich. Bashorat qil (2 ball)

Kodni **ishga tushirmasdan** javob bering. Javobni pastdagi katakchaga `javob_1a = ...` koʻrinishida yozing.

**1a.**
```python
haqiqiy = np.array([1, 1, 0, 0, 1, 0, 1, 0])
bashorat = np.array([1, 0, 0, 0, 1, 1, 1, 0])
print((haqiqiy == bashorat).mean())     # javob_1a
```

**1b, 1c.** 7 ta buyurtma bor. Yangi buyurtma — 6 km. Qoʻshnilar usuli **3 ta** qoʻshni bilan nima javob beradi?

| km | 2 | 3 | 5 | 5.5 | 7 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| daqiqa | 14 | 17 | 24 | 28 | 35 | 38 | 44 |
| kechikdi | 0 | 0 | 0 | 0 | 1 | 1 | 1 |

`javob_1b` — regressiya javobi (necha daqiqa), `javob_1c` — klassifikatsiya javobi (0 yoki 1).

```python
# Javoblar:
# Yechimingizni shu yerga yozing
javob_1a = 0.75
javob_1b = 29
```

```python
assert "javob_1a" in globals(), "javob_1a topilmadi"
```

```python
assert "javob_1b" in globals(), "javob_1b topilmadi"
assert "javob_1c" in globals(), "javob_1c topilmadi"
```

### 2-bosqich. Xatoni top (3 ball)

Bu kodlar **xato xabari bermaydi**, lekin natija notoʻgʻri. Kodni ishga tushiring, nimasi notoʻgʻri ekanini toping va **oʻsha katakchaning oʻzida** tuzating.

**2a.** Chiziqli model yetkazish vaqtini bashorat qiladi, keyin uni 30 bilan solishtirib «kechikdi / kechikmadi» deydi. Aniqlik 0.07 chiqdi — tanga tashlab taxmin qilsak ham 0.5 atrofida boʻlardi.

```python
chiziq = LinearRegression()
chiziq.fit(X_train, train["daqiqa"])
bashorat_2a = (chiziq.predict(X_test) < 30).astype(int)
bashorat_2a = (chiziq.predict(X_test)>30).astype(int)
aniqlik_2a = accuracy_score(test["kechikdi"],bashorat_2a)
chiziq = LinearRegression()
chiqiz.fit(X_train, train["daqiqa"])
bashorat_2a = (chiziq.predict(X_test)>30).astype(int)
aniqlik_2a = accuracy_score(test["kechikdi"], bashorat_2a)
print("Aniqlik:", round(aniqlik_2a, 2))
```

```python
assert "aniqlik_2a" in globals(), "aniqlik_2a topilmadi"
```

**2b.** Daraxtning aniqligi hisoblandi, lekin baholash qoidasi buzilgan.

```python
daraxt = DecisionTreeClassifier(max_depth=2, random_state=0)
daraxt.fit(X_train, train["kechikdi"])
aniqlik_2b = accuracy_score(train["kechikdi"], daraxt.predict(X_train))
daraxt = DecisionTreeClassifier(max_depth=2,random_state=0)
daraxt.fit(X_train, train["kechikdi"])
aniqlik_2b = accuracy_score(test["kechikdi"], daraxt.predict(X_test))
print("Daraxtning aniqligi:", round(aniqlik_2b, 2))
```

```python
assert "aniqlik_2b" in globals(), "aniqlik_2b topilmadi"
```

**2c.** Ikki ustun boʻyicha oʻqitilgan daraxt hech adashmadi: aniqlik 1.0. Lekin model **yangi buyurtma kelganda** ishlashi kerak. Oʻsha paytda qaysi ustun hali nomaʼlum?

```python
belgilar = ["km", "daqiqa"]
# Yechimingizni shu yerga yozing
...
daraxt_2c = DecisionTreeClassifier(max_depth=2, random_state=0)
daraxt_2c.fit(train[belgilar], train["kechikdi"])
aniqlik_2c = accuracy_score(test["kechikdi"], daraxt_2c.predict(test[belgilar]))
print("Aniqlik:", round(aniqlik_2c, 2))
```

```python
assert "aniqlik_2c" in globals(), "aniqlik_2c topilmadi"
assert "daraxt_2c" in globals(), "daraxt_2c topilmadi"
```

### 3-bosqich. Tartibga sol (1 ball)

Qatorlar aralashib ketgan. Ularni toʻgʻri tartibda pastdagi katakchaga yozing: dastur qoʻshnilar usuli bilan «kechikdi / kechikmadi» ni bashorat qilishi va test qismdagi aniqlikni chiqarishi kerak.
```python
print("Qo'shnilar usulining aniqligi:", round(aniqlik_3, 2))
qoshni_3.fit(X_train, train["kechikdi"])
aniqlik_3 = accuracy_score(test["kechikdi"], bashorat_3)
qoshni_3 = KNeighborsClassifier(n_neighbors=5)
bashorat_3 = qoshni_3.predict(X_test)
```

```python
# Yechimingizni shu yerga yozing
...
```

```python
assert "aniqlik_3" in globals(), "aniqlik_3 topilmadi"
```

### 4-bosqich. Oʻzing yoz (2 ball)

Uch algoritmni **regressiya** masalasida solishtiring: yetkazish vaqtini (`daqiqa`) bashorat qiling. Har bir izoh ostiga kodini yozing. Natija `mae_4` lugʻatida boʻlsin, kalitlari: `"chiziq"`, `"qoshnilar"`, `"daraxt"`.

```python
# 1. modellar lug'atini tuzing: "chiziq" — LinearRegression(), "qoshnilar" — KNeighborsRegressor(n_neighbors=5), "daraxt" — DecisionTreeRegressor(max_depth=2, random_state=0)
# Yechimingizni shu yerga yozing
...
# 2. Bo'sh mae_4 lug'atini yarating
# Yechimingizni shu yerga yozing
...
# 3. Har bir modelni o'quv qismda "daqiqa" bo'yicha o'qiting va test qismdagi MAE ni mae_4 ga model nomi bilan yozing
# Yechimingizni shu yerga yozing
...
# 4. mae_4 ni chiqaring
# Yechimingizni shu yerga yozing
...
```

```python
assert "mae_4" in globals(), "mae_4 topilmadi"
```

**Savol:** qaysi algoritm yetkazish vaqtini eng aniq bashorat qildi? Javobni `javob_4` ga yozing: `"chiziq"`, `"qoshnilar"` yoki `"daraxt"`.

```python
# Javob:
# Yechimingizni shu yerga yozing
...
```

```python
assert "javob_4" in globals(), "javob_4 topilmadi"
```

### 5-bosqich. Nima oʻzgaradi? (2 ball)

Pastdagi kod 2 savolli daraxtni oʻquv va test qismda tekshiradi. Avval shu holicha ishga tushiring va natijani yozib qoʻying. Keyin **faqat bitta qatorni** oʻzgartiring: chuqurlikni 2 dan **20** ga oʻzgartiring — daraxt koʻp savol bera oladi. Qayta ishga tushiring va ikkala aniqlikni solishtiring.

```python
chuqurlik = 2
# Yechimingizni shu yerga yozing
...
daraxt_5 = DecisionTreeClassifier(max_depth=chuqurlik, random_state=0)
daraxt_5.fit(X_train, train["kechikdi"])
aniqlik_train_5 = accuracy_score(train["kechikdi"], daraxt_5.predict(X_train))
aniqlik_test_5 = accuracy_score(test["kechikdi"], daraxt_5.predict(X_test))
print("Chuqurlik:", chuqurlik)
print("O'quv qismdagi aniqlik:", round(aniqlik_train_5, 2))
print("Test qismdagi aniqlik:", round(aniqlik_test_5, 2))
```

```python
assert "aniqlik_train_5" in globals(), "aniqlik_train_5 topilmadi"
assert "aniqlik_test_5" in globals(), "aniqlik_test_5 topilmadi"
```

**Savol:** yangi buyurtmalar uchun qaysi chuqurlik yaxshiroq? Javobni `javob_5` ga yozing: `2` yoki `20`.

```python
# Javob:
# Yechimingizni shu yerga yozing
...
```

```python
assert "javob_5" in globals(), "javob_5 topilmadi"
```

## Yakun

1. Regressiyada javob — son, u MAE bilan baholanadi. Klassifikatsiyada javob — sinf, u aniqlik bilan baholanadi.
2. Bitta masalani ikki yoʻl bilan yechish mumkin: sonni bashorat qilib chegara bilan solishtirish yoki sinfni toʻgʻridan-toʻgʻri bashorat qilish.
3. Har doim yutadigan algoritm yoʻq. Qaysi biri yaxshi ekanini faqat test qismdagi baho koʻrsatadi.
4. Chuqur daraxt — yodlovchi: oʻquv qismda yaxshi, yangi misollarda yomonroq.
5. Belgi sifatida faqat oldindan maʼlum boʻlgan ustunni olish mumkin.

Daftarni saqlang va portalda **«Ishni topshirish»** tugmasini bosing.



---

# 06-ekspert-tizim — topshiriq.ipynb

**[Ishni topshirish](/jupyter/services/school/submit-page/l/7)**

# Ekspert tizim: inson qoidalari va maʼlumotdan topilgan qoidalar

**Sunʼiy intellekt texnologiyalari (SIT404) · Laboratoriya mashgʻuloti**

Kecha qaror daraxti maʼlumotdan oʻzi qoida topdi: `soat <= 5.40` → oʻtmadi. Bugun qoidani **inson** yozadi. Bunday dastur — **ekspert tizim**. Oxirida inson qoidasini maʼlumotdan topilgan qoida bilan solishtiramiz.

Tartib: Asosiy tushunchalar → Namuna: kompyuter ustasi → 1–5-bosqichlar: internet ustasi. Topshiriqlar avtomatik tekshiriladi, jami **10 ball**. Katakchalarni yuqoridan pastga tartib bilan ishga tushiring. «Tekshiruv» katakchalarini oʻzgartirmang.

## Asosiy tushunchalar

**Ekspert tizim** — inson-ekspert bilimini qoidalar koʻrinishida saqlaydigan va shu qoidalar bilan xulosa chiqaradigan dastur. Masalan, kompyuter ustasi: «Agar kompyuter yoqilmasa **va** chirogʻi yonmasa — quvvat kelmayapti». Birinchi mashhur ekspert tizimlardan biri — MYCIN (1970-yillar) shifokorlarga yordam bergan. Bugun shunday qoidalar banklarda, texnik yordam xizmatlarida, diagnostika dasturlarida ishlaydi.

| Qism | Pythonda | Maʼnosi |
|---|---|---|
| Fakt | `"yoqilmaydi"` — satr | holat haqida maʼlum bitta narsa |
| Faktlar | roʻyxat | hozirgi holat haqida maʼlum hamma narsa |
| Qoida | `{"agar": [...], "unda": "..."}` | AGAR shartlarning **hammasi** bajarilsa, UNDA xulosa |
| Qoidalar bazasi | qoidalar roʻyxati | ekspert bilimi |
| Xulosa chiqarish | funksiya | qoidalarni faktlarga qoʻllab, yangi fakt topadi |
| Zanjir | — | bir qoidaning xulosasi boshqa qoidaning sharti boʻladi |
| Tushuntirish | `print` | qaysi qoida ishlaganini koʻrsatadi — «nega shunday xulosa?» savoliga javob |

### Qoʻlda: zanjir

Faktlar: **yoqilmaydi**, **chiroq_yonmaydi**, **kabel_ulangan**.

- A qoida: AGAR yoqilmaydi VA chiroq_yonmaydi → UNDA **quvvat_yoq**
- B qoida: AGAR quvvat_yoq VA kabel_ulangan → UNDA **quvvat_bloki_nosoz**

| Qadam | Qaysi qoida ishladi | Faktlarga qoʻshildi |
|---|---|---|
| 1 | A: ikkala sharti bor | quvvat_yoq |
| 2 | B: endi ikkala sharti ham bor | quvvat_bloki_nosoz |
| 3 | hech qaysi — yangi fakt yoʻq | toʻxtaymiz |

B qoida boshida ishlay olmadi: uning sharti — A qoidaning xulosasi. Bu **zanjir**. Endi xuddi shuni oddiy `if` bilan:

```python
faktlar = ["yoqilmaydi", "chiroq_yonmaydi", "kabel_ulangan"]

if "yoqilmaydi" in faktlar and "chiroq_yonmaydi" in faktlar:
    faktlar.append("quvvat_yoq")
if "quvvat_yoq" in faktlar and "kabel_ulangan" in faktlar:
    faktlar.append("quvvat_bloki_nosoz")

print(faktlar)
```

Ishladi. Lekin qoidalar 100 ta boʻlsa — 100 ta `if` yozamiz, yangi qoida qoʻshish uchun dasturni oʻzgartiramiz. Shuning uchun ekspert tizimda:

1. qoidalar **maʼlumot** sifatida roʻyxatda saqlanadi — bu **bilimlar bazasi**;
2. ularni **bitta funksiya** tekshiradi — bu **xulosa chiqarish mexanizmi**.

Yangi bilim qoʻshish uchun faqat yangi qoida yoziladi, funksiya oʻzgarmaydi. Namunada shuni quramiz.

### Ekspert tizim va mashinali oʻqitish

| | Ekspert tizim | Mashinali oʻqitish (masalan, daraxt) |
|---|---|---|
| Qoidalarni kim topadi | inson-ekspert yozadi | model maʼlumotdan oʻzi topadi |
| Nima kerak | ekspert | koʻp misol (maʼlumot) |
| Tushuntirish | oson: qaysi qoida ishladi | daraxtda oson, boshqa modellarda qiyin |
| Qoidasi yoʻq holat | javob bermaydi | doim biror javob beradi |
| Xato manbai | ekspert notoʻgʻri oʻylasa | maʼlumot yomon boʻlsa |

## Namuna: kompyuter ustasi qadamma-qadam

**1-qadam. Faktlar** — foydalanuvchi aytgan narsalar.

```python
faktlar = ["yoqilmaydi", "chiroq_yonmaydi", "kabel_ulangan"]
print(faktlar)
```

**2-qadam. Bilimlar bazasi.** Har bir qoida — lugʻat: `"agar"` — shartlar roʻyxati, `"unda"` — xulosa. Qoidalar ixtiyoriy tartibda yozilgan: ustalar ularni turli vaqtda qoʻshgan.

```python
QOIDALAR = [
    {"agar": ["quvvat_yoq", "kabel_ulangan"], "unda": "quvvat_bloki_nosoz"},
    {"agar": ["yoqilmaydi", "chiroq_yonmaydi"], "unda": "quvvat_yoq"},
    {"agar": ["quvvat_yoq", "kabel_ulanmagan"], "unda": "kabelni_ulang"},
    {"agar": ["monitor_muammosi", "monitor_chirogi_yonmaydi"], "unda": "monitorni_yoqing"},
    {"agar": ["monitor_muammosi", "monitor_chirogi_yonadi"], "unda": "monitor_kabelini_tekshiring"},
    {"agar": ["yoqiladi", "ekran_qora"], "unda": "monitor_muammosi"},
]
print(len(QOIDALAR), "ta qoida")
print("Birinchi qoida:", QOIDALAR[0]["agar"], "->", QOIDALAR[0]["unda"])
```

**3-qadam. Shartlar bajarildimi?** Qoida ishlashi uchun uning **hamma** sharti faktlar ichida boʻlishi kerak. Bitta sharti yoʻq boʻlsa — darhol `False`.

```python
def bajarildimi(shartlar, faktlar):
    for s in shartlar:
        if s not in faktlar:
            return False
    return True

print(bajarildimi(["yoqilmaydi", "chiroq_yonmaydi"], faktlar))
print(bajarildimi(["quvvat_yoq", "kabel_ulangan"], faktlar))
```

Ikkinchi qoida hozircha bajarilmaydi: `quvvat_yoq` hali faktlar ichida yoʻq.

**4-qadam. Bir marta oʻtish.** Qoidalarni tartib bilan bir marta tekshiramiz.

```python
f = list(faktlar)   # nusxa: asl faktlar o'zgarmasin
for q in QOIDALAR:
    if bajarildimi(q["agar"], f) and q["unda"] not in f:
        f.append(q["unda"])
print(f)
```

Faqat `quvvat_yoq` topildi, `quvvat_bloki_nosoz` esa yoʻq! Sabab: unga kerak qoida roʻyxatda **birinchi**. U tekshirilganda `quvvat_yoq` hali yoʻq edi. Yechim: yangi fakt chiqmay qolguncha **qayta-qayta** oʻtish.

**5-qadam. Zanjir: xulosa chiqarish mexanizmi.** `yangi_bor` — shu oʻtishda yangi fakt topildimi. Topilsa — yana bir marta oʻtamiz. Har bir ishlagan qoidani chiqaramiz — bu tushuntirish.

```python
def xulosa_chiqar(faktlar, qoidalar):
    faktlar = list(faktlar)
    yangi_bor = True
    while yangi_bor:
        yangi_bor = False
        for q in qoidalar:
            if bajarildimi(q["agar"], faktlar) and q["unda"] not in faktlar:
                faktlar.append(q["unda"])
                print("Qoida ishladi:", q["agar"], "->", q["unda"])
                yangi_bor = True
    return faktlar

natija = xulosa_chiqar(faktlar, QOIDALAR)
print(natija)
```

Endi ikkala xulosa ham bor. `q["unda"] not in faktlar` sharti muhim: busiz bir qoida qayta-qayta ishlayveradi va sikl hech tugamaydi.

**6-qadam. Tavsiya.** Baʼzi xulosalar — foydalanuvchiga beriladigan maslahat. Ularni lugʻatda saqlaymiz.

```python
TAVSIYALAR = {
    "quvvat_bloki_nosoz": "Quvvat blokini ustaxonada tekshirtiring",
    "kabelni_ulang": "Quvvat kabelini rozetkaga ulang",
    "monitorni_yoqing": "Monitor tugmasini bosib yoqing",
    "monitor_kabelini_tekshiring": "Monitor kabelini kompyuterga mahkam ulang",
}

for f in natija:
    if f in TAVSIYALAR:
        print("Tavsiya:", TAVSIYALAR[f])
```

**7-qadam. Hammasini bitta funksiyaga yigʻamiz** va boshqa holatda sinaymiz.

```python
def ekspert(faktlar):
    natija = xulosa_chiqar(faktlar, QOIDALAR)
    topildi = False
    for f in natija:
        if f in TAVSIYALAR:
            print("Tavsiya:", TAVSIYALAR[f])
            topildi = True
    if not topildi:
        print("Tizim bu holatni bilmaydi — ustaga murojaat qiling")

ekspert(["yoqiladi", "ekran_qora", "monitor_chirogi_yonadi"])
```

**8-qadam. Bilmagan holat.** Kompyuter sekin ishlayapti — bunday qoida yoʻq.

```python
ekspert(["yoqiladi", "sekin_ishlaydi"])
```

Ekspert tizim faqat oʻzi bilgan narsani biladi. Bu uning kuchli tomoni ham (javobini doim tushuntiradi), zaif tomoni ham (yangi holatda jim). Yangi bilim qoʻshish uchun funksiyani emas, faqat `QOIDALAR` va `TAVSIYALAR` ni toʻldiramiz.

## Topshiriqlar: internet ustasi

Internet ishlamayapti. Ekspert tizim sababini topib, maslahat beradi. Qoidalar:

| Qoida | AGAR | UNDA |
|---|---|---|
| 1 | muammo_routerda VA router_chirogi_qizil | provayderga_qongiroq_qiling |
| 2 | muammo_routerda VA router_chirogi_yashil | routerni_qayta_yoqing |
| 3 | muammo_qurilmada VA wifi_ulanmagan | wifi_parolini_tekshiring |
| 4 | internet_yoq VA boshqa_qurilmada_ham_yoq | muammo_routerda |
| 5 | internet_yoq VA boshqa_qurilmada_ishlaydi | muammo_qurilmada |

Avval quyidagi katakchani ishga tushiring.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

QOIDALAR = [
    {"agar": ["muammo_routerda", "router_chirogi_qizil"], "unda": "provayderga_qongiroq_qiling"},
    {"agar": ["muammo_routerda", "router_chirogi_yashil"], "unda": "routerni_qayta_yoqing"},
    {"agar": ["muammo_qurilmada", "wifi_ulanmagan"], "unda": "wifi_parolini_tekshiring"},
    {"agar": ["internet_yoq", "boshqa_qurilmada_ham_yoq"], "unda": "muammo_routerda"},
    {"agar": ["internet_yoq", "boshqa_qurilmada_ishlaydi"], "unda": "muammo_qurilmada"},
]
TAVSIYA = {
    "provayderga_qongiroq_qiling": "Provayderga qo'ng'iroq qiling: tarmoqda uzilish bo'lishi mumkin",
    "routerni_qayta_yoqing": "Routerni o'chirib, 30 soniyadan keyin qayta yoqing",
    "wifi_parolini_tekshiring": "Wi-Fi parolini tekshirib, qayta ulaning",
}
print(len(QOIDALAR), "ta qoida,", len(TAVSIYA), "ta tavsiya")
```

### 1-bosqich. Bashorat qil (2 ball)

Kodni **ishga tushirmasdan** javob bering. `bajarildimi` va `xulosa_chiqar` — Namunadagi funksiyalar. Javobni pastdagi katakchaga `javob_1a = ...` koʻrinishida yozing.

**1a, 1b.**
```python
qoidalar = [
    {"agar": ["muammo_routerda", "router_chirogi_yashil"], "unda": "routerni_qayta_yoqing"},
    {"agar": ["internet_yoq", "boshqa_qurilmada_ham_yoq"], "unda": "muammo_routerda"},
]
faktlar = ["internet_yoq", "boshqa_qurilmada_ham_yoq", "router_chirogi_yashil"]

f = list(faktlar)
for q in qoidalar:                       # bir marta o'tish
    if bajarildimi(q["agar"], f) and q["unda"] not in f:
        f.append(q["unda"])
print(len(f))                            # javob_1a

print(len(xulosa_chiqar(faktlar, qoidalar)))   # javob_1b
```

**1c, 1d.**
```python
print(bajarildimi(["internet_yoq", "wifi_ulanmagan"], ["internet_yoq"]))   # javob_1c
print(bajarildimi([], ["internet_yoq"]))                                   # javob_1d
```

```python
# Javoblar:
javob_1a = 4
javob_1b = 5

```

```python
assert "javob_1a" in globals(), "javob_1a topilmadi"
assert "javob_1b" in globals(), "javob_1b topilmadi"
```

```python
assert "javob_1c" in globals(), "javob_1c topilmadi"
assert "javob_1d" in globals(), "javob_1d topilmadi"
```

### 2-bosqich. Xatoni top (3 ball)

Kodni ishga tushiring va natijani izohdagi kutilgan natija bilan solishtiring. Xatoni toping va **oʻsha katakchaning oʻzida** tuzating.

**2a.** Qoida faqat **hamma** sharti bajarilganda ishlashi kerak. Bu funksiya esa bitta shart bilan ham `True` qaytaryapti.

```python
def bajarildimi(shartlar, faktlar):
    for s in shartlar:
        if s in faktlar:
            return True
    return False
# Yechimingizni shu yerga yozing
...

print(bajarildimi(["internet_yoq", "wifi_ulanmagan"], ["internet_yoq"]))   # False bo'lishi kerak edi
```

```python
assert "bajarildimi" in globals(), "bajarildimi topilmadi"
assert bajarildimi(["internet_yoq", "wifi_ulanmagan"], ["internet_yoq"]) == False, "bitta shart yetishmasa False bo'lishi kerak"
```

**2b.** Zanjirning ikkinchi xulosasi chiqmadi: `muammo_routerda` topildi, `routerni_qayta_yoqing` esa yoʻq. Sikl necha marta aylanyapti?

```python
def xulosa_chiqar(faktlar, qoidalar):
    faktlar = list(faktlar)
    yangi_bor = True
    while yangi_bor:
        yangi_bor = False
        for q in qoidalar:
            if bajarildimi(q["agar"], faktlar) and q["unda"] not in faktlar:
                faktlar.append(q["unda"])
    return faktlar
# Yechimingizni shu yerga yozing
...

print(xulosa_chiqar(["internet_yoq", "boshqa_qurilmada_ham_yoq", "router_chirogi_yashil"], QOIDALAR))
# ... 'muammo_routerda', 'routerni_qayta_yoqing' bo'lishi kerak edi
```

```python
assert "xulosa_chiqar" in globals(), "xulosa_chiqar topilmadi"
```

**2c.** Bu safar xato xabari chiqadi. Uni oʻqing: qaysi kalit lugʻatda yoʻq va nega?

```python
def tavsiya_ber(faktlar):
    natija = []
    for f in faktlar:
        natija.append(TAVSIYA[f])
    return natija
# Yechimingizni shu yerga yozing
...

print(tavsiya_ber(["internet_yoq", "muammo_routerda", "routerni_qayta_yoqing"]))
# ["Routerni o'chirib, 30 soniyadan keyin qayta yoqing"] bo'lishi kerak edi
```

```python
assert "tavsiya_ber" in globals(), "tavsiya_ber topilmadi"
assert tavsiya_ber(["internet_yoq", "muammo_routerda", "routerni_qayta_yoqing"]) == [TAVSIYA["routerni_qayta_yoqing"]]
```

### 3-bosqich. Tartibga sol (1 ball)

Tajribali oʻqituvchi imtihon haqida shunday qoida aytdi:

1. davomat 60% dan kam boʻlsa — **oʻtmaydi**, qancha tayyorlanganidan qatʼi nazar;
2. aks holda 5 soat va undan koʻp tayyorlangan boʻlsa — **oʻtadi**;
3. qolganlar — oʻtmaydi.

`ekspert_baho(soat, davomat)` funksiyasi oʻtsa 1, oʻtmasa 0 qaytarishi kerak. Qatorlar aralashib ketgan (boʻsh joylari toʻgʻri) — ularni toʻgʻri tartibda pastdagi katakchaga yozing.
```python
        return 1
    if davomat < 60:
    return 0
def ekspert_baho(soat, davomat):
        return 0
    if soat >= 5:
```

```python
# Yechimingizni shu yerga yozing


print(ekspert_baho(6, 90), ekspert_baho(6, 50), ekspert_baho(3, 90))
```

```python
assert "ekspert_baho" in globals(), "ekspert_baho topilmadi"
assert ekspert_baho(6, 90) == 1, "6 soat, 90% davomat — o'tadi"
```

### 4-bosqich. Oʻzing yoz (2 ball)

Ekspert qoidasini **maʼlumotda** tekshiramiz va kechagi daraxt bilan solishtiramiz. Har bir izoh ostiga kodini yozing. Natijalarni `aniqlik_ekspert` va `aniqlik_daraxt` ga saqlang.

Yordam: test qismdagi qatorlarni `for i in test.index:` bilan aylanib chiqish mumkin, qiymat — `test.loc[i, "soat"]`.

```python
# 1. data/imtihon.csv ni o'qing va "otdi" ustunini qo'shing: ball 60 va undan ko'p — 1, aks holda — 0
# Yechimingizni shu yerga yozing

# 2. Ma'lumotni kechagidek bo'ling: test_size=0.25, random_state=3
# Yechimingizni shu yerga yozing

# 3. Test qismdagi har bir talaba uchun ekspert_baho(soat, davomat) ni chaqirib, natijani ekspert ro'yxatiga yozing
# Yechimingizni shu yerga yozing

# 4. Ekspert qoidasining test qismdagi aniqligini aniqlik_ekspert ga saqlang
# Yechimingizni shu yerga yozing

# 5. Daraxtni o'quv qismda o'qiting: DecisionTreeClassifier(max_depth=2, random_state=0), belgi — faqat soat
# Yechimingizni shu yerga yozing

# 6. Daraxtning test qismdagi aniqligini aniqlik_daraxt ga saqlang
# Yechimingizni shu yerga yozing

# 7. Ikkala aniqlikni chiqaring
# Yechimingizni shu yerga yozing

```

```python
assert "aniqlik_ekspert" in globals(), "aniqlik_ekspert topilmadi"
```

```python
assert "aniqlik_daraxt" in globals(), "aniqlik_daraxt topilmadi"
```

### 5-bosqich. Nima oʻzgaradi? (2 ball)

Ekspert «davomat 60% dan kam boʻlsa oʻtmaydi» deb hisobladi. Maʼlumot buni tasdiqlaydimi? Pastdagi kod ekspert qoidasini test qismda tekshiradi. Avval shu holicha ishga tushiring va natijani yozib qoʻying. Keyin **faqat `if` qatorini** oʻzgartiring: davomat shartini olib tashlang (`if soat >= 5:`). Qayta ishga tushiring.

```python
df_5 = pd.read_csv("data/imtihon.csv")
df_5["otdi"] = (df_5["ball"] >= 60).astype(int)
train_5, test_5 = train_test_split(df_5, test_size=0.25, random_state=3)

ekspert_5 = []
for i in test_5.index:
    soat = test_5.loc[i, "soat"]
    davomat = test_5.loc[i, "davomat"]
    if davomat >= 60 and soat >= 5:
        ekspert_5.append(1)
    else:
        ekspert_5.append(0)
aniqlik_5 = accuracy_score(test_5["otdi"], ekspert_5)
# Yechimingizni shu yerga yozing
...
print("Aniqlik:", round(aniqlik_5, 2))
```

```python
assert "aniqlik_5" in globals(), "aniqlik_5 topilmadi"
```

**Savol:** ekspertning davomat sharti aniqlikni oshirdimi? Javobni `javob_5` ga yozing: `"ha"` yoki `"yoq"`.

```python
# Javob:
javob_5 = "yoq"
```

```python
assert "javob_5" in globals(), "javob_5 topilmadi"
```

## Yakun

1. Ekspert tizim = faktlar + qoidalar bazasi + xulosa chiqarish mexanizmi.
2. Qoidalar maʼlumot sifatida saqlanadi, ularni bitta funksiya tekshiradi: yangi bilim — yangi qoida, kod oʻzgarmaydi.
3. Zanjir: bir qoidaning xulosasi boshqasining sharti. Yangi fakt chiqmay qolguncha takrorlaymiz.
4. Ekspert tizim oʻz xulosasini tushuntiradi, lekin qoidasi yoʻq holatda javob bermaydi.
5. Inson qoidasini ham maʼlumotda tekshirish kerak: bizda ekspert oʻylagan davomat sharti foyda bermadi, daraxt topgan oddiy qoida aniqroq chiqdi.

Daftarni saqlang va portalda **«Ishni topshirish»** tugmasini bosing.



---

# 10-tayyor-model — Tayyor_model.ipynb

**[Ishni topshirish](/jupyter/services/school/submit-page/l/12)**

# Tayyor model: matn kayfiyatini aniqlash

**Sun’iy intellekt texnologiyalari (SIT404) · Laboratoriya mashg‘uloti**

O‘tgan darsda kafe sharhlaridan o‘zimiz model o‘qitdik: 40 ta sharh, bir necha o‘nlab so‘z vazni. Bugun **tayyor** modeldan foydalanamiz. Uni boshqalar millionlab misolda o‘qitib qo‘ygan, biz faqat yuklab olamiz va ishlatamiz. Model matnning **kayfiyatini** aniqlaydi: ijobiy (POSITIVE) yoki salbiy (NEGATIVE).

Bugun ko‘ramiz: tayyor modelni qanday chaqirish, uning javobini qanday o‘qish, model qayerda kuchli va qayerda ojiz.

Tartib: Asosiy tushunchalar → Namuna → 1–5-bosqichlar. Topshiriqlar avtomatik tekshiriladi, jami **10 ball**. Katakchalarni yuqoridan pastga tartib bilan ishga tushiring. «Tekshiruv» katakchalarini o‘zgartirmang.

## Asosiy tushunchalar

| Tushuncha | Pythonda | Ma’nosi |
|---|---|---|
| Tayyor (oldindan o‘qitilgan) model | `kayfiyat_modeli` papkasi | boshqalar katta ma’lumotda o‘qitib qo‘ygan model; biz uni qayta o‘qitmaymiz, faqat ishlatamiz |
| `pipeline` | `pipeline("sentiment-analysis", model=...)` | modelni bitta funksiyaga aylantiradi: matn kiradi — javob chiqadi |
| Javob | `{"label": "POSITIVE", "score": 0.99}` | `label` — model tanlagan sinf, `score` — **shu tanlangan sinfning** ehtimoli |
| Ijobiy ehtimoli | `score` yoki `1 - score` | POSITIVE bo‘lsa `score`, NEGATIVE bo‘lsa `1 - score` |
| Token | `baholovchi.tokenizer.tokenize("mazali")` | model ko‘radigan matn bo‘lagi: so‘z yoki so‘zning bir qismi (`##` — so‘z davomi) |
| Parametr | `baholovchi.model.num_parameters()` | modelning o‘qitilgan sonlari (vaznlari); bu modelda 67 million |

Model ingliz tilidagi kino sharhlarida o‘qitilgan (DistilBERT, SST-2 to‘plami). U internetsiz ishlaydi: barcha fayllari hab ichida turibdi.

Avval quyidagi katakchani ishga tushiring: u modelni yuklaydi (bir necha soniya). Model bir marta yuklanadi va butun daftarda `baholovchi` nomi bilan ishlatiladi.

```python
import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"   # internetga chiqmaslik
import numpy as np
import pandas as pd
import torch
from transformers import pipeline, logging
from sklearn.metrics import accuracy_score

torch.set_num_threads(1)             # sinfda hamma bitta kompyuterda ishlaydi
logging.set_verbosity_error()
logging.disable_progress_bar()

MODEL_YOLI = os.path.join(sys.prefix, "share", "darslar", "kayfiyat_modeli")
baholovchi = pipeline("sentiment-analysis", model=MODEL_YOLI)
_tayyor = baholovchi
print("Model yuklandi:", baholovchi.model.num_parameters(), "ta parametr")
```

## Namuna: qadamma-qadam

**1-qadam. Birinchi bashorat.** Modelga bitta matn beramiz.

```python
natija = baholovchi("The food was delicious")
print(natija)
print("Sinf:", natija[0]["label"], "| ishonch:", round(natija[0]["score"], 3))
```

Javob — **ro‘yxat**, uning ichida lug‘at (`dict`): `label` va `score`. Bitta matn bersak ham ro‘yxat qaytadi, shuning uchun `natija[0]` deb olamiz.

**2-qadam. Bir nechta matn.** Ro‘yxat bersak, har bir matn uchun bittadan javob qaytadi — tartib saqlanadi.

```python
matnlar = ["Great coffee, I will come back", "The soup was cold and the waiter was rude", "The tea was fine"]
natijalar = baholovchi(matnlar)
for matn, r in zip(matnlar, natijalar):
    print(f"{matn:45s} {r['label']:9s} {r['score']:.3f}")
```

**3-qadam. `score` nimani bildiradi?** `score` — model **tanlagan** sinfning ehtimoli. NEGATIVE va `score = 0.98` bo‘lsa, ijobiy bo‘lish ehtimoli `1 − 0.98 = 0.02`.

```python
for r in natijalar:
    ijobiy = r["score"] if r["label"] == "POSITIVE" else 1 - r["score"]
    print(r["label"], round(r["score"], 3), "-> ijobiy ehtimoli:", round(ijobiy, 3))
```

**4-qadam. Inkor.** O‘tgan darsdagi «so‘zlar qopi» modeli «Kino qiziqarli emas» da adashgan edi: u so‘zlar tartibini ko‘rmaydi. Tayyor model esa butun gapni o‘qiydi.

```python
for matn in ["The food was good", "The food was not good", "The food was bad", "The food was not bad"]:
    r = baholovchi(matn)[0]
    print(f"{matn:25s} {r['label']:9s} {r['score']:.3f}")
```

«not good» — salbiy, «not bad» — ijobiy: model «not» so‘zini keyingi so‘z bilan birga tushunadi.

**5-qadam. Model ichida.** Model so‘zlarni emas, **tokenlarni** ko‘radi. Lug‘atida 30 522 ta token bor: inglizcha so‘zlar va so‘z bo‘laklari.

```python
for soz in ["delicious", "unbelievable", "yaxshi", "ofitsiant"]:
    print(f"{soz:13s} -> {baholovchi.tokenizer.tokenize(soz)}")
print("Lug'atda", baholovchi.tokenizer.vocab_size, "ta token")
print("Parametrlar:", baholovchi.model.num_parameters())
```

Inglizcha so‘z — bitta token. O‘zbekcha so‘z esa ma’nosiz bo‘laklarga bo‘linib ketadi: model bu so‘zlarni hech qachon ko‘rmagan. O‘tgan darsdagi modelimizda bir necha o‘nlab vazn bor edi, bu modelda — 67 million.

**6-qadam. O‘zbek tilida.** O‘tgan darsdagi 40 ta kafe sharhini tayyor modelga beramiz.

```python
kafe = pd.read_csv("data/kafe.csv")
natijalar = baholovchi(list(kafe["matn"]))
kafe["model"] = [1 if r["label"] == "POSITIVE" else 0 for r in natijalar]
print("Aniqlik:", accuracy_score(kafe["baho"], kafe["model"]))
print(kafe[kafe["baho"] != kafe["model"]].head(8))
```

Aniqlik 0.55 atrofida — tanga tashlashdan deyarli farqi yo‘q. O‘tgan darsdagi kichkina modelimiz o‘zbekcha sharhlarda ancha yaxshi ishlagan edi. Xulosa: tayyor model faqat **o‘zi o‘qitilgan** ma’lumotga o‘xshash matnda kuchli. O‘zbek tili uchun o‘zbekcha matnlarda o‘qitilgan model kerak.

## Topshiriqlar

Model yuqoridagi birinchi katakchada yuklangan bo‘lishi kerak (`baholovchi`).

### 1-bosqich. Bashorat qil (2 ball)

Kodni **ishga tushirmasdan** javob bering. Javoblarni pastdagi katakchaga `javob_1a = ...` ko‘rinishida yozing.

```python
natija = [{"label": "POSITIVE", "score": 0.97}, {"label": "NEGATIVE", "score": 0.80}]
print(len(natija))           # javob_1a
print(natija[1]["label"])    # javob_1b
```

```python
r = natija[1]
p = r["score"] if r["label"] == "POSITIVE" else 1 - r["score"]
print(round(p, 2))           # javob_1c
print(int(p >= 0.5))         # javob_1d
```

```python
javob_1a = 2
javob_1b = "NEGATIVE"
javob_1c = 0.2
javob_1d = 0
```

```python
assert "javob_1a" in globals(), "javob_1a topilmadi"
assert "javob_1b" in globals(), "javob_1b topilmadi"
```

```python
assert "javob_1c" in globals(), "javob_1c topilmadi"
assert "javob_1d" in globals(), "javob_1d topilmadi"
```

### 2-bosqich. Xatoni top (3 ball)

Bu kodlar **xato xabari bermaydi**, lekin natija noto‘g‘ri. Kodni ishga tushiring, izohdagi to‘g‘ri natija bilan solishtiring va **o‘sha katakchaning o‘zida** tuzating.

**2a.** Funksiya matnning **ijobiy** bo‘lish ehtimolini qaytarishi kerak. Salbiy matnda esa 1 ga yaqin son chiqyapti.

```python
def ijobiy_ehtimol(matn):
    r = baholovchi(matn)[0]
    return r["score"] if
r["label"] == "POSITIVE"
else 1 - r["score"]
print(round(ijobiy_ehtimol("The soup was cold and the waiter was rude"), 2))   # 0.0 bo'lishi kerak edi
```

```python
assert "ijobiy_ehtimol" in globals(), "ijobiy_ehtimol topilmadi"
assert ijobiy_ehtimol("The soup was cold and the waiter was rude") < 0.5, "salbiy matnda ijobiy ehtimoli kichik bo'lishi kerak"
```

**2b.** Ijobiy sharhlar sonini sanash kerak. Natija esa doim 0.

```python
sharhlar_2b = ["The food was delicious and the staff were friendly", "The soup was cold and the waiter was rude",
               "Great coffee, I will come back", "We waited forty minutes for a salad",
               "The prices are fair and the portions are big", "The room was dirty and smelled bad"]
ijobiy_soni_2b = 0
for r in baholovchi(sharhlar_2b):
    if r["label"] == "POSITIVE":
        ijobiy_soni_2b += 1
# Yechimingizni shu yerga yozing
ijobiy_soni_2b +=1
print(ijobiy_soni_2b)   # 3 bo'lishi kerak edi
```

```python
assert "ijobiy_soni_2b" in globals(), "ijobiy_soni_2b topilmadi"
assert ijobiy_soni_2b > 0, "hali ham 0: label qanday yozilganini 1-qadamdagi natijadan qarang"
```

**2c.** Model **ikkilangan** sharhlarni topish kerak: ishonchi (`score`) 0.9 dan kichik bo‘lganlarini. Kod esa aksincha, eng ishonchli sharhlarni chiqaryapti.

```python
sharhlar_2c = ["Ovqat juda mazali", "Xizmat yaxshi", "Juda yoqdi", "Menga yoqmadi", "Choy sovuq", "Xona toza"]
ikkilangan_2c = []
for matn, r in zip(sharhlar_2c, baholovchi(sharhlar_2c)):
    if r["score"] > 0.9:
        ikkilangan_2c.append(matn)
# Yechimingizni shu yerga yozing
...
print(ikkilangan_2c)   # 3 ta sharh bo'lishi kerak edi
```

```python
assert "ikkilangan_2c" in globals(), "ikkilangan_2c topilmadi"
assert len(ikkilangan_2c) == 3, "3 ta sharh bo'lishi kerak"
```

### 3-bosqich. Tartibga sol (1 ball)

Dastur uchta sharhni baholashi, ularning sinflarini ro‘yxatga yig‘ishi va ijobiylarini sanashi kerak. Qatorlar aralashib ketgan — ularni to‘g‘ri tartibda pastdagi katakchaga yozing.
```python
print(belgilar_3, ijobiy_3)
natijalar_3 = baholovchi(matnlar_3)
ijobiy_3 = belgilar_3.count("POSITIVE")
matnlar_3 = ["Best pizza in town", "The staff ignored us", "Clean tables and fresh bread"]
belgilar_3 = [r["label"] for r in natijalar_3]
```

```python
# Yechimingizni shu yerga yozing
...
```

```python
assert "belgilar_3" in globals(), "belgilar_3 topilmadi"
assert "ijobiy_3" in globals(), "ijobiy_3 topilmadi"
```

### 4-bosqich. O‘zing yoz (2 ball)

`data/sharhlar_en.csv` da 22 ta inglizcha kafe sharhi bor: `matn` va to‘g‘ri baho `baho` (1 — ijobiy, 0 — salbiy). Tayyor modelni shu sharhlarda halol tekshiring. Har bir izoh ostiga kodini yozing.

```python
en = pd.read_csv("data/sharhlar_en.csv")
# 1. Barcha sharhlarni modelga bering: natijalar_4 = baholovchi(list(en["matn"]))
# Yechimingizni shu yerga yozing
...
# 2. Har bir natijani songa aylantiring: POSITIVE -> 1, NEGATIVE -> 0. Ro'yxatni bashorat_4 ga saqlang
# Yechimingizni shu yerga yozing
...
# 3. Aniqlikni aniqlik_4 ga saqlang: accuracy_score(en["baho"], bashorat_4)
# Yechimingizni shu yerga yozing
...
# 4. Model adashgan sharhlar matnini xatolar_4 ro'yxatiga yig'ing (baho != bashorat)
# Yechimingizni shu yerga yozing
...
print("Aniqlik:", aniqlik_4)
print("Adashgan sharhlar:", xatolar_4)
```

```python
assert "bashorat_4" in globals(), "bashorat_4 topilmadi"
assert "aniqlik_4" in globals(), "aniqlik_4 topilmadi"
```

```python
assert "xatolar_4" in globals(), "xatolar_4 topilmadi"
```

Adashgan sharhlarni o‘qing. «Never again» — birorta «yomon» so‘zsiz salbiy sharh: ma’no so‘zlarda emas, vaziyatda. «Cheap and tasty» da esa «cheap» so‘zi modelni chalg‘itgan: kino sharhlarida u ko‘pincha «arzon, sifatsiz» ma’nosida keladi.

### 5-bosqich. Nima o‘zgaradi? (2 ball)

Avval kodni shu holicha ishga tushiring: «delicious» nechta tokenga bo‘lindi? Keyin `soz_5 = "delicious"` o‘rniga `soz_5 = "mazali"` yozing va qayta ishga tushiring.

```python
soz_5 = "delicious"
# Yechimingizni shu yerga yozing
...
bolaklar_5 = baholovchi.tokenizer.tokenize(soz_5)
print(soz_5, "->", bolaklar_5, "|", len(bolaklar_5), "ta token")
```

```python
assert "soz_5" in globals(), "soz_5 topilmadi"
assert "bolaklar_5" in globals(), "bolaklar_5 topilmadi"
```

**Savol:** «mazali» so‘zi nechta tokenga bo‘lindi? Javobni `javob_5` ga yozing (son).

```python
# Javob:
# Yechimingizni shu yerga yozing
...
```

```python
assert "javob_5" in globals(), "javob_5 topilmadi"
```

## Yakun

1. Tayyor model — boshqalar katta ma’lumotda o‘qitib qo‘ygan model. `pipeline` uni bitta funksiyaga aylantiradi.
2. Javob — `label` va `score`. `score` — **tanlangan** sinfning ehtimoli: ijobiy ehtimoli NEGATIVE uchun `1 − score`.
3. Tayyor model butun gapni o‘qiydi, shuning uchun «not bad» kabi inkorni tushunadi — so‘zlar qopi buni qila olmaydi.
4. Model **tokenlarni** ko‘radi. O‘zi o‘qitilmagan tildagi so‘zlar ma’nosiz bo‘laklarga bo‘linadi.
5. Tayyor model o‘zi o‘qitilgan ma’lumotga o‘xshash matnda kuchli, boshqa tilda esa tanga tashlashdan yaxshi emas. Model tanlashda doim o‘z ma’lumotingizda tekshiring.

Daftarni saqlang va **Submit** tugmasini bosing.



---

# 11-tayyor-model-hf — Tayyor_model.ipynb

**[Ishni topshirish](/jupyter/services/school/submit-page/l/14)**

# Tayyor model: Hugging Face va uning chegaralari

**Sun’iy intellekt texnologiyalari (SIT404) · Laboratoriya mashg‘uloti**

O‘tgan darsda sharhlar modelini **o‘zimiz** o‘qitdik: 40 ta sharh, 54 ta so‘z vazni. Bugun boshqalar millionlab matnda o‘qitgan **tayyor modelni** olib ishlatamiz va uning qayerda kuchli, qayerda ojiz ekanini tekshiramiz.

Tartib: Asosiy tushunchalar → Namuna (8 qadam) → 1–5-bosqichlar. Topshiriqlar avtomatik tekshiriladi, jami **10 ball**. Katakchalarni yuqoridan pastga tartib bilan ishga tushiring. «Tekshiruv» katakchalarini o‘zgartirmang.

## Asosiy tushunchalar

| Tushuncha | Pythonda | Ma’nosi |
|---|---|---|
| Tayyor model | — | boshqalar katta ma’lumotda o‘qitgan model. Biz uni o‘qitmaymiz — faqat ishlatamiz |
| Hugging Face | huggingface.co | tayyor modellar «kutubxonasi»: millionlab model, ko‘pi bepul |
| `pipeline` | `pipeline("sentiment-analysis", model=...)` | modelni bitta qatorda ishga tayyorlaydi |
| Javob | `{"label": "POSITIVE", "score": 0.99}` | `label` — sinf (POSITIVE — yaxshi, NEGATIVE — yomon), `score` — ishonch |
| Token | `baholovchi.tokenizer.tokenize(matn)` | model ko‘radigan bo‘lak: butun so‘z yoki so‘z bo‘lagi (`##` — davomi) |
| Parametr | — | o‘qitishda topilgan vazn va siljishlar. Bizning modelda 54 ta, bu modelda 67 mln |
| Ishonch | `score` | modelning o‘ziga ishonchi. **To‘g‘rilik kafolati emas!** |

**Bizning model nimani o‘qigan?** DistilBERT — **inglizcha** kino sharhlarida (SST-2) o‘qitilgan. Model o‘zi o‘qigan tilda va sohada kuchli, boshqa joyda — ojiz.

| | 8-dars: so‘zlar qopi | Bugun: tayyor model |
|---|---|---|
| Kim o‘qitdi | biz, 40 ta sharhda | boshqalar, o‘n minglab sharhda |
| Parametrlar | 54 ta | 67 mln |
| «yaxshi emas» | tushunmadi | tushunadi (inglizchada) |
| Til | o‘zbekcha | inglizcha |
| Internet / kuch | kerak emas | o‘rnatish uchun bir marta internet, ishlash uchun — oddiy protsessor |

```python
import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"   # model internetdan emas, papkadan yuklanadi

MODEL_YOLI = os.path.join(sys.prefix, "share", "darslar", "kayfiyat_modeli")   # modelning papkasi

import torch
torch.set_num_threads(1)   # 30 ta talaba bitta serverda
```

## Namuna: qadamma-qadam

**1-qadam. Modelni yuklash.** Bitta qator — va 67 mln parametrli model tayyor.

```python
from transformers import pipeline

baholovchi = pipeline("sentiment-analysis", model=MODEL_YOLI)
print("Model tayyor")
```

**2-qadam. Bitta sharh.** Javob — ro‘yxat, uning ichida lug‘at: `label` va `score`.

```python
natija = baholovchi("The food was delicious")
print(natija)
print("Sinf:", natija[0]["label"], " ishonch:", round(natija[0]["score"], 3))
```

**3-qadam. Inkor.** 8-darsdagi model «yaxshi emas» ni tushunmagan edi. Bu model-chi?

```python
sharhlar = ["The food was good", "The food was not good", "Not bad at all"]
for matn, r in zip(sharhlar, baholovchi(sharhlar)):
    print(matn, "->", r["label"], round(r["score"], 3))
```

Model so‘zlar **tartibi va birikmasini** ko‘radi: «not good» — yomon, «not bad» — yaxshi. So‘zlar qopi buni qila olmasdi.

**4-qadam. Model nimani ko‘radi — tokenlar.**

```python
print(baholovchi.tokenizer.tokenize("The food was delicious"))
print(baholovchi.tokenizer.tokenize("Ovqat juda mazali"))
```

Inglizcha so‘zlar butun, o‘zbekcha so‘zlar esa ma’nosiz bo‘laklarga bo‘lindi: `o`, `##v`, `##qa`, `##t`. Model bu bo‘laklarni o‘qish paytida deyarli ko‘rmagan.

**5-qadam. Model qanchalik katta?**

```python
parametrlar = sum(p.numel() for p in baholovchi.model.parameters())
print("Parametrlar soni:", parametrlar)
```

**6-qadam. Ehtimol qayerdan chiqadi?** Model har bir sinf uchun son (`logits`) chiqaradi. Keyin **softmax** ularni ehtimolga aylantiradi — bu ikki va undan ko‘p sinf uchun sigmoidaning o‘zi.

```python
import torch

kirish = baholovchi.tokenizer("The food was delicious", return_tensors="pt")
with torch.no_grad():
    logits = baholovchi.model(**kirish).logits
print("logits [NEGATIVE, POSITIVE]:", logits[0].numpy().round(2))
print("softmax [NEGATIVE, POSITIVE]:", torch.softmax(logits, dim=1)[0].numpy().round(4).tolist())
```

Softmax dagi ikkinchi son — 2-qadamdagi `score` ning o‘zi.

**7-qadam. O‘zbekcha sharhlar.** 6 ta sharh, haqiqiy baho ma’lum: 1 — yaxshi, 0 — yomon.

```python
uz = ["Ovqat juda mazali", "Xizmat yomon", "Xona toza", "Yomon kafe", "Menga yoqmadi", "Somsa mazali"]
haqiqiy = [1, 0, 1, 0, 0, 1]

togri = 0
for matn, h, r in zip(uz, haqiqiy, baholovchi(uz)):
    b = 1 if r["label"] == "POSITIVE" else 0
    if b == h:
        togri = togri + 1
    print(matn, "->", r["label"], round(r["score"], 2), "✓" if b == h else "✗")
print("To'g'ri:", togri, "/", len(uz))
```

Yarmi xato — tanga tashlagandek. «Yomon kafe» ni ham «yaxshi» dedi. Katta model ham o‘zi bilmagan tilda ojiz.

**8-qadam. Yuqori ishonch — to‘g‘ri javob degani emas.**

```python
for matn in ["The cafe opens at nine", "The prices are low"]:
    r = baholovchi(matn)[0]
    print(matn, "->", r["label"], round(r["score"], 3))
```

1. «The cafe opens at nine» — oddiy xabar, na yaxshi, na yomon. Lekin modelda **neytral sinf yo‘q**: u ikkitadan birini tanlashga majbur va 0.995 ishonch bilan «yaxshi» dedi.
2. «The prices are low» — kafe uchun yaxshi xabar. Model kino sharhlarida o‘qigan, u yerda «low» ko‘pincha yomon ma’noda. Natija — 1.0 ishonch bilan «yomon». Bu **soha** muammosi.

## Topshiriqlar

Avval quyidagi katakchani ishga tushiring. `tekshir(matn)` — model javobi, ishonchi va **tokenlari**.

```python
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from transformers import pipeline

baholovchi = pipeline("sentiment-analysis", model=MODEL_YOLI)
kafe = pd.read_csv("data/kafe.csv")        # 8-darsdagi o'zbekcha sharhlar
kafe_en = pd.read_csv("data/kafe_en.csv")  # xuddi shu sharhlar inglizchada


def tekshir(matn):
    r = baholovchi(matn)[0]
    print("Matn:", matn)
    print("   tokenlar:", baholovchi.tokenizer.tokenize(matn))
    print("   javob:", r["label"], " ishonch:", round(r["score"], 3))


print(len(kafe), "ta sharh, ikki tilda")
```

### 1-bosqich. Bashorat qil (2 ball)

Kodni **ishga tushirmasdan** javob bering. Javobni pastdagi katakchaga `javob_1a = ...` ko‘rinishida yozing.

**1a, 1b.**
```python
natija = [{"label": "NEGATIVE", "score": 0.98}]
print(natija[0]["label"])                  # javob_1a
print(round(1 - natija[0]["score"], 2))    # javob_1b — POSITIVE ehtimoli
```

**1c, 1d.**
```python
javoblar = baholovchi(["Good", "Bad", "Nice"])
print(len(javoblar))                       # javob_1c
r = {"label": "NEGATIVE", "score": 0.7}
print(1 if r["label"] == "POSITIVE" else 0)   # javob_1d
```

```python
# Javoblar:
javob_1a = "NEGATIVE"
javob_1b = 0.02
javob_1c = 3
javob_1d = 0
```

```python
# Javoblar:
javob_1a = "NEGATIVE"
javob_1b = 0.02
javob_1c = 3
javob_1d = 0
```

```python
assert "javob_1a" in globals(), "javob_1a topilmadi"
assert "javob_1b" in globals(), "javob_1b topilmadi"
```

```python
assert "javob_1c" in globals(), "javob_1c topilmadi"
assert "javob_1d" in globals(), "javob_1d topilmadi"
```

### 2-bosqich. Model nega adashdi? (3 ball)

Kod to‘g‘ri, lekin model adashyapti. Har bir holatda:
1. `tekshir()` natijasini o‘qing — javob, ishonch, tokenlar;
2. sababni yozing — quyidagi uchtadan biri (har biri bir marta):
   - `"til"` — model bu tilni bilmaydi;
   - `"aralash"` — bitta sharhda ikki xil fikr, model esa bitta javob beradi;
   - `"kinoya"` — so‘zlar musbat, ma’no esa salbiy;
3. **tuzating:** modelni emas, unga beriladigan **matnni** yoki matnni berish **usulini** o‘zgartiring.

**2a.** «Yomon kafe» — yomon sharh. Model esa «yaxshi» deyapti.

```python
tekshir("Yomon kafe")
```

Sababni `sabab_2a` ga yozing. Tuzatish: sharhni modelga tushunarli qiling — `tarjima_2a` ga uning **inglizcha tarjimasini** yozing.

```python
sabab_2a = "til"
tarjima_2a = "Bad cafe"
# Yechimingizni shu yerga yozing

tekshir(tarjima_2a)   # NEGATIVE bo'lishi kerak
```

```python
assert "sabab_2a" in globals(), "sabab_2a topilmadi"
assert "tarjima_2a" in globals(), "tarjima_2a topilmadi"
assert baholovchi(tarjima_2a)[0]["label"] == "NEGATIVE", "tarjima hali ham NEGATIVE emas"
```

**2b.** «The food was great but the service was terrible» — ovqat yaxshi, xizmat yomon. Model faqat bitta javob berdi va ovqat haqidagi fikr yo‘qoldi.

```python
tekshir("The food was great but the service was terrible")
```

Sababni `sabab_2b` ga yozing. Tuzatish: `qismlab(matn)` funksiyasi hozir butun matnni bitta qism qilib qaytaradi. Uni shunday o‘zgartiring: matnni `" but "` bo‘yicha qismlarga bo‘lib, **ro‘yxat** qaytarsin. Shunda har bir qism alohida baholanadi.

```python
sabab_2b = ""
# Yechimingizni shu yerga yozing
...

def qismlab(matn):
    return [matn]
# Yechimingizni shu yerga yozing
...

for qism in qismlab("The food was great but the service was terrible"):
    tekshir(qism)   # birinchisi POSITIVE, ikkinchisi NEGATIVE bo'lishi kerak
```

```python
assert "sabab_2b" in globals(), "sabab_2b topilmadi"
assert "qismlab" in globals(), "qismlab topilmadi"
assert [baholovchi(_q)[0]["label"] for _q in qismlab("The food was great but the service was terrible")] == ["POSITIVE", "NEGATIVE"], "ikki qism: POSITIVE va NEGATIVE bo'lishi kerak"
```

**2c.** «Oh wonderful, we waited two hours» — mijoz ikki soat kutib, jahli chiqqan. Model esa 0.999 ishonch bilan «yaxshi» deyapti.

```python
tekshir("Oh wonderful, we waited two hours")
```

Sababni `sabab_2c` ga yozing. Tuzatish: model ohangni sezmaydi — `ochiq_2c` ga xuddi shu fikrni **kinoyasiz, ochiq** yozing (inglizcha).

```python
sabab_2c = "til"
ochiq_2c = ""
# Yechimingizni shu yerga yozing
...
tekshir(ochiq_2c)   # NEGATIVE bo'lishi kerak
```

```python
assert "sabab_2c" in globals(), "sabab_2c topilmadi"
assert "ochiq_2c" in globals(), "ochiq_2c topilmadi"
assert baholovchi(ochiq_2c)[0]["label"] == "NEGATIVE", "ochiq matn hali ham NEGATIVE emas"
```

### 3-bosqich. Tartibga sol (1 ball)

Qatorlar aralashib ketgan. Ularni to‘g‘ri tartibda pastdagi katakchaga yozing: dastur modelni yuklashi, ikki sharhni baholashi va sinflarini chiqarishi kerak.
```python
print(natija_3)
natija_3 = [r["label"] for r in baholovchi_3(sharhlar_3)]
from transformers import pipeline
baholovchi_3 = pipeline("sentiment-analysis", model=MODEL_YOLI)
sharhlar_3 = ["The tea was cold", "Lovely place"]
```

```python
# Yechimingizni shu yerga yozing
...
```

```python
assert "natija_3" in globals(), "natija_3 topilmadi"
```

### 4-bosqich. O‘zing yoz (2 ball)

Bir xil 40 ta sharh — o‘zbekcha (`kafe`) va inglizcha (`kafe_en`). Model qaysi tilda qanchalik aniq? Har bir izoh ostiga kodini yozing.

Yordam: `baholovchi(list(kafe["matn"]))` — hamma sharhlar uchun javoblar ro‘yxati.

```python
# 1. kafe (o'zbekcha) matnlarini baholovchi ga bering, javoblarni natija_uz ga saqlang
# Yechimingizni shu yerga yozing
...
# 2. Har bir javobni songa aylantiring: POSITIVE — 1, NEGATIVE — 0; natija — bashorat_uz ro'yxati
# Yechimingizni shu yerga yozing
...
# 3. O'zbekcha sharhlardagi aniqlikni aniqlik_uz ga saqlang: accuracy_score(kafe["baho"], bashorat_uz)
# Yechimingizni shu yerga yozing
...
# 4. Xuddi shuni kafe_en (inglizcha) uchun bajaring va aniqlik_en ga saqlang
# Yechimingizni shu yerga yozing
...
# 5. Ikkala aniqlikni chiqaring
# Yechimingizni shu yerga yozing
...
```

```python
assert "aniqlik_uz" in globals(), "aniqlik_uz topilmadi"
```

```python
assert "aniqlik_en" in globals(), "aniqlik_en topilmadi"
```

### 5-bosqich. Nima o‘zgaradi? (2 ball)

Pastdagi kod o‘zbekcha sharhlarda modelning o‘rtacha **ishonchini** hisoblaydi. Avval shu holicha ishga tushiring. Keyin **faqat bitta qiymatni** o‘zgartiring: `faqat_xatolar = False` o‘rniga `True` yozing — endi faqat model **adashgan** sharhlar olinadi. Qayta ishga tushiring.

```python
natijalar_5 = baholovchi(list(kafe["matn"]))
bashorat_5 = [1 if r["label"] == "POSITIVE" else 0 for r in natijalar_5]

faqat_xatolar = False
# Yechimingizni shu yerga yozing
...

ishonchlar = []
for r, b, h in zip(natijalar_5, bashorat_5, kafe["baho"]):
    if faqat_xatolar and b == h:
        continue   # to'g'ri javoblarni tashlab ketamiz
    ishonchlar.append(r["score"])
ishonch_5 = np.mean(ishonchlar)
print(len(ishonchlar), "ta sharh, o'rtacha ishonch:", round(ishonch_5, 2))
```

```python
assert "ishonch_5" in globals(), "ishonch_5 topilmadi"
assert "faqat_xatolar" in globals(), "faqat_xatolar topilmadi"
```

**Savol:** model **adashgan** sharhlarda ham o‘ziga 0.5 dan ko‘proq ishondimi? Javobni `javob_5` ga yozing: `"ha"` yoki `"yoq"`.

```python
# Javob:
# Yechimingizni shu yerga yozing
...
```

```python
assert "javob_5" in globals(), "javob_5 topilmadi"
```

## Yakun

1. Tayyor model — boshqalar o‘qitgan model. `pipeline` bilan bir qatorda ishlatiladi, o‘qitish shart emas.
2. U so‘zlar tartibini ko‘radi: «not good» ni tushunadi — so‘zlar qopi buni qila olmasdi.
3. Model o‘zi o‘qigan **tilda** va **sohada** kuchli: inglizcha sharhlarda 0.975, o‘zbekchada 0.55.
4. Ishonch — to‘g‘rilik emas: model adashganda ham o‘ziga ishonadi. Neytral sinf yo‘q bo‘lsa, u baribir tanlaydi.
5. Ko‘pincha modelni emas, unga beriladigan **matnni** tuzatamiz: tarjima qilamiz, qismlarga bo‘lamiz, ochiq yozamiz.

Daftarni saqlang va **Submit** tugmasini bosing.



---

# 15-savol-javob — Savol_javob.ipynb

**[Ishni topshirish](/jupyter/services/school/submit-page/l/20)**

# Savol-javob: TF-IDF bilan javob qidirish

**Sun’iy intellekt texnologiyalari (SIT404) · Laboratoriya mashg‘uloti**

ChatGPT kabi yordamchilar hujjatlar bilan ishlaganda avval **qidiradi**: savolga mos bo‘lakni topadi, keyin u asosida javob yozadi. Bu **RAG** (Retrieval-Augmented Generation — qidiruv bilan boyitilgan generatsiya). Bugun uning birinchi va eng muhim qismini quramiz — **qidiruvchini**: u savollar bazasidan eng o‘xshash savolni topib, uning javobini qaytaradi.

Tartib: Asosiy tushunchalar → Namuna: Jupyter yordamchisi → 8 ta oddiy topshiriq: Python xatolari yordamchisi. Topshiriqlar bir-biriga ulanadi. Jami **10 ball**. Katakchalarni yuqoridan pastga tartib bilan ishga tushiring. «Tekshiruv» katakchalarini o‘zgartirmang.

## Asosiy tushunchalar

| Tushuncha | Pythonda | Ma’nosi |
|---|---|---|
| Bilimlar bazasi | `faq` jadvali | savol va javob juftliklari |
| Qidiruv | — | foydalanuvchi savoliga eng o‘xshash savolni topish |
| TF (so‘z chastotasi) | — | so‘z savolda necha marta uchragan |
| IDF (so‘z kamyobligi) | `v.idf_` | so‘z qancha **kam** savolda uchrasa, shuncha **muhim** |
| TF-IDF | `TfidfVectorizer` | TF × IDF: 8-darsdagi so‘zlar qopi, lekin har bir so‘z o‘z og‘irligi bilan |
| Kosinus o‘xshashlik | `cosine_similarity(a, b)` | ikki vektor qanchalik bir tomonga qaragan: 1 — juda o‘xshash, 0 — umumiy so‘z yo‘q |
| Chegara | `chegara = 0.4` | o‘xshashlik undan past bo‘lsa — «bilmayman» deyish, noto‘g‘ri javob bermaslik |

### Qo‘lda: nega IDF kerak?

«qanday» so‘zi deyarli har bir savolda bor — u savollarni bir-biridan ajratmaydi. «IndentationError» esa faqat bitta savolda — u aynan qaysi savol ekanini aytadi. IDF shuni hisobga oladi: tez-tez uchraydigan so‘zga kichik, kam uchraydiganiga katta og‘irlik beradi.

### Qo‘lda: kosinus o‘xshashlik

Lug‘at: **daftar, saqlash, kernel**. Foydalanuvchi savoli — «daftar saqlash» → `[1, 1, 0]`.

| Bazadagi savol | Vektor | O‘xshashlik | Nega |
|---|---|---|---|
| daftar saqlash | `[1, 1, 0]` | **1.0** | so‘zlar bir xil |
| daftar | `[1, 0, 0]` | **0.71** | bitta umumiy so‘z |
| kernel | `[0, 0, 1]` | **0** | umumiy so‘z yo‘q |

Eng katta o‘xshashlik — topilgan savol. Uning javobini qaytaramiz.

## Namuna: Jupyter yordamchisi qadamma-qadam

**1-qadam. Bilimlar bazasi.** 10 ta savol va javob.

```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

faq = pd.read_csv("data/jupyter_faq.csv")
for i in range(3):
    print(i, faq["savol"][i], "->", faq["javob"][i])
```

**2-qadam. TF-IDF.** Bazadagi savollardan lug‘at tuzamiz va har bir so‘zning IDF og‘irligini ko‘ramiz.

```python
v = TfidfVectorizer(token_pattern=r"[\w']+")
X = v.fit_transform(faq["savol"])
print("Matritsa:", X.shape, "— 10 ta savol, lug'atda", len(v.vocabulary_), "ta so'z")

idf = pd.Series(v.idf_, index=v.get_feature_names_out()).sort_values()
print(idf.head(3).round(2))
print(idf.tail(3).round(2))
```

«qanday» — 10 ta savolning 8 tasida bor, shuning uchun IDF eng kichik. Bitta savolda uchraydigan so‘zlarning IDF i eng katta.

**3-qadam. Foydalanuvchi savoli — vektor.** Faqat lug‘atdagi so‘zlar hisobga olinadi.

```python
savol = "Daftarni qanday saqlash mumkin"
q = v.transform([savol])
for soz, i in v.vocabulary_.items():
    if q[0, i] > 0:
        print(soz, round(q[0, i], 2))
```

«saqlash» va «mumkin» lug‘atda yo‘q — tashlab yuborildi. «daftarni» og‘irligi «qanday» nikidan katta.

**4-qadam. Kosinus o‘xshashlik.** Savolni bazadagi har bir savol bilan solishtiramiz.

```python
oxshashlik = cosine_similarity(q, X)[0]
natija = pd.DataFrame({"savol": faq["savol"], "oxshashlik": oxshashlik.round(2)})
print(natija.sort_values("oxshashlik", ascending=False).head(4))
```

**5-qadam. Javob.** Eng katta o‘xshashlik o‘rni — `argmax()`.

```python
i = oxshashlik.argmax()
print("Topilgan savol:", faq["savol"][i])
print("Javob:", faq["javob"][i])
```

**6-qadam. Boshqacha so‘rasak-chi?**

```python
for savol in ["Topshiriqni qanday jo'nataman", "Daftarimni qanday saqlayman", "Kod juda sekin ishlayapti"]:
    o = cosine_similarity(v.transform([savol]), X)[0]
    print(savol, "->", faq["savol"][o.argmax()], round(o.max(), 2))
```

Uchala savol ham to‘g‘ri topildi — umumiy so‘zlar yetarli. Lekin diqqat: «daftarimni» va «daftarni» qidiruvchi uchun **har xil so‘z**. O‘zbek tilida qo‘shimchalar ko‘p, shuning uchun so‘zlar ko‘pincha mos kelmay qoladi.

**7-qadam. Bazada yo‘q savol.** Eng katta o‘xshashlik ham past bo‘ladi — bunda «bilmayman» deyish kerak.

```python
chegara = 0.4
for savol in ["Ertaga dars bormi", "Bugun havo qanday"]:
    o = cosine_similarity(v.transform([savol]), X)[0]
    javob = faq["javob"][o.argmax()] if o.max() >= chegara else "Kechirasiz, bu savolga javob bilmayman."
    print(savol, "|", round(o.max(), 2), "|", javob)
```

«Bugun havo qanday» da faqat «qanday» mos keldi: o‘xshashlik 0.32 — chegaradan past, yordamchi to‘g‘ri «bilmayman» dedi. Chegara bo‘lmasa, u havo haqidagi savolga topshiriq haqida javob bergan bo‘lardi.

**8-qadam. Hammasini bitta funksiyaga yig‘amiz.**

```python
def yordamchi(savol, chegara=0.4):
    o = cosine_similarity(v.transform([savol]), X)[0]
    if o.max() < chegara:
        return "Kechirasiz, bu savolga javob bilmayman."
    return faq["javob"][o.argmax()]


print(yordamchi("Yangi katakcha qanday qo'shiladi"))
print(yordamchi("Kernel nima"))
```

**Keyingi qadam — RAG.** Bizning yordamchi tayyor javobni qaytaradi. RAG da topilgan matn til modeliga (LLM) beriladi va u savolga moslab yangi javob yozadi. Lekin yaxshi javobning yarmi — **to‘g‘ri qidiruv**: model noto‘g‘ri matn olsa, noto‘g‘ri javob yozadi.

## Topshiriqlar: Python xatolari yordamchisi

Talabalar ko‘p uchratadigan xatolar bo‘yicha savollar bazasi. Avval quyidagi katakchani ishga tushiring.

```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Namunadagi qidiruvchini o'chiramiz — topshiriqlarda uni o'zingiz quringiz
for _nom in ["v", "X", "yordamchi", "eng_oxshash", "javob_ber", "top3"]:
    globals().pop(_nom, None)

faq = pd.read_csv("data/xatolar_faq.csv")
print(faq["savol"].tolist())
```

### 1-topshiriq (1 ball)

Bazada nechta savol bor? Natijani `savollar_soni` ga saqlang.

```python
# Yechimingizni shu yerga yozing
savollar_soni = len(faq)
print(savollar_soni)
```

```python
assert "savollar_soni" in globals(), "savollar_soni topilmadi"
```

### 2-topshiriq (1 ball)

`v` nomli `TfidfVectorizer(token_pattern=r"[\w']+")` yarating va bazadagi **savollar** ustunidan `X` matritsani tuzing (`fit_transform`). `X.shape` ni chiqaring.

```python
# Yechimingizni shu yerga yozing
v = TfidfVectorizer(token_pattern=r"[\w']+")
X = v.fit_transform(faq["savol"])
print(X.shape)
```

```python
assert "v" in globals(), "v topilmadi"
assert "X" in globals(), "X topilmadi"
assert X.shape[0] == 12, "X da 12 ta qator bo'lishi kerak: har bir savol uchun bittadan"
```

### 3-topshiriq (1 ball)

«nima» so‘zining IDF og‘irligini toping va `idf_nima` ga saqlang.

Yordam: so‘zning ustun raqami — `v.vocabulary_["nima"]`, IDF qiymatlari — `v.idf_`.

O‘ylab ko‘ring: nega «nima» ning IDF i kichik?

```python
# Yechimingizni shu yerga yozing
idf_nima = v.idf_[v.vocabulary_["nima"]]
print(round(idf_nima, 2))
```

```python
assert "idf_nima" in globals(), "idf_nima topilmadi"
```

### 4-topshiriq (2 ball)

`eng_oxshash(savol)` funksiyasini yozing. U savolni `v` bilan vektorga aylantirib, `X` dagi barcha savollar bilan kosinus o‘xshashligini hisoblasin va **ikki son** qaytarsin: eng o‘xshash savolning tartib raqami va o‘xshashlik qiymati.

Misol: `eng_oxshash("int() ValueError")` → `(8, 0.68...)`.

Yordam: Namunaning 4- va 5-qadamlariga qarang. Ikki qiymat qaytarish: `return i, o.max()`.

```python
# Yechimingizni shu yerga yozing
def eng_oxshash(savol):
    o = cosine_similarity(v.transform([savol]), X)[0]
    i = o.argmax()
    return i, o.max()

print(eng_oxshash("int() ValueError"))
```

```python
assert "eng_oxshash" in globals(), "eng_oxshash topilmadi"
_i, _x = eng_oxshash("int() ValueError")
assert int(_i) == 8 and abs(_x - 0.681) < 0.01, "misol: (8, 0.68...)"
```

### 5-topshiriq (1 ball)

`javob_ber(savol)` funksiyasini yozing: `eng_oxshash` yordamida topilgan savolning **javobini** qaytarsin (`faq["javob"][...]`).

```python
# Yechimingizni shu yerga yozing
def javob_ber(savol):
    i, _ = eng_oxshash(savol)
    return faq["javob"][i]

print(javob_ber("nameerror chiqdi nima qilaman"))
```

```python
assert "javob_ber" in globals(), "javob_ber topilmadi"
```

### 6-topshiriq (2 ball)

`yordamchi(savol, chegara=0.4)` funksiyasini yozing: o‘xshashlik `chegara` dan kichik bo‘lsa `"Kechirasiz, bu savolga javob bilmayman."` qaytarsin, aks holda topilgan javobni qaytarsin.

```python
# Yechimingizni shu yerga yozing
def yordamchi(savol, chegara=0.4):
    i, oxshashlik = eng_oxshash(savol)
    if oxshashlik < chegara:
        return "Kechirasiz, bu savolga javob bilmayman."
    return faq["javob"][i]

print(yordamchi("Ertaga dars bormi"))
print(yordamchi("int() ValueError"))
```

```python
assert "yordamchi" in globals(), "yordamchi topilmadi"
```

### 7-topshiriq (1 ball)

Ba’zan bitta javob kam — foydalanuvchiga eng o‘xshash **3 ta** savolni ko‘rsatish foydali. `top3(savol)` funksiyasini yozing: o‘xshashlik bo‘yicha eng yaxshi 3 ta savolning tartib raqamlarini ro‘yxat qilib qaytarsin (eng o‘xshashi birinchi).

Yordam: `np.argsort(o)` — kichikdan kattaga tartib raqamlari, `[::-1]` — teskari, `[:3]` — birinchi uchtasi.

```python
# Yechimingizni shu yerga yozing
def top3(savol):
    o = cosine_similarity(v.transform([savol]), X)[0]
    return list(np.argsort(o)[::-1][:3])

for i in top3("SyntaxError qanday tuzataman"):
    print(i, faq["savol"][i])
```

```python
assert "top3" in globals(), "top3 topilmadi"
```

### 8-topshiriq (1 ball)

Pastdagi kod ikki savolni tekshiradi: biri bazada **yo‘q** (havo haqida), ikkinchisi — **bor**. Avval shu holicha ishga tushiring: havo haqidagi savolga yordamchi nima dedi?

Keyin **faqat bitta sonni** o‘zgartiring: `chegara_8 = 0.4` o‘rniga `chegara_8 = 0.6` yozing va qayta ishga tushiring. Savol: SyntaxError haqidagi savolga yordamchi endi javob berdimi? `javob_8` ga yozing: `"ha"` yoki `"yoq"`.

```python
chegara_8 = 0.6
# Yechimingizni shu yerga yozing
...
for savol in ["Bugun havo qanday", "SyntaxError qanday tuzataman"]:
    print(savol, "->", yordamchi(savol, chegara_8))
```

```python
# Javob:
# Yechimingizni shu yerga yozing
javob_8 = "yoq"
```

```python
assert "chegara_8" in globals(), "chegara_8 topilmadi"
assert "javob_8" in globals(), "javob_8 topilmadi"
```

## Yakun

1. Qidiruvchi savol va bazadagi savollarni TF-IDF vektorlarga aylantiradi va kosinus o‘xshashlik bilan solishtiradi.
2. IDF tez-tez uchraydigan so‘zlarning («qanday», «nima») og‘irligini kamaytiradi.
3. Chegara — muvozanat: past bo‘lsa, yordamchi noto‘g‘ri javob beradi («havo» savoliga xato haqida javob); baland bo‘lsa, to‘g‘ri savollarga ham «bilmayman» deydi.
4. So‘zlar so‘zma-so‘z solishtiriladi: «daftarimni» ≠ «daftarni», sinonimlar topilmaydi. Katta RAG tizimlari buni **embedding** (ma’noni ifodalovchi vektorlar) bilan hal qiladi.
5. RAG = qidiruv + til modeli. Qidiruv noto‘g‘ri bo‘lsa, eng kuchli model ham noto‘g‘ri javob yozadi.

Daftarni saqlang va **Submit** tugmasini bosing.



---

# 16-pytorch-asoslari — PyTorch_asoslari.ipynb

**[Ishni topshirish](/jupyter/services/school/submit-page/l/21)**

# PyTorch: birinchi neyron tarmoq

**Sun’iy intellekt texnologiyalari (SIT404) · Laboratoriya mashg‘uloti**

7-darsda neyronni o‘qitish uchun xatoni va w, b ni o‘zgartirishni **qo‘lda** yozdik. Katta tarmoqlarda millionlab vazn bor — ularni qo‘lda yozib bo‘lmaydi. **PyTorch** — neyron tarmoqlar uchun eng mashhur kutubxonalardan biri: u hosilalarni **o‘zi** hisoblaydi, biz faqat tarmoqni quramiz va o‘qitish siklini yozamiz.

Tartib: Asosiy tushunchalar → Namuna → 8 ta oddiy topshiriq. Jami **10 ball**. Katakchalarni yuqoridan pastga tartib bilan ishga tushiring. «Tekshiruv» katakchalarini o‘zgartirmang.

## Asosiy tushunchalar

| Tushuncha | Pythonda | Ma’nosi |
|---|---|---|
| Tenzor | `torch.tensor([1.0, 2.0])` | NumPy massiviga o‘xshash, lekin hosilani o‘zi hisoblay oladi |
| `requires_grad=True` | `torch.tensor(2.0, requires_grad=True)` | «shu son bo‘yicha hosila kerak» |
| `backward()` | `loss.backward()` | barcha hosilalarni avtomatik hisoblaydi (**autograd**) |
| Hosila | `w.grad` | w ni ozgina oshirsak, xato qanchaga o‘zgaradi |
| Chiziqli qatlam | `nn.Linear(k, n)` | k ta kirish, n ta neyron: har biri `w·x + b` |
| ReLU | `nn.ReLU()` | manfiy sonni 0 qiladi — qatlamlar orasidagi aktivatsiya |
| Ketma-ket tarmoq | `nn.Sequential(...)` | qatlamlarni birin-ketin ulash |
| Xato funksiyasi | `nn.BCEWithLogitsLoss()`, `nn.CrossEntropyLoss()` | ikki sinf uchun / ko‘p sinf uchun |
| Optimizator | `torch.optim.SGD(model.parameters(), lr=0.5)` | vaznlarni xato kamayadigan tomonga suradi. `lr` — qadam uzunligi |
| Epoxa | — | butun o‘quv ma’lumotidan bir marta o‘tish |

### O‘qitish sikli — 5 qator

```python
for epoxa in range(1000):
    opt.zero_grad()              # 1. eski hosilalarni tozalash
    chiqish = model(X)           # 2. bashorat
    loss = loss_fn(chiqish, y)   # 3. xato
    loss.backward()              # 4. hosilalar (PyTorch o'zi hisoblaydi)
    opt.step()                   # 5. vaznlarni ozgina surish
```

Bu 7-darsdagi gradient tushishning o‘zi: «bashorat → xato → w va b ni tuzatish». Faqat hosilani biz emas, PyTorch topadi.

### Qo‘lda: hosila

Xato: L = (w·x + b − y)². w = 2, x = 3, b = 1, y = 5 bo‘lsin.
- bashorat = 2·3 + 1 = 7, xato = 7 − 5 = 2, L = 2² = **4**;
- dL/dw = 2·(7 − 5)·3 = **12** — w ni oshirsak, xato tez o‘sadi, demak w ni **kamaytirish** kerak;
- dL/db = 2·(7 − 5) = **4**.

Namunaning 2-qadamida PyTorch xuddi shu sonlarni o‘zi topadi.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_digits

torch.set_num_threads(2)   # server hammaga yetishi uchun: har bir daftar 2 ta yadro ishlatadi
torch.manual_seed(0)       # natijalar hammada bir xil chiqishi uchun
print("PyTorch", torch.__version__)
```

## Namuna: qadamma-qadam

**1-qadam. Tenzor.** NumPy dagidek amallar.

```python
t = torch.tensor([1.0, 2.0, 3.0])
print(t * 2)
print(t.sum(), t.mean())
print("Oddiy son:", t.mean().item())   # .item() — tenzordan Python soniga
```

**2-qadam. Autograd.** «Qo‘lda: hosila» misolini PyTorch ga beramiz.

```python
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x, y = 3.0, 5.0

L = (w * x + b - y) ** 2
L.backward()
print("L =", L.item())
print("dL/dw =", w.grad.item(), "  dL/db =", b.grad.item())
```

12 va 4 — qo‘lda hisoblagandek. Biz faqat formulani yozdik, hosilani PyTorch topdi.

**3-qadam. Neyron — `nn.Linear(1, 1)`.** 1 ta kirish, 1 ta neyron: ichida bitta `w` va bitta `b`.

```python
neyron = nn.Linear(1, 1)
print("w =", neyron.weight.item(), " b =", neyron.bias.item())
print(neyron(torch.tensor([[5.0]])))   # 5 soat uchun z = w*5 + b
```

Boshida w va b — tasodifiy. Kirish **jadval** ko‘rinishida beriladi: `[[5.0]]` — 1 qator, 1 ustun.

**4-qadam. Neyronni o‘qitish.** Kechagi `imtihon.csv`: soat → o‘tdimi. `BCEWithLogitsLoss` — ikki sinf uchun xato: u sigmoidani o‘zi ichida qo‘llaydi, shuning uchun model sof `z` chiqaradi.

```python
df = pd.read_csv("data/imtihon.csv")
df["otdi"] = (df["ball"] >= 60).astype(int)
train, test = train_test_split(df, test_size=0.25, random_state=3)
X = torch.tensor(train[["soat"]].values, dtype=torch.float32)
y = torch.tensor(train[["otdi"]].values, dtype=torch.float32)

torch.manual_seed(0)
neyron = nn.Linear(1, 1)
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.SGD(neyron.parameters(), lr=0.5)

for epoxa in range(1, 1001):
    opt.zero_grad()
    loss = loss_fn(neyron(X), y)
    loss.backward()
    opt.step()
    if epoxa in [1, 10, 100, 1000]:
        print(str(epoxa) + "-epoxa: xato =", round(loss.item(), 3))

w, b = neyron.weight.item(), neyron.bias.item()
print("w =", round(w, 2), " b =", round(b, 2), " chegara =", round(-b / w, 2), "soat")
```

Xato kamaydi: neyron o‘rgandi. w = 1.36, b = −7.35 — **7-darsda qo‘lda yozgan gradient tushish aynan shu sonlarni topgan edi.** Chegara 5.42 soat.

**5-qadam. Ehtimol va aniqlik.** Model `z` chiqaradi, ehtimol uchun `torch.sigmoid` qo‘llaymiz.

```python
print("5 soat: o'tish ehtimoli", round(torch.sigmoid(neyron(torch.tensor([[5.0]]))).item(), 2))

X_test = torch.tensor(test[["soat"]].values, dtype=torch.float32)
y_test = torch.tensor(test[["otdi"]].values, dtype=torch.float32)
bashorat = (torch.sigmoid(neyron(X_test)) >= 0.5).float()
print("Test aniqligi:", round((bashorat == y_test).float().mean().item(), 3))
```

**6-qadam. Ko‘p neyron — tarmoq.** 8×8 raqamlar: 64 kirish → 32 neyron → ReLU → 10 chiqish (har bir raqam uchun bittadan). Piksellarni 16 ga bo‘lamiz: qiymatlar 0 dan 1 gacha bo‘ladi.

```python
raqamlar = load_digits()
X_tr, X_te, y_tr, y_te = train_test_split(raqamlar.data / 16, raqamlar.target, test_size=0.25, random_state=0)
X_tr = torch.tensor(X_tr, dtype=torch.float32)
X_te = torch.tensor(X_te, dtype=torch.float32)
y_tr = torch.tensor(y_tr)
y_te = torch.tensor(y_te)

torch.manual_seed(0)
tarmoq = nn.Sequential(
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 10),
)
print(tarmoq)
print("Vazn va siljishlar:", sum(p.numel() for p in tarmoq.parameters()))
```

2410 — 7-darsdagi `MLPClassifier` bilan bir xil: tarmoq tuzilishi ham bir xil. Endi uni o‘zimiz o‘qitamiz.

**7-qadam. Tarmoqni o‘qitish.** Ko‘p sinf uchun xato — `CrossEntropyLoss`, optimizator — `Adam` (SGD ning aqlliroq turi).

```python
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(tarmoq.parameters(), lr=0.01)
xatolar = []
for epoxa in range(200):
    opt.zero_grad()
    loss = loss_fn(tarmoq(X_tr), y_tr)
    loss.backward()
    opt.step()
    xatolar.append(loss.item())

plt.plot(xatolar)
plt.xlabel("Epoxa")
plt.ylabel("Xato")
plt.show()

aniqlik = (tarmoq(X_te).argmax(dim=1) == y_te).float().mean().item()
print("Test aniqligi:", round(aniqlik, 3))
```

`tarmoq(X_te)` har bir rasm uchun 10 ta son chiqaradi. `argmax(dim=1)` — eng kattasining o‘rni, ya’ni tarmoq aytgan raqam.

**8-qadam. Tarmoq nimani ko‘rdi?**

```python
fig, ax = plt.subplots(1, 6, figsize=(9, 2))
for i in range(6):
    ax[i].imshow(X_te[i].reshape(8, 8), cmap="gray_r")
    ax[i].set_title("aytdi: " + str(tarmoq(X_te[i:i + 1]).argmax().item()))
    ax[i].axis("off")
plt.show()
```

## Topshiriqlar

1–5-topshiriqlar — ovqat yetkazish ma’lumoti (`data/yetkazish.csv`, 5-darsdagi): masofa (km) bo‘yicha buyurtma **kechikadimi** (30 daqiqadan ko‘p). 6–8-topshiriqlar — raqamlarni taniydigan tarmoq. Avval quyidagi katakchani ishga tushiring.

```python
yet = pd.read_csv("data/yetkazish.csv")
yet["kechikdi"] = (yet["daqiqa"] > 30).astype(int)
tr4, te4 = train_test_split(yet, test_size=0.25, random_state=7)
X_4 = torch.tensor(tr4[["km"]].values, dtype=torch.float32)
y_4 = torch.tensor(tr4[["kechikdi"]].values, dtype=torch.float32)

raqamlar = load_digits()
X_tr6, X_te6, y_tr6, y_te6 = train_test_split(raqamlar.data / 16, raqamlar.target, test_size=0.25, random_state=1)
X_tr6 = torch.tensor(X_tr6, dtype=torch.float32)
X_te6 = torch.tensor(X_te6, dtype=torch.float32)
y_tr6 = torch.tensor(y_tr6)
y_te6 = torch.tensor(y_te6)
print("Yetkazish:", len(tr4), "o'quv,", len(te4), "test.  Raqamlar:", len(X_tr6), "o'quv,", len(X_te6), "test")
```

### 1-topshiriq (1 ball)

`[2.0, 4.0, 6.0]` sonlaridan tenzor yarating va uning o‘rtachasini **Python soni** ko‘rinishida `ortacha_1` ga saqlang (`.mean().item()`).

```python
import torch

t = torch.tensor([2.0,4.0,6.0])
ortacha_1 = t.mean().item()
print(ortacha_1)
```

```python
assert "ortacha_1" in globals(), "ortacha_1 topilmadi"
```

### 2-topshiriq (1 ball)

PyTorch ga hosilani hisoblating: w = 3 (`requires_grad=True`), x = 2, b = 1, y = 10. Xato L = (w·x + b − y)². `L.backward()` dan keyin `w.grad` ni Python soni ko‘rinishida `grad_w` ga saqlang.

O‘ylab ko‘ring: hosila manfiy chiqsa, w ni oshirish kerakmi yoki kamaytirish?

```python
import torch
w = torch.tensor(3.0,requires_grad = True)
x = 2.0
b = 1.0
y = 10.0
L = (w * x + b -y) ** 2
L.backward()
grad_w = w.grad.item()
print(grad_w)
```

```python
assert "grad_w" in globals(), "grad_w topilmadi"
```

### 3-topshiriq (1 ball)

1 ta kirish va 1 ta neyronli qatlam `model_3` ni yarating. Undagi vazn va siljishlar sonini `parametrlar_3` ga saqlang.

Yordam: `sum(p.numel() for p in model_3.parameters())`.

```python
import torch
import torch.nn as nn
model_3 = nn.Linear(1,1)
parametrlar_3 = sum(p.numel() for p in model_3.parameters())
print(parametrlar_3)
```

```python
assert "model_3" in globals(), "model_3 topilmadi"
assert "parametrlar_3" in globals(), "parametrlar_3 topilmadi"
```

### 4-topshiriq (2 ball)

Neyronni yetkazish ma’lumotida o‘qiting: kirish — `X_4` (km), javob — `y_4` (kechikdi). Model, xato funksiyasi va optimizator tayyor — **o‘qitish siklini** izohlar bo‘yicha yozing. 2000 epoxa.

Diqqat: qadam uzunligi `lr=0.3`. Katta qadamda (masalan 0.5) bu ma’lumotda o‘qitish «tebranib» qoladi va yaxshi natija bermaydi.

```python
import torch
import torch.nn as nn
import torch.optim as optim
torch.manual_seed(0)
model_4 = nn.Linear(1, 1)
loss_fn_4 = nn.BCEWithLogitsLoss()
opt_4 = torch.optim.SGD(model_4.parameters(), lr=0.3)
for _ in range (2000):
    opt_4.zero_grad()
    pred = model_4(X_4)
    loss_4 = loss_fn_4(pred, y_4)
    loss_4.backward()
    opt_4.step()

w4, b4 = model_4.weight.item(), model_4.bias.item()
print("xato =", round(loss_4.item(), 3), " chegara =", round(-b4 / w4, 2), "km")
```

```python
assert "model_4" in globals(), "model_4 topilmadi"
assert "loss_4" in globals(), "loss_4 topilmadi"
```

### 5-topshiriq (1 ball)

10 km uzoqlikdagi buyurtma kechikish ehtimolini `model_4` va `torch.sigmoid` bilan hisoblang va Python soni ko‘rinishida `p_5` ga saqlang.

Yordam: kirish — `torch.tensor([[10.0]])`.

```python
# Yechimingizni shu yerga yozing
p_5 = torch.sigmoid(model_4(torch.tensor([[10.0]]))).item()
print(round(p_5, 2))
```

```python
assert "p_5" in globals(), "p_5 topilmadi"
```

### 6-topshiriq (2 ball)

Raqamlar uchun tarmoq `tarmoq_6` ni quring: 64 kirish → **16** neyron → ReLU → 10 chiqish (Namunaning 6-qadamiga qarang, u yerda 32 neyron edi).

```python
torch.manual_seed(0)
tarmoq_6 = nn.Sequential(
    nn.Linear(64, 16),
    nn.ReLU(),
    nn.Linear(16,10)
)
print(tarmoq_6)
print("Vazn va siljishlar:", sum(p.numel() for p in tarmoq_6.parameters()))
```

```python
assert "tarmoq_6" in globals(), "tarmoq_6 topilmadi"
assert tuple(tarmoq_6(torch.zeros(1, 64)).shape) == (1, 10), "tarmoq 64 kirish olib, 10 ta son chiqarishi kerak"
```

Tarmoq tayyor — uni o‘qitamiz. Bu katakcha tayyor, faqat ishga tushiring.

```python
loss_fn_6 = nn.CrossEntropyLoss()
opt_6 = torch.optim.Adam(tarmoq_6.parameters(), lr=0.01)
for epoxa in range(200):
    opt_6.zero_grad()
    loss_6 = loss_fn_6(tarmoq_6(X_tr6), y_tr6)
    loss_6.backward()
    opt_6.step()
print("Oxirgi xato:", round(loss_6.item(), 3))
```

### 7-topshiriq (1 ball)

`tarmoq_6` ning test qismdagi aniqligini Python soni ko‘rinishida `aniqlik_7` ga saqlang.

Yordam: Namunaning 7-qadami: `argmax(dim=1)`, keyin haqiqiy javob bilan solishtirib `.float().mean().item()`.

```python
# Yechimingizni shu yerga yozing
with torch.no_grad():
    bashorat_7 = tarmoq_6(X_te6).argmax(dim=1)
aniqlik_7 = (bashorat_7 == y_te6).float().mean().item()
print(round(aniqlik_7, 3))
```

```python
assert "aniqlik_7" in globals(), "aniqlik_7 topilmadi"
```

### 8-topshiriq (1 ball)

Yashirin qatlamdagi neyronlar soni muhimmi? Pastdagi kod tarmoqni quradi, o‘qitadi va tekshiradi. **Faqat bitta sonni** o‘zgartiring: `neyronlar_8 = 16` o‘rniga `neyronlar_8 = 4` yozing va ishga tushiring. Aniqlik oshdimi yoki kamaydimi? `javob_8` ga yozing: `"oshdi"` yoki `"kamaydi"`.

```python
neyronlar_8 = 4
# Yechimingizni shu yerga yozing

torch.manual_seed(0)
tarmoq_8 = nn.Sequential(nn.Linear(64, neyronlar_8), nn.ReLU(), nn.Linear(neyronlar_8, 10))
opt_8 = torch.optim.Adam(tarmoq_8.parameters(), lr=0.01)
for epoxa in range(200):
    opt_8.zero_grad()
    nn.CrossEntropyLoss()(tarmoq_8(X_tr6), y_tr6).backward()
    opt_8.step()
aniqlik_8 = (tarmoq_8(X_te6).argmax(dim=1) == y_te6).float().mean().item()
print(neyronlar_8, "neyron: aniqlik", round(aniqlik_8, 3))
```

```python
# Javob:
# Yechimingizni shu yerga yozing
javob_8 = "kamaydi"
print(javob_8)
```

```python
assert "neyronlar_8" in globals(), "neyronlar_8 topilmadi"
assert "aniqlik_8" in globals(), "aniqlik_8 topilmadi"
assert "javob_8" in globals(), "javob_8 topilmadi"
```

## Yakun

1. PyTorch hosilalarni o‘zi hisoblaydi: `loss.backward()`. Biz faqat model va xato formulasini yozamiz.
2. O‘qitish sikli har doim bir xil 5 qator: tozalash → bashorat → xato → hosila → qadam.
3. `nn.Linear(1, 1)` — 7-darsdagi bitta neyron. Natija ham bir xil chiqdi: w = 1.36, b = −7.35.
4. Qadam uzunligi (`lr`) muhim: juda katta bo‘lsa, o‘qitish tebranadi.
5. Neyronlar juda kam bo‘lsa, tarmoq murakkab narsani (10 ta raqamni) o‘rgana olmaydi: 16 neyron — 0.97, 4 neyron — 0.6.

Daftarni saqlang va **Submit** tugmasini bosing.



---

# 17-agent — Agent.ipynb

**[Ishni topshirish](/jupyter/services/school/submit-page/l/22)**

# Agent: vositalar bilan ishlaydigan yordamchi

**Sun’iy intellekt texnologiyalari (SIT404) · Laboratoriya mashg‘uloti**

ChatGPT yoki Claude kabi yordamchilar endi faqat matn yozmaydi: ular **vositalardan** foydalanadi — kalkulyator, qidiruv, kalendar, dastur kodi. Savolni olib, qaysi vosita kerakligini **o‘zi hal qiladi**, uni ishlatadi va natija asosida javob beradi. Bunday dastur — **agent**.

Bugun o‘z agentimizni quramiz. Uning vositalari — o‘tgan darslarda qilganlarimiz: 11-darsdagi savol-javob qidiruvchisi, 7-darsdagi neyron, hamda kalkulyator va sana. Vositani tanlashni hozircha **qoidalar** bajaradi — haqiqiy agentlarda buni til modeli (LLM) qiladi.

Tartib: Asosiy tushunchalar → Namuna: kichik agent → 7 ta oddiy topshiriq. Jami **10 ball**. Katakchalarni yuqoridan pastga tartib bilan ishga tushiring. «Tekshiruv» katakchalarini o‘zgartirmang.

## Asosiy tushunchalar

| Tushuncha | Pythonda | Ma’nosi |
|---|---|---|
| Agent | `agent(savol)` | savolni olib, vosita tanlaydigan, uni ishlatib javob beradigan dastur |
| Vosita | oddiy funksiya | bitta ishni yaxshi bajaradi: hisoblaydi, qidiradi, sanani aytadi |
| Marshrutlash | `tanla(savol)` | qaysi vosita kerakligini hal qilish. Bizda — qoidalar, LLM agentlarda — modelning o‘zi |
| Jurnal | `print(...)` | agent har qadamda nima o‘ylagani va nima qilganini yozadi — uni tekshirish oson |
| Muntazam ifoda | `re.search(r"\d+", matn)` | matndan kerakli bo‘lakni topish: son, amal belgisi |
| Xavfsizlik | — | vosita faqat o‘z ishini qilsin: kalkulyator kodni bajarmasin |

### Agent sikli

```
Savol ──► Fikr: qaysi vosita? ──► Vosita ishlaydi ──► Natija ──► Javob
```

Misol:
```
Savol: 12 * 7 nechchi?
  Fikr: savolda arifmetik ifoda bor → vosita: kalkulyator
  Natija: 84
  Javob: 84
```

### Muntazam ifoda (regex) — 3 ta belgi yetadi

| Yozuv | Ma’nosi | Misol |
|---|---|---|
| `\d+` | bir yoki bir nechta raqam | «15 ta» → `15` |
| `\s*` | bo‘sh joy (bo‘lishi ham, bo‘lmasligi ham mumkin) | «12 *7», «12 * 7» |
| `( )` | qavs ichidagini alohida olib qo‘yish — `group(1)` | `(\d+)\s*soat` → «6 soat» dan `6` |

`re.search(qolip, matn)` — topsa natija qaytaradi, topmasa `None`.

```python
import re
from datetime import date
import numpy as np
import pandas as pd
```

## Namuna: ikki vositali kichik agent

**1-qadam. Vosita — oddiy funksiya.**

```python
def sana_vositasi():
    return date.today().isoformat()

print(sana_vositasi())
```

**2-qadam. Muntazam ifoda.** Matndan sonlarni olamiz.

```python
m = re.search(r"(\d+)\s*ta", "Do'konda 15 ta olma bor")
print(m.group(1))
print(re.findall(r"\d+", "5 va 7 ni qo'sh"))
print(re.search(r"\d+", "son yo'q"))
```

Topmasa — `None`. Shuning uchun natijani ishlatishdan oldin tekshiramiz.

**3-qadam. Qo‘shish vositasi.** Savoldagi ikki sonni qo‘shadi.

```python
def qoshish_vositasi(savol):
    sonlar = re.findall(r"\d+", savol)
    if len(sonlar) < 2:
        return None
    return int(sonlar[0]) + int(sonlar[1])

print(qoshish_vositasi("5 va 7 ni qo'sh"))
print(qoshish_vositasi("qo'sh"))
```

**4-qadam. Marshrutlash — qaysi vosita?** Qoidalar tartib bilan tekshiriladi: birinchi mos kelgani tanlanadi.

```python
def tanla_n(savol):
    s = savol.lower()
    if "qo'sh" in s:
        return "qoshish"
    if "sana" in s or "nechanchi" in s:
        return "sana"
    return "yoq"

print(tanla_n("5 va 7 ni qo'sh"), tanla_n("Bugun nechanchi sana?"), tanla_n("Ob-havo qanday?"))
```

**5-qadam. Agent sikli va jurnal.** Fikr → vosita → natija → javob.

```python
def agent_n(savol):
    print("Savol:", savol)
    vosita = tanla_n(savol)
    print("  Fikr: vosita —", vosita)
    if vosita == "qoshish":
        natija = qoshish_vositasi(savol)
        javob = "Yig'indi: " + str(natija)
    elif vosita == "sana":
        natija = sana_vositasi()
        javob = "Bugun " + natija
    else:
        natija = "mos vosita yo'q"
        javob = "Kechirasiz, buni bilmayman."
    print("  Natija:", natija)
    print("  Javob:", javob)


for savol in ["5 va 7 ni qo'sh", "Bugun nechanchi sana?", "Ob-havo qanday?"]:
    agent_n(savol)
```

**6-qadam. Nega kalkulyatorda `eval` ishlatilmaydi?** Python da `eval("12 * 7")` → 84 — qulay ko‘rinadi. Lekin `eval` **istalgan kodni** bajaradi. Agentga shunday «savol» kelsa:

```python
eval("__import__('os').remove('muhim_fayl.txt')")   # BUNI ISHGA TUSHIRMANG
```

u faylni o‘chirib yuboradi. Agentga kim, nima yozishini oldindan bilmaymiz. Shuning uchun kalkulyator faqat **son, amal, son** ni qabul qiladi (3-topshiriq), boshqa hamma narsaga `None`.

**7-qadam. Haqiqiy LLM agent qanday ishlaydi?** Modelga vositalar **tavsifi** beriladi:

```python
VOSITALAR = [
    {"nom": "kalkulyator", "tavsif": "Arifmetik ifodani hisoblaydi, masalan 12 * 7"},
    {"nom": "sana", "tavsif": "Bugungi sanani aytadi"},
    {"nom": "faq", "tavsif": "Python xatolari haqidagi savollarga javob qidiradi"},
    {"nom": "neyron", "tavsif": "Necha soat tayyorlanganiga qarab imtihondan o'tish ehtimolini aytadi"},
]
for t in VOSITALAR:
    print(t["nom"], "—", t["tavsif"])
```

Model savolni va shu tavsiflarni o‘qib, **o‘zi** javob qaytaradi, masalan: `{"vosita": "kalkulyator", "ifoda": "12 * 7"}`. Dastur shu vositani ishga tushiradi va natijani modelga qaytaradi, model esa yakuniy javobni yozadi. Bizda bu tanlovni **qoidalar** bajaradi — ular oddiy, tushunarli, lekin noaniq savolda adashadi. Buni 6-topshiriqda o‘z ko‘zingiz bilan ko‘rasiz.

## Topshiriqlar: talaba yordamchisi

Agentimizning 4 ta vositasi bo‘ladi: **kalkulyator**, **sana**, **neyron** (imtihondan o‘tish ehtimoli) va **faq** (Python xatolari). Avval quyidagi katakchani ishga tushiring: unda 11-darsdagi qidiruv bazasi va tayyor yordamchilar bor.

```python
import operator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

faq = pd.read_csv("data/xatolar_faq.csv")          # 11-darsdagi baza
v = TfidfVectorizer(token_pattern=r"[\w']+")
X = v.fit_transform(faq["savol"])

IFODA = r"(\d+(?:\.\d+)?)\s*([+\-*/])\s*(\d+(?:\.\d+)?)"   # son, amal, son
AMALLAR = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
W, B = 1.36, -7.35                                   # 7-darsda o'rgatilgan neyron vazni va siljishi

print(len(faq), "ta savol-javob,", len(AMALLAR), "ta amal")
```

### 1-topshiriq (1 ball)

`soat_top(savol)` funksiyasini yozing: savoldan **«soat» so‘zi oldidagi sonni** topib, `float` qaytarsin; topilmasa — `None`.

Qolip: `r"(\d+(?:\.\d+)?)\s*soat"` (`(?:\.\d+)?` — kasr qismi bo‘lishi mumkin).

Misol: `soat_top("Imtihonga 6 soat tayyorlandim")` → 6.0, `soat_top("4.5 soat o'qidim")` → 4.5, `soat_top("salom")` → None.

```python
def soat_top(savol):
    m = re.search(r"(\d+(?:\.\d+)?)\s*soat", savol)
    if m is None:
        return None
    return float(m.group(1))

print(soat_top("Imtihonga 6 soat tayyorlandim"), soat_top("4.5 soat o'qidim"), soat_top("salom"))
```

```python
assert "soat_top" in globals(), "soat_top topilmadi"
assert soat_top("Imtihonga 6 soat tayyorlandim") == 6.0 and soat_top("salom") is None, "misollar bilan solishtiring"
```

### 2-topshiriq (1 ball)

`neyron_vositasi(soat)` funksiyasini yozing: 7-darsdagi neyron — `sigmoid(W · soat + B)` ni qaytarsin. `W` va `B` tayyor.

Yordam: sigmoid(z) = `1 / (1 + np.exp(-z))`. Misol: `neyron_vositasi(6)` → 0.69…

```python
def neyron_vositasi(soat):
    return 1 / (1 + np.exp(-(W * soat + B)))

print(round(neyron_vositasi(6), 2), round(neyron_vositasi(3), 2))
```

```python
assert "neyron_vositasi" in globals(), "neyron_vositasi topilmadi"
assert abs(neyron_vositasi(6) - 0.6921) < 1e-3, "neyron_vositasi(6) taxminan 0.69 bo'lishi kerak"
```

### 3-topshiriq (2 ball)

**Xavfsiz** `kalkulyator(savol)` ni yozing — `eval` siz:
1. `re.search(IFODA, savol)` bilan ifodani toping; topilmasa — `None`;
2. `group(1)` va `group(3)` — sonlar (`float`), `group(2)` — amal belgisi;
3. nolga bo‘lish bo‘lsa — `None`;
4. aks holda `AMALLAR[amal](a, b)` natijasini qaytaring.

Misol: `kalkulyator("12 * 7 nechchi?")` → 84.0, `kalkulyator("salom")` → None.

```python
def kalkulyator(savol):
    m = re.search(IFODA, savol)
    if m is None:
        return None
    a = float(m.group(1))
    amal = m.group(2)
    b = float(m.group(3))
    if amal == "/" and b == 0:
        return None
    return AMALLAR[amal](a, b)

print(kalkulyator("12 * 7 nechchi?"), kalkulyator("100 / 4"), kalkulyator("salom"))
```

```python
assert "kalkulyator" in globals(), "kalkulyator topilmadi"
assert kalkulyator("12 * 7 nechchi?") == 84.0 and kalkulyator("salom") is None, "misollar bilan solishtiring"
```

### 4-topshiriq (2 ball)

`faq_vositasi(savol)` ni yozing: savolni `v` bilan vektorga aylantiring, `X` bilan kosinus o‘xshashlikni hisoblang. Eng katta o‘xshashlik **0.4 dan kichik** bo‘lsa — `None`, aks holda eng o‘xshash savolning javobi (`faq["javob"][...]`).

11-darsdagi `yordamchi` ning o‘zi — faqat «bilmayman» o‘rniga `None` qaytaradi.

```python
def faq_vositasi(savol):
    q = v.transform([savol])
    oxshashlik = cosine_similarity(q, X)[0]
    i = oxshashlik.argmax()
    if oxshashlik[i] < 0.4:
        return None
    return faq["javob"][i]

print(faq_vositasi("ZeroDivisionError qachon chiqadi?"))
print(faq_vositasi("Kecha qaysi jamoa yutdi?"))
```

```python
assert "faq_vositasi" in globals(), "faq_vositasi topilmadi"
assert faq_vositasi("ZeroDivisionError qachon chiqadi?") == faq["javob"][4] and faq_vositasi("Kecha qaysi jamoa yutdi?") is None, "misollar bilan solishtiring"
```

### 5-topshiriq (2 ball)

Agentning «miyasi» — `tanla(savol)` ni yozing. Qoidalar **shu tartibda** tekshiriladi, birinchi mos kelgani qaytariladi:
1. savolda arifmetik ifoda bor (`re.search(IFODA, savol)`) → `"kalkulyator"`;
2. savolda «sana» yoki «nechanchi» so‘zi bor → `"sana"`;
3. savolda soat soni bor (`soat_top(savol)` — `None` emas) **va** «imtihon» so‘zi bor → `"neyron"`;
4. `faq_vositasi(savol)` javob topdi (`None` emas) → `"faq"`;
5. aks holda → `"yoq"`.

So‘zlarni qidirishdan oldin savolni kichik harflarga o‘tkazing: `s = savol.lower()`.

```python
def tanla(savol):
    s = savol.lower()
    # 1. arifmetik ifoda bo'lsa — "kalkulyator"
    if re.search(IFODA, s):
        return "kalkulyator"
    # 2. "sana" yoki "nechanchi" bo'lsa — "sana"
    if "sana" in s or "nechanchi" in s:
        return "sana"
    # 3. soat soni va "imtihon" bo'lsa — "neyron"
    if soat_top(s) is not None and "imtihon" in s:
        return "neyron"
    # 4. faq_vositasi javob topsa — "faq"
    if faq_vositasi(savol) is not None:
        return "faq"
    # 5. aks holda — "yoq"
    return "yoq"


SAVOLLAR = [
    "12 * 7 nechchi?",
    "Bugun nechanchi sana?",
    "Imtihonga 6 soat tayyorlandim, o'tamanmi?",
    "Imtihonda 2 soat qoldi, IndentationError qanday tuzatiladi?",
    "ZeroDivisionError qachon chiqadi?",
    "Kecha qaysi jamoa yutdi?",
]
for savol in SAVOLLAR:
    print(tanla(savol), "<-", savol)
```

```python
assert "tanla" in globals(), "tanla topilmadi"
```

Agent tayyor! Bu katakcha sizning vositalaringiz va `tanla` bilan ishlaydi — faqat ishga tushiring.

```python
def agent(savol):
    print("Savol:", savol)
    vosita = tanla(savol)
    print("  Fikr: vosita —", vosita)
    if vosita == "kalkulyator":
        natija = kalkulyator(savol)
        javob = str(natija)
    elif vosita == "sana":
        natija = date.today().isoformat()
        javob = "Bugun " + natija
    elif vosita == "neyron":
        natija = round(neyron_vositasi(soat_top(savol)), 2)
        javob = "O'tish ehtimoli " + str(natija) + (" — o'tasiz" if natija >= 0.5 else " — ko'proq tayyorlaning")
    elif vosita == "faq":
        natija = "bazadan javob topildi"
        javob = faq_vositasi(savol)
    else:
        natija = "mos vosita yo'q"
        javob = "Kechirasiz, buni bilmayman."
    print("  Natija:", natija)
    print("  Javob:", javob)
    print()
    return vosita


for savol in SAVOLLAR:
    agent(savol)
```

### 6-topshiriq (1 ball)

Agent jurnalini o‘qing. `SAVOLLAR` dan bittasida agent **noto‘g‘ri vosita** tanladi: savol aslida boshqa narsa haqida edi. O‘sha savolning tartib raqamini (0 dan boshlab) `javob_6` ga yozing.

O‘ylab ko‘ring: qaysi qoida xato ishladi va nega?

```python
# Javob:
javob_6 = 3
```

```python
assert "javob_6" in globals(), "javob_6 topilmadi"
```

### 7-topshiriq (1 ball)

Qoidalar tartibini o‘zgartirib ko‘ramiz. Pastdagi `tanla_7` — sizning `tanla` ning nusxasi, faqat unda `faq_avval` sozlamasi bor: `True` bo‘lsa, FAQ qoidasi neyron qoidasidan **oldin** tekshiriladi. **Faqat bitta qiymatni** o‘zgartiring: `faq_avval = False` o‘rniga `True` yozing va ishga tushiring.

Savol: 6-topshiriqdagi savolni agent endi to‘g‘ri yo‘naltirdimi, neyron savoli esa buzilmadimi? `javob_7` ga yozing: `"ha"` yoki `"yoq"`.

```python
faq_avval = True
# Yechimingizni shu yerga yozing
...

def tanla_7(savol):
    s = savol.lower()
    if re.search(IFODA, s):
        return "kalkulyator"
    if "sana" in s or "nechanchi" in s:
        return "sana"
    if faq_avval and faq_vositasi(savol) is not None:
        return "faq"
    if soat_top(s) is not None and "imtihon" in s:
        return "neyron"
    if faq_vositasi(savol) is not None:
        return "faq"
    return "yoq"


for savol in SAVOLLAR:
    print(tanla_7(savol), "<-", savol)
```

```python
# Javob:
javob_7 = "ha"
```

```python
assert "faq_avval" in globals(), "faq_avval topilmadi"
assert "javob_7" in globals(), "javob_7 topilmadi"
```

## Yakun

1. Agent = vositalar + tanlash (marshrutlash) + sikl: fikr → vosita → natija → javob.
2. Vosita — oddiy funksiya. Bizning vositalar — o‘tgan darslarning o‘zi: qidiruv, neyron.
3. Vosita xavfsiz bo‘lishi kerak: kalkulyator `eval` siz, faqat son va amalni qabul qiladi.
4. Qoidalar oddiy va tushunarli, lekin noaniq savolda adashadi, tartibi ham muhim: bir tuzatish boshqa joyni buzishi mumkin.
5. Haqiqiy LLM agentlarda vositani **til modeli** tanlaydi: u vositalar tavsifini o‘qib, savol ma’nosiga qarab qaror qiladi. Qolgan hamma narsa — vositalar, sikl, jurnal — bugun yozganimizdek.

Daftarni saqlang va **Submit** tugmasini bosing.



---

# 19-embedding-rag — RAG.ipynb

**[Ishni topshirish](/jupyter/services/school/submit-page/l/24)**

# Embedding va RAG: hujjat bo‘yicha savol-javob prototipi

**Sun’iy intellekt texnologiyalari (SIT404) · Laboratoriya mashg‘uloti**

11-darsda savollar bazasidan javob qidirdik. Real hayotda esa bilim **hujjatlarda** yotadi: nizom, qo‘llanma, darslik. Bugun **RAG** tizimining prototipini quramiz: hujjatni bo‘laklarga bo‘lamiz, har bir bo‘lakni **vektorga** (embedding) aylantiramiz, savolga eng yaqin bo‘laklarni topamiz va ulardan javob tayyorlaymiz — **manbasi** bilan.

Hujjat — bizning kursimiz bo‘yicha qisqa qo‘llanma: o‘zingiz o‘tgan mavzular. Neyron model ishlatmaymiz — hammasi `scikit-learn` da, server uchun yengil.

Tartib: Asosiy tushunchalar → Namuna: Python qo‘llanmasi → 7 ta oddiy topshiriq. Jami **10 ball**. Katakchalarni yuqoridan pastga tartib bilan ishga tushiring. «Tekshiruv» katakchalarini o‘zgartirmang.

## Asosiy tushunchalar

| Tushuncha | Pythonda | Ma’nosi |
|---|---|---|
| Bo‘lak (chunk) | `bolaklar` ro‘yxati | uzun hujjat qismlarga bo‘linadi, qidiruv bo‘laklar ichida bo‘ladi |
| Embedding | vektor | matnni sonlar vektoriga aylantirish: ma’nosi yaqin matnlar — yaqin vektorlar |
| So‘z TF-IDF | `TfidfVectorizer(token_pattern=...)` | 11-dars: so‘zlar so‘zma-so‘z solishtiriladi |
| Harf n-grammalari | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))` | so‘z 3–5 harfli bo‘laklarga bo‘linadi — o‘zbek qo‘shimchalariga chidamli |
| Zich embedding (LSA) | `TruncatedSVD(n_components=10)` | minglab ustunni 10 ta songa siqish — matnning «mavzular» vektori |
| Vektor qidiruv | `cosine_similarity` | savolga eng yaqin bo‘laklarni topish |
| Top-k | `np.argsort(o)[::-1][:k]` | eng yaqin k ta bo‘lak — javob uchun **kontekst** |
| RAG | prompt | savol + topilgan bo‘laklar → til modeli shular asosida javob yozadi |
| Manba | `(Manba: 3-bo'lak)` | javob qayerdan olinganini ko‘rsatish — odam tekshira oladi |

### Qo‘lda: harf n-grammalari

11-darsda «daftarimni» va «daftarni» qidiruvchi uchun **har xil so‘z** edi. Ularni 3 harfli bo‘laklarga ajratamiz (`char_wb` so‘z chetiga bo‘sh joy qo‘shadi):

| So‘z | 3 harfli bo‘laklar |
|---|---|
| daftarni | ` da`, `daf`, `aft`, `fta`, `tar`, `arn`, `rni`, `ni ` |
| daftarimni | ` da`, `daf`, `aft`, `fta`, `tar`, `ari`, `rim`, `imn`, `mni`, `ni ` |

6 ta bo‘lak umumiy — endi bu ikki so‘z bir-biriga **o‘xshash**. Qo‘shimcha o‘zgarsa ham, so‘z o‘zagi saqlanadi.

### RAG sikli

```
Hujjat → bo'laklar → embedding        (bir marta, oldindan)
Savol → embedding → eng yaqin k ta bo'lak → prompt → til modeli → javob + manba
```

Til modelisiz bizning prototip eng yaqin bo‘lakni manbasi bilan qaytaradi va til modeli uchun tayyor **prompt** yasaydi.

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
```

## Namuna: Python qo‘llanmasi qadamma-qadam

**1-qadam. Hujjatni bo‘laklarga bo‘lish.** Bo‘laklar bo‘sh qator bilan ajratilgan.

```python
matn = open("data/python_qollanma.txt", encoding="utf-8").read()
bolaklar = [b.strip() for b in matn.split("\n\n") if b.strip()]
print(len(bolaklar), "ta bo'lak")
print("9-bo'lak:", bolaklar[9])
```

**2-qadam. Muammo: so‘z TF-IDF.** Savoldagi so‘zlar hujjatdagidan boshqa shaklda.

```python
v_soz = TfidfVectorizer(token_pattern=r"[\w']+")
X_soz = v_soz.fit_transform(bolaklar)
savol = "Fayllarni qanday o'qiymiz?"
o = cosine_similarity(v_soz.transform([savol]), X_soz)[0]
print("Eng yaqin:", o.argmax(), " o'xshashlik:", round(o.max(), 2))
```

O‘xshashlik 0 — hech narsa topilmadi. Hujjatda «faylni», «o‘qish», savolda — «fayllarni», «o‘qiymiz».

**3-qadam. Harf n-grammalari.** So‘z harf bo‘laklariga ajraladi.

```python
v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
X = v.fit_transform(bolaklar)
print("Ustunlar:", X.shape[1])
print(v.build_analyzer()("fayllarni")[:10])
```

**4-qadam. Harf n-grammalari bilan qidiruv.**

```python
o = cosine_similarity(v.transform([savol]), X)[0]
print("Eng yaqin:", o.argmax(), " o'xshashlik:", round(o.max(), 2))
print(bolaklar[o.argmax()])
```

To‘g‘ri bo‘lak topildi: «fayl», «o‘qi» bo‘laklari umumiy.

**5-qadam. Zich embedding — LSA.** 1755 ta ustun ko‘p va ularning deyarli hammasi 0. `TruncatedSVD` ularni **8 ta songa** siqadi: har bir son — hujjatdagi biror «mavzu». Bu neyron embedding modellari qiladigan ishning eng sodda ko‘rinishi.

```python
svd = TruncatedSVD(n_components=8, random_state=0)
E = normalize(svd.fit_transform(X))
print("Embedding o'lchami:", E.shape)
print("9-bo'lak vektori:", E[9].round(2))

for s in [savol, "Ertaga havo qanday bo'ladi?"]:
    q = normalize(svd.transform(v.transform([s])))
    o_lsa = (E @ q.T).ravel()
    o_harf = cosine_similarity(v.transform([s]), X)[0]
    print(s, "| LSA:", o_lsa.argmax(), round(o_lsa.max(), 2), "| harf:", o_harf.argmax(), round(o_harf.max(), 2))
```

LSA ham to‘g‘ri bo‘lakni topdi. Lekin diqqat: ob-havo haqidagi savolga ham o‘xshashlik **0.86**! Bizning hujjat kichik — atigi 10 bo‘lak, 8 ta «mavzu»: hamma narsa biror mavzuga o‘xshab qoladi va «bilmayman» deyish imkonsiz. Harf n-grammalarida esa bu savol — 0.19, ya’ni past.

Katta neyron embedding modellari millionlab matnda o‘qitilgan, shuning uchun ularda bu muammo kam. Bizning kichik prototipda esa **harf n-grammalari** yaxshiroq ishlaydi — RAG ni ular bilan quramiz.

**6-qadam. Top-3 va manba.**

```python
def qidir_n(savol, k=3):
    o = cosine_similarity(v.transform([savol]), X)[0]
    return [(int(i), round(float(o[i]), 2)) for i in np.argsort(o)[::-1][:k]]

for i, x in qidir_n("Funksiyani qanday chaqiramiz?"):
    print(i, x, "|", bolaklar[i][:70], "...")
```

**7-qadam. Til modeli uchun prompt.** RAG da topilgan bo‘laklar savol bilan birga til modeliga beriladi. Model **faqat shu matnlar asosida** javob yozadi — o‘zidan to‘qimaydi.

```python
def prompt_n(savol):
    qator = ["Quyidagi matnlar asosida savolga qisqa javob bering. Matnda javob bo'lmasa, \"bilmayman\" deng.", ""]
    for n, (i, x) in enumerate(qidir_n(savol), start=1):
        qator.append("[" + str(n) + "] " + bolaklar[i])
    qator += ["", "Savol: " + savol, "Javob:"]
    return "\n".join(qator)

print(prompt_n("return nima qiladi?"))
```

Bu promptni istalgan chat-yordamchiga (ChatGPT, Claude) qo‘yib ko‘ring: u matnlar asosida javob yozadi va qaysi bo‘lakdan olganini ayta oladi. RAG ning butun siri shu: **to‘g‘ri bo‘laklarni topish** va modelga «faqat shular asosida javob ber» deyish.

**8-qadam. Chegara.** Hujjatda javob bo‘lmasa, «bilmayman» deymiz.

```python
for s in ["Lug'atdan qiymat olish", "Ertaga havo qanday bo'ladi?"]:
    i, x = qidir_n(s, 1)[0]
    print(s, "->", bolaklar[i][:60] + "... (Manba: " + str(i + 1) + "-bo'lak)" if x >= 0.2 else "Kechirasiz, hujjatda bunga javob yo'q.")
```

## Topshiriqlar: kurs yordamchisi

Hujjat — `data/sit404_qollanma.txt`: SIT404 kursining qisqa qo‘llanmasi (model, MAE, KNN, daraxt, neyron, TF-IDF, BFS, PyTorch, agent…). Siz quradigan yordamchi o‘tgan mavzular bo‘yicha savollarga javob beradi.

### 1-topshiriq (1 ball)

`data/sit404_qollanma.txt` ni o‘qing va bo‘sh qator (`"\n\n"`) bo‘yicha bo‘laklarga bo‘ling. Bo‘sh bo‘laklarni tashlab, chetlaridagi bo‘sh joylarni olib tashlang (`.strip()`). Natija — `bolaklar` ro‘yxati.

```python
# 1-topshiriq: hujjatni o'qib, bo'laklarga bo'lamiz
matn = open("data/sit404_qollanma.txt", encoding="utf-8").read()
bolaklar = [b.strip() for b in matn.split("\n\n") if b.strip()]
print(len(bolaklar), "ta bo'lak")
```

```python
assert "bolaklar" in globals(), "bolaklar topilmadi"
```

### 2-topshiriq (1 ball)

Harf n-grammali `v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))` yarating va bo‘laklardan `X` matritsani tuzing (`fit_transform`).

```python
# 2-topshiriq: harf n-grammali TF-IDF
v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
X = v.fit_transform(bolaklar)
print(X.shape)
```

```python
assert "v" in globals(), "v topilmadi"
assert "X" in globals(), "X topilmadi"
assert X.shape[0] == 18, "X da 18 ta qator bo'lishi kerak: har bir bo'lak uchun bittadan"
```

### 3-topshiriq (2 ball)

`qidir(savol, k=3)` funksiyasini yozing: savolga eng yaqin `k` ta bo‘lakni **juftliklar ro‘yxati** ko‘rinishida qaytarsin: `[(bo'lak raqami, o'xshashlik), ...]`, eng yaqini birinchi.

Misol: `qidir("Yodlab olish nima?")[0][0]` → 4. Namunaning 6-qadamiga qarang.

```python
# 3-topshiriq: eng yaqin k ta bo'lak
def qidir(savol, k=3):
    o = cosine_similarity(v.transform([savol]), X)[0]
    return [(int(i), float(o[i])) for i in np.argsort(o)[::-1][:k]]

for i, x in qidir("Yodlab olish nima?"):
    print(i, round(x, 2), bolaklar[i][:60])
```

```python
assert "qidir" in globals(), "qidir topilmadi"
assert int(qidir("Yodlab olish nima?")[0][0]) == 4, "eng yaqin bo'lak 4 bo'lishi kerak"
```

### 4-topshiriq (1 ball)

Zich embeddinglar: `svd = TruncatedSVD(n_components=10, random_state=0)` yarating va `E = normalize(svd.fit_transform(X))` ni hisoblang. Har bir bo‘lak endi 10 ta son bilan ifodalanadi.

```python
# 4-topshiriq: zich embeddinglar (LSA)
svd = TruncatedSVD(n_components=10, random_state=0)
E = normalize(svd.fit_transform(X))
print(E.shape)
print(E[0].round(2))
```

```python
assert "svd" in globals(), "svd topilmadi"
assert "E" in globals(), "E topilmadi"
```

### 5-topshiriq (1 ball)

Qaysi embedding «bilmayman» deyishga yordam beradi? `lsa_eng_yaqin(savol)` funksiyasini yozing: savolni `svd` va `normalize` bilan embeddingga aylantirib, `E` dagi bo‘laklar bilan eng katta o‘xshashlikni qaytarsin (Namunaning 5-qadami: `(E @ q.T).ravel()`).

So‘ng kurs bilan bog‘liq bo‘lmagan savol uchun ikki usulni solishtiring:

```python
# 5-topshiriq: LSA bo'yicha eng katta o'xshashlik
def lsa_eng_yaqin(savol):
    q = normalize(svd.transform(v.transform([savol])))
    return float((E @ q.T).ravel().max())

begona = "Futbol natijalari"
print("LSA:", round(lsa_eng_yaqin(begona), 2))
print("Harf n-gram:", round(qidir(begona, 1)[0][1], 2))
```

```python
assert "lsa_eng_yaqin" in globals(), "lsa_eng_yaqin topilmadi"
```

LSA begona savolga ham yuqori o‘xshashlik beradi — chegara bilan «bilmayman» deb bo‘lmaydi. Shuning uchun yordamchini **harf n-grammalari** bilan quramiz.

### 6-topshiriq (2 ball)

`javob_ber(savol, chegara=0.2)` funksiyasini yozing (`qidir` dan foydalaning):
- eng yaqin bo‘lak o‘xshashligi `chegara` dan kichik bo‘lsa — `"Kechirasiz, hujjatda bunga javob yo'q."`;
- aks holda — bo‘lak matni, oxirida manba: `bo'lak + " (Manba: " + str(raqam + 1) + "-bo'lak)"`.

Misol: `javob_ber("PyTorch da hosilani kim hisoblaydi?")` → «PyTorch hosilalarni o‘zi hisoblaydi… (Manba: 17-bo'lak)».

```python
# 6-topshiriq: manbali javob yoki "bilmayman"
def javob_ber(savol, chegara=0.2):
    raqam, oxshashlik = qidir(savol, 1)[0]
    if oxshashlik < chegara:
        return "Kechirasiz, hujjatda bunga javob yo'q."
    return bolaklar[raqam] + " (Manba: " + str(raqam + 1) + "-bo'lak)"

print(javob_ber("PyTorch da hosilani kim hisoblaydi?"))
print(javob_ber("Futbol natijalari"))
```

```python
assert "javob_ber" in globals(), "javob_ber topilmadi"
assert javob_ber("PyTorch da hosilani kim hisoblaydi?").endswith("(Manba: 17-bo'lak)"), "manba 17-bo'lak bo'lishi kerak"
```

### 7-topshiriq (2 ball)

`prompt_yasa(savol)` funksiyasini yozing: til modeli uchun RAG prompti — qatorlar `"\n"` bilan ulangan:
1. `Quyidagi matnlar asosida savolga qisqa javob bering. Matnda javob bo'lmasa, "bilmayman" deng.`
2. bo‘sh qator;
3. `qidir(savol)` topgan 3 ta bo‘lak: `[1] bo'lak`, `[2] bo'lak`, `[3] bo'lak`;
4. bo‘sh qator;
5. `Savol: ` + savol;
6. `Javob:`

Namunaning 7-qadamidagi `prompt_n` ning o‘zi. Tayyor promptni chat-yordamchiga qo‘yib, javobini ko‘ring.

```python
# 7-topshiriq: RAG prompti
def prompt_yasa(savol):
    qatorlar = ["Quyidagi matnlar asosida savolga qisqa javob bering. Matnda javob bo'lmasa, \"bilmayman\" deng.", ""]
    for n, (i, _) in enumerate(qidir(savol), start=1):
        qatorlar.append("[" + str(n) + "] " + bolaklar[i])
    qatorlar += ["", "Savol: " + savol, "Javob:"]
    return "\n".join(qatorlar)

print(prompt_yasa("Gradient tushish nima?"))
```

```python
assert "prompt_yasa" in globals(), "prompt_yasa topilmadi"
```

## Yakun

1. RAG = qidiruv + til modeli. Hujjat bo‘laklarga bo‘linadi, savolga eng yaqin bo‘laklar topiladi va model **faqat shular asosida** javob yozadi.
2. Embedding — matnni vektorga aylantirish. Uch xilini sinadik: so‘z TF-IDF, harf n-grammalari, zich LSA.
3. O‘zbek tilida qo‘shimchalar ko‘p — harf n-grammalari ularga chidamli: «sigmoidaning», «daraxtning» ham topildi.
4. Kichik hujjatda zich LSA embeddingi hamma narsani o‘xshash qiladi — «bilmayman» ishlamaydi. Katta neyron embedding modellarida bu muammo kam, lekin ular ko‘p xotira talab qiladi.
5. Javobda **manba** ko‘rsatiladi: foydalanuvchi uni hujjatdan tekshira oladi. Yaxshi RAG tizimi doim shunday qiladi.

Daftarni saqlang va **Submit** tugmasini bosing.



---

# 20-yakuniy-loyiha — Yakuniy_loyiha.ipynb

**[Submit work](/jupyter/services/school/submit-page/l/26)**

# Yakuniy loyiha

Bitta kartani tanlaysiz va kichik sun'iy intellekt loyihasini oxirigacha qilasiz: **ma'lumot → model → tekshirish → ishlatish → model qayerda adashadi**.

**Vaqt:** 5 daqiqa — karta tanlash, 55 daqiqa — ish, keyin himoya.

**Baho — 10 ball:**

| Qism | Ball | Kim tekshiradi |
|---|---|---|
| 4 ta test: karta, metrika, `ishlat`, `xatolar` | 4 | nbgrader |
| «Model qayerda va nega adashadi?» | 2 | o'qituvchi |
| Xulosa: 3 gap | 1 | o'qituvchi |
| Himoya: `ishlat` jonli ishlaydi + 2 savol | 3 | o'qituvchi |

**Kartalar** (batafsil — qog'ozdagi kartada):

| № | Mavzu | Fayl | `ishlat` qanday chaqiriladi |
|---|---|---|---|
| 1 | Imtihon bali bashoratchisi | `imtihon.csv` | `ishlat(5, 80)` → son (ball) |
| 2 | Yetkazish kechikadimi? | `yetkazish.csv` | `ishlat(8)` → 0 yoki 1 |
| 3 | Ekspert tizim: kompyuter nosozligi | — | `ishlat({"ekran qora", ...})` → tavsiyalar ro'yxati |
| 4 | Kafe sharhlari: yaxshi yoki yomon | `kafe.csv` | `ishlat("Ovqat juda mazali")` → 0 yoki 1 |
| 5 | Python xatolari bo'yicha FAQ-bot | `xatolar_faq.csv` | `ishlat("NameError nima?")` → javob matni |
| 6 | Hujjat bo'yicha savol-javob (RAG) | `python_qollanma.txt` | `ishlat("Funksiya nima?")` → javob + manba |
| 7 | Labirint agenti | `labirint.txt` | `ishlat()` → agent yo'li (kataklar ro'yxati) |

Har bir qadamdagi **izoh ostiga** kod yozing. O'zgaruvchi nomlarini (`KARTA`, `metrika`, `ishlat`, `xatolar`) o'zgartirmang — testlar ularni qidiradi.

```python
import math, random
from collections import deque
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import os
print("data papkasidagi fayllar:", sorted(os.listdir("data")))
```

## 1-qadam. Karta

`KARTA` ga kartangiz raqamini yozing (1 dan 7 gacha butun son).

```python
# KARTA = ...
# Yechimingizni shu yerga yozing
...
```

```python
assert "KARTA" in globals(), "KARTA topilmadi"
assert isinstance(KARTA, int) and 1 <= KARTA <= 7, "KARTA 1 dan 7 gacha butun son bo'lishi kerak"
print("Karta:", KARTA)
```

## 2-qadam. Ma'lumot

Faylni o'qing va ekranga chiqarib ko'ring: nechta qator, qanday ustunlar bor.

| Karta | Nima qilinadi |
|---|---|
| 1, 4, 5 | `df = pd.read_csv("data/<fayl>.csv")` |
| 2 | `pd.read_csv("data/yetkazish.csv")`, keyin `df["kechikdi"] = (df["daqiqa"] > 30).astype(int)` |
| 3 | Fayl yo'q: `QOIDALAR` ro'yxatini o'zingiz yozasiz (kamida 8 ta qoida) |
| 6 | `open("data/python_qollanma.txt", encoding="utf-8").read().split("\n\n")` — bo'laklar |
| 7 | `open("data/labirint.txt", encoding="utf-8").read().split()` — labirint qatorlari |

```python
# Ma'lumotni yuklang va ko'rsating
# Yechimingizni shu yerga yozing
...
```

## 3-qadam. Model

| Karta | Model |
|---|---|
| 1 | `LinearRegression` va `DecisionTreeRegressor` — ikkalasini o'rgating |
| 2 | `LogisticRegression`, `DecisionTreeClassifier`, `KNeighborsClassifier` — uchalasini o'rgating |
| 3 | `xulosa_chiqar(faktlar)`: to'g'ri zanjir — yangi fakt chiqmay qolguncha qoidalarni qo'llash, izoh bilan |
| 4 | `CountVectorizer` (so'zlar qopi) + `LogisticRegression` |
| 5 | `TfidfVectorizer` + `cosine_similarity`: eng o'xshash savolni topish |
| 6 | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))` + `cosine_similarity` |
| 7 | `bfs` — eng qisqa yo'l, keyin Q-learning agentini o'rgating |

1, 2, 4-kartalarda avval `train_test_split` bilan test qismini ajrating.

```python
# Modelni yarating va o'rgating
# Yechimingizni shu yerga yozing
...
```

## 4-qadam. Tekshirish

Modelni **test qismida** (yoki o'z sinov misollaringizda) tekshiring. Ikkita o'zgaruvchi yarating:
* `metrika` — bitta son;
* `metrika_nomi` — u nima ekanini aytuvchi matn.

| Karta | `metrika` |
|---|---|
| 1 | MAE — o'rtacha xato (ball). Ikki modeldan yaxshisini tanlang |
| 2, 4 | aniqlik (`accuracy_score`). 2-kartada uch modeldan yaxshisini tanlang |
| 3, 5, 6 | o'z sinov misollaringizda to'g'ri javoblar ulushi (3-kartada kamida 5 ta, 5 va 6-kartada kamida 6 ta misol, ulardan 2 tasi mavzuga aloqasiz) |
| 7 | agent qadamlari soni minus BFS qadamlari soni (0 — eng yaxshi) |

```python
# metrika = ...
# metrika_nomi = "..."
# Yechimingizni shu yerga yozing
...
```

```python
import math, numbers
assert "metrika" in globals() and "metrika_nomi" in globals(), "metrika yoki metrika_nomi topilmadi"
assert isinstance(metrika, numbers.Real) and not isinstance(metrika, bool), "metrika son bo'lishi kerak"
assert math.isfinite(float(metrika)), "metrika chekli son bo'lishi kerak"
assert isinstance(metrika_nomi, str) and metrika_nomi.strip(), "metrika_nomi bo'sh bo'lmagan matn bo'lishi kerak"
print(metrika_nomi, "=", metrika)
```

## 5-qadam. `ishlat` funksiyasi

Modelingizni oddiy foydalanuvchi ishlata oladigan qilib funksiyaga o'rang. Qanday chaqirilishi va nima qaytarishi — 1-qadam ostidagi jadvalda. Himoyada o'qituvchi uni **o'zi bergan qiymat** bilan ishga tushiradi.

```python
# def ishlat(...):
#     ...
#     return ...
# Yechimingizni shu yerga yozing
...
```

```python
import contextlib, io, numbers, warnings
assert "ishlat" in globals() and callable(ishlat), "ishlat funksiyasi topilmadi"
_chaqir = {1: lambda f: f(5, 80), 2: lambda f: f(8), 3: lambda f: f([]), 4: lambda f: f("Ovqat juda mazali"),
           5: lambda f: f("NameError nima?"), 6: lambda f: f("Funksiya nima?"), 7: lambda f: f()}
_togri = {1: lambda r: isinstance(r, numbers.Real) and not isinstance(r, bool),
          2: lambda r: r in (0, 1), 3: lambda r: isinstance(r, list), 4: lambda r: r in (0, 1),
          5: lambda r: isinstance(r, str) and r.strip() != "", 6: lambda r: isinstance(r, str) and r.strip() != "",
          7: lambda r: isinstance(r, list) and len(r) >= 2}
_turi = {1: "son", 2: "0 yoki 1", 3: "ro'yxat", 4: "0 yoki 1", 5: "matn", 6: "matn", 7: "kamida 2 katakli ro'yxat"}
# sklearn ogohlantirishlari testni yiqitmasin
with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
    warnings.simplefilter("ignore")
    _r = _chaqir[KARTA](ishlat)
assert _r is not None, "ishlat hech narsa qaytarmadi: return yozilmagan"
assert _togri[KARTA](_r), "ishlat natijasi " + _turi[KARTA] + " bo'lishi kerak"
print("ishlat ishladi:", str(_r)[:80])
```

## 6-qadam. Model qayerda adashadi?

Model **xato qilgan** kamida 2 ta misolni toping va `xatolar` ro'yxatiga yig'ing.

* 1, 2, 4-kartalar: test qismida bashorat haqiqatdan farq qilgan qatorlar (1-kartada — xatosi eng katta 3 ta).
* 3, 5, 6-kartalar: tizim noto'g'ri javob bergan yoki javob topolmagan savollar/holatlar. O'zingiz qiyin misollar o'ylab toping.
* 7-karta: agent maqsadga yetolmaydigan boshlang'ich kataklar.

```python
# xatolar = [...]
# Yechimingizni shu yerga yozing
...
```

```python
assert "xatolar" in globals(), "xatolar topilmadi"
assert isinstance(xatolar, list) and len(xatolar) >= 2, "xatolar kamida 2 ta misoldan iborat ro'yxat bo'lishi kerak"
print(len(xatolar), "ta xato misol")
```

## 7-qadam. Tahlil

Quyidagi ikki katakka **o'z so'zlaringiz bilan** yozing. Raqamlar va misollar sizning natijalaringizdan olinsin.

**Model qayerda va nega adashadi?** (2 ball) Yuqoridagi xato misollardan 2 tasini ko'rsating va har biri uchun sababini yozing.

Javobingizni shu yerga yozing

**Xulosa: 3 gap** (1 ball). Qaysi model yaxshi chiqdi, metrika nimani anglatadi, nimani yaxshilash mumkin.

Javobingizni shu yerga yozing

**Himoya** (3 ball, o'qituvchi baholaydi)

* `ishlat` ni o'qituvchi aytgan qiymat bilan ishga tushirasiz va natijani tushuntirasiz — 1 ball.
* Kartadagi 2 ta savolga javob berasiz — 2 ball.

Himoyaga tayyor bo'lsangiz qo'l ko'taring. Keyin daftarni saqlang va **Submit** tugmasini bosing.

