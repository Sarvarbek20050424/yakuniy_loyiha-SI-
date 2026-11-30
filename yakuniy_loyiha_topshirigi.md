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