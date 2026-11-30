
import os
import math
import re
from importlib import import_module
from collections import Counter

try:
    TfidfVectorizer = import_module("sklearn.feature_extraction.text").TfidfVectorizer
    cosine_similarity = import_module("sklearn.metrics.pairwise").cosine_similarity
except ImportError:
    class TfidfVectorizer:
        def __init__(self, analyzer="char_wb", ngram_range=(3, 5)):
            self.ngram_range = ngram_range

        def _ngramlar(self, matn):
            natija = Counter()
            for soz in re.findall(r"\S+", matn.lower()):
                soz = " " + soz + " "
                for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
                    natija.update(soz[i:i + n] for i in range(len(soz) - n + 1))
            return natija

        def fit_transform(self, matnlar):
            sanog = [self._ngramlar(matn) for matn in matnlar]
            self.idf = {}
            for soz in set().union(*(set(q) for q in sanog)):
                df = sum(soz in q for q in sanog)
                self.idf[soz] = math.log((1 + len(sanog)) / (1 + df)) + 1
            return self._vektorla(sanog)

        def transform(self, matnlar):
            return self._vektorla([self._ngramlar(matn) for matn in matnlar])

        def _vektorla(self, sanog):
            vektorlar = []
            for q in sanog:
                v = {soz: son * self.idf[soz] for soz, son in q.items() if soz in self.idf}
                uzunlik = math.sqrt(sum(son * son for son in v.values()))
                vektorlar.append({soz: son / uzunlik for soz, son in v.items()} if uzunlik else {})
            return vektorlar

    class _SimilarityRow(list):
        def argmax(self):
            return max(range(len(self)), key=self.__getitem__)

    def cosine_similarity(savollar, hujjatlar):
        qatorlar = []
        for savol in savollar:
            qatorlar.append(_SimilarityRow([
                sum(son * hujjat.get(soz, 0.0) for soz, son in savol.items())
                for hujjat in hujjatlar
            ]))
        return qatorlar


KARTA = 6


with open("data/python_qollanma.txt", encoding="utf-8") as fayl:
    bolaklar = [bolak.strip() for bolak in fayl.read().split("\n\n") if bolak.strip()]

print("Ma'lumot papkasidagi fayllar:", sorted(os.listdir("data")))
print("Qo'llanmadagi bo'laklar:", len(bolaklar))
for raqam, bolak in enumerate(bolaklar, start=1):
    print(f"{raqam}. {bolak[:100]}...")


vektorlagich = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
bolak_vektorlari = vektorlagich.fit_transform(bolaklar)

CHEGARA = 0.12


def eng_yaqin_bolak(savol):
    """Savolga eng yaqin qo'llanma bo'lagini va o'xshashlik balini qaytaradi."""
    savol_vektori = vektorlagich.transform([savol])
    oxshashliklar = cosine_similarity(savol_vektori, bolak_vektorlari)[0]
    indeks = int(oxshashliklar.argmax())
    ball = float(oxshashliklar[indeks])
    if ball < CHEGARA:
        return None, ball
    return indeks, ball


sinovlar = [
    ("Funksiya nima?", 6),
    ("Ro'yxat nima va element qanday olinadi?", 1),
    ("Lug'atda qiymatni qanday topaman?", 2),
    ("Python faylini qanday o'qish mumkin?", 9),
    ("Mars sayyorasidagi ob-havo qanday?", None),
    ("Futbol jamoasining navbatdagi o'yini qachon?", None),
]
sinov_natijalari = []
for savol, kutilgan_indeks in sinovlar:
    topilgan_indeks, oxshashlik = eng_yaqin_bolak(savol)
    sinov_natijalari.append({
        "savol": savol,
        "kutilgan": kutilgan_indeks,
        "topilgan": topilgan_indeks,
        "oxshashlik": oxshashlik,
        "togri": topilgan_indeks == kutilgan_indeks,
    })

metrika = sum(natija["togri"] for natija in sinov_natijalari) / len(sinov_natijalari)
metrika_nomi = "6 ta savoldagi to'g'ri javoblar ulushi (accuracy)"
print("Sinov natijalari:")
for natija in sinov_natijalari:
    bolak_raqami = natija["topilgan"]
    print(
        f"- {natija['savol']} | bo'lak: "
        f"{bolak_raqami + 1 if bolak_raqami is not None else 'topilmadi'} | "
        f"o'xshashlik: {natija['oxshashlik']:.3f} | to'g'ri: {natija['togri']}"
    )
print(metrika_nomi + " =", round(metrika, 3))


def ishlat(savol):
    indeks, oxshashlik = eng_yaqin_bolak(savol)
    if indeks is None:
        return f"Mos javob topilmadi (eng yuqori o'xshashlik: {oxshashlik:.3f})."
    return f"Javob: {bolaklar[indeks]}\nManba: python_qollanma.txt, {indeks + 1}-bo'lak"


xatolar = []
for natija in sinov_natijalari:
    if natija["kutilgan"] is None:
        topilgan = natija["topilgan"]
        if topilgan is None:
            sabab = (
                f"Qo'llanmada bu mavzu yo'q; javob topilmadi "
                f"(o'xshashlik {natija['oxshashlik']:.3f})."
            )
        else:
            sabab = (
                f"Qo'llanmada bu mavzu yo'q, ammo eng yaqin bo'lak "
                f"{topilgan + 1} aloqasiz javob beradi "
                f"(o'xshashlik {natija['oxshashlik']:.3f})."
            )
        xatolar.append({
            "savol": natija["savol"],
            "natija": ishlat(natija["savol"]),
            "sabab": sabab,
        })

print("Xato misollari:")
for xato in xatolar:
    print(f"- {xato['savol']} -> {xato['natija']} Sabab: {xato['sabab']}")


# 7-qadam. Tahlil hamda natijadan hisoblanadigan uch gaplik xulosa.
print("Model qayerda va nega adashadi?")
for xato in xatolar[:2]:
    print(f"- {xato['savol']}: {xato['sabab']}")

print("Xulosa:")
print(
    f"Belgilar TF-IDF va cosine similarity modelining sinov aniqligi "
    f"{metrika:.3f} bo'ldi ({sum(n['togri'] for n in sinov_natijalari)}/6). "
    f"Bu ko'rsatkich 6 savoldan qanchasida mos bo'lak topilganini, jumladan mavzudan tashqari savollarga javob bermaslikni ham o'lchaydi. "
    f"Qo'llanmani kengaytirish va CHEGARA qiymatini turli savollarda tekshirib sozlash natijani yaxshilashi mumkin."
)


if __name__ == "__main__":
    print("Karta:", KARTA)
    print("Himoya namunasi:\n" + ishlat("Funksiya nima?"))
