# -*- coding: utf-8 -*-
"""
Veri Analizi dersi - Çok değişkenli regresyon ödevi (Serdar)

Model 1: Çoklu lineer regresyon
         Washington D.C. Capital Bikeshare sisteminde günlük toplam bisiklet kiralama sayısı (cnt)
Model 2: İkili lojistik regresyon
         Pima kökenli kadınlarda diyabet tanısı (Outcome)

Çalıştırmak için bu dosyanın bulunduğu klasörde:
    python serdar_regresyon_analizi.py
Grafikler ./sekiller, tablolar ./ciktilar klasörüne yazılır.
"""

import os
import sys
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, lilliefors, acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score, roc_curve)

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

KLASOR = os.path.dirname(os.path.abspath(__file__))
VERI = os.path.join(KLASOR, "data")
SEKIL = os.path.join(KLASOR, "sekiller")
CIKTI = os.path.join(KLASOR, "ciktilar")
os.makedirs(SEKIL, exist_ok=True)
os.makedirs(CIKTI, exist_ok=True)

TOHUM = 17
SONUC = {"lineer": {}, "lojistik": {}}

# grafiklerde klasik, serifli bir görünüm kullandım
plt.rcParams.update({"figure.dpi": 110, "font.family": "serif",
                     "font.serif": ["Georgia", "Cambria", "DejaVu Serif"],
                     "axes.grid": True, "grid.alpha": .25, "grid.linestyle": ":",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 10.5})
RENK1, RENK2, RENK3 = "#22313f", "#b5452f", "#8a9aa9"


def baslik(metin):
    print("\n" + "-" * 70 + f"\n{metin}\n" + "-" * 70)


def kaydet(ad):
    plt.tight_layout()
    plt.savefig(os.path.join(SEKIL, ad), bbox_inches="tight")
    plt.close()


def vif_tablosu(X):
    Xc = sm.add_constant(X.astype(float))
    satirlar = [(c, variance_inflation_factor(Xc.values, i))
                for i, c in enumerate(Xc.columns) if c != "const"]
    return pd.DataFrame(satirlar, columns=["degisken", "VIF"]).round(3)


def white_test(e, X):
    """White testi. Kukla değişkenlerin karesi kendisine eşit, birbirini dışlayan kuklaların
    çarpımı da sıfır olduğu için bu sütunları atıp yardımcı regresyonu kendim kurdum."""
    Xf = X.astype(float).reset_index(drop=True)
    terim = {c: Xf[c] for c in Xf.columns}
    sut = list(Xf.columns)
    for i, a in enumerate(sut):
        for b in sut[i:]:
            terim[a + "*" + b] = Xf[a] * Xf[b]
    Z = pd.DataFrame(terim)
    Z = Z.loc[:, Z.std() > 0].T.drop_duplicates().T
    yard = sm.OLS(np.asarray(e) ** 2, sm.add_constant(Z)).fit()
    lm = len(e) * yard.rsquared
    sd = int(np.linalg.matrix_rank(Z.values))
    return lm, float(stats.chi2.sf(lm, sd)), sd


def iqr_aykiri(seri):
    q1, q3 = seri.quantile([.25, .75])
    iqr = q3 - q1
    alt, ust = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((seri < alt) | (seri > ust)).sum()), round(alt, 3), round(ust, 3)


# =====================================================================
# BÖLÜM A - ÇOKLU LİNEER REGRESYON : GÜNLÜK BİSİKLET KİRALAMA
# =====================================================================
baslik("A1. Veriyi okuma ve ilk bakış")
bis = pd.read_csv(os.path.join(VERI, "bike_day.csv"), parse_dates=["dteday"])
print(bis.shape)
print(bis.head())
SONUC["lineer"]["ham_boyut"] = list(bis.shape)
SONUC["lineer"]["tarih_aralik"] = [str(bis.dteday.min().date()), str(bis.dteday.max().date())]

# Veride normalize edilmiş değişkenler var. Yorumlanabilir olsun diye gerçek birimlere çevirdim
# (UCI açıklamasına göre: temp/41, atemp/50, hum/100, windspeed/67 şeklinde ölçeklenmişler).
bis["sicaklik"] = bis.temp * 41            # °C
bis["his_sicaklik"] = bis.atemp * 50       # °C
bis["nem"] = bis.hum * 100                 # %
bis["ruzgar"] = bis.windspeed * 67         # km/sa

# casual + registered = cnt olduğu için bu iki sütun modele girerse hedefi birebir verir (sızıntı).
assert (bis.casual + bis.registered == bis.cnt).all()
SONUC["lineer"]["eksik_toplam"] = int(bis.isna().sum().sum())
SONUC["lineer"]["tekrar_tarih"] = int(bis.dteday.duplicated().sum())

# Nem %0 fiziksel olarak mümkün değil -> aslında kayıp ölçüm
sifir_nem = bis.loc[bis.nem == 0, "dteday"].dt.date.astype(str).tolist()
print("Nemi 0 görünen gün(ler):", sifir_nem)
SONUC["lineer"]["sifir_nem_gun"] = sifir_nem
bis.loc[bis.nem == 0, "nem"] = np.nan
# zaman serisi olduğu için ortalama yerine önceki ve sonraki günün arasını doğrusal enterpolasyonla doldurdum
bis["nem"] = bis.nem.interpolate(method="linear")
SONUC["lineer"]["nem_doldurulan"] = round(float(bis.loc[bis.dteday.dt.date.astype(str).isin(sifir_nem), "nem"].iloc[0]), 2)

ozet = bis[["cnt", "sicaklik", "his_sicaklik", "nem", "ruzgar"]].describe().T.round(2)
ozet.to_csv(os.path.join(CIKTI, "bisiklet_ozet.csv"))
print(ozet)
SONUC["lineer"]["ozet"] = ozet.reset_index().to_dict("records")
SONUC["lineer"]["hava_dagilim"] = bis.weathersit.value_counts().sort_index().to_dict()
SONUC["lineer"]["mevsim_ort"] = bis.groupby("season").cnt.mean().round(0).to_dict()
SONUC["lineer"]["hava_ort"] = bis.groupby("weathersit").cnt.mean().round(0).to_dict()
SONUC["lineer"]["yil_ort"] = bis.groupby("yr").cnt.mean().round(0).to_dict()
SONUC["lineer"]["calisma_ort"] = bis.groupby("workingday").cnt.mean().round(0).to_dict()

# aykırı değerler
aykiri = {}
for c in ["cnt", "sicaklik", "nem", "ruzgar"]:
    n, alt, ust = iqr_aykiri(bis[c])
    aykiri[c] = {"adet": n, "alt": alt, "ust": ust}
print("IQR aykırı:", aykiri)
SONUC["lineer"]["aykiri"] = aykiri
en_dusuk = bis.nsmallest(3, "cnt")[["dteday", "cnt", "weathersit"]]
SONUC["lineer"]["en_dusuk_gunler"] = [[str(d.date()), int(c), int(w)] for d, c, w in en_dusuk.values]
print(en_dusuk)

fig, ax = plt.subplots(2, 1, figsize=(11, 5.6), gridspec_kw={"height_ratios": [1.3, 1]})
ax[0].plot(bis.dteday, bis.cnt, color=RENK1, lw=.8)
ax[0].plot(bis.dteday, bis.cnt.rolling(30, center=True).mean(), color=RENK2, lw=2, label="30 günlük hareketli ort.")
d = bis.nsmallest(1, "cnt")
ax[0].annotate("29.10.2012 (Sandy kasırgası)", (d.dteday.iloc[0], d.cnt.iloc[0]), xytext=(-170, 10),
               textcoords="offset points", arrowprops={"arrowstyle": "->"}, fontsize=8)
ax[0].set_title("Günlük kiralama sayısı (2011-2012)"); ax[0].legend(fontsize=8)
ax[1].plot(bis.dteday, bis.sicaklik, color=RENK3, lw=.8)
ax[1].set_title("Günlük ortalama sıcaklık (°C)")
kaydet("A1_zaman_serisi.png")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.7))
for a, c, et in zip(ax, ["sicaklik", "nem", "ruzgar"], ["Sıcaklık (°C)", "Nem (%)", "Rüzgâr (km/sa)"]):
    for yil, r in [(0, RENK3), (1, RENK1)]:
        alt = bis[bis.yr == yil]
        a.scatter(alt[c], alt.cnt, s=9, alpha=.6, color=r, label=f"{2011 + yil}")
    lw = sm.nonparametric.lowess(bis.cnt, bis[c], frac=.5)
    a.plot(lw[:, 0], lw[:, 1], color=RENK2, lw=2)
    a.set_xlabel(et); a.set_ylabel("cnt"); a.set_title(f"cnt - {et}")
ax[0].legend(fontsize=8)
kaydet("A2_sacilim.png")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
etk = {"season": ["Kış", "İlkbahar", "Yaz", "Sonbahar"], "weathersit": ["Açık", "Bulutlu/sisli", "Hafif yağış"],
       "workingday": ["Tatil/hafta sonu", "İş günü"]}
for a, c in zip(ax, ["season", "weathersit", "workingday"]):
    gruplar = [bis.loc[bis[c] == k, "cnt"] for k in sorted(bis[c].unique())]
    a.boxplot(gruplar, labels=etk[c], patch_artist=True,
              boxprops={"facecolor": "#dfe4ea"}, medianprops={"color": RENK2})
    a.set_title(f"cnt - {c}")
kaydet("A3_kutu.png")

# --- Kodlama ---
# season ve weathersit sayı gibi görünse de kategoriktir -> One-Hot (referans: kış, açık hava)
# yr, holiday, workingday zaten 0/1 (label) kodlu
bis["mevsim"] = bis.season.map({1: "kis", 2: "ilkbahar", 3: "yaz", 4: "sonbahar"})
bis["hava"] = bis.weathersit.map({1: "acik", 2: "bulutlu", 3: "yagisli"})
kuk = pd.get_dummies(bis[["mevsim", "hava"]], dtype=int)
kuk = kuk.drop(columns=["mevsim_kis", "hava_acik"])
bis = pd.concat([bis, kuk], axis=1)
KUKLA = ["mevsim_ilkbahar", "mevsim_yaz", "mevsim_sonbahar", "hava_bulutlu", "hava_yagisli"]
y = bis.cnt

kor = bis[["cnt", "sicaklik", "his_sicaklik", "nem", "ruzgar", "mnth", "yr", "workingday"] + KUKLA].corr()
fig, ax = plt.subplots(figsize=(7.8, 6.3))
im = ax.imshow(kor, cmap="RdGy_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(kor))); ax.set_xticklabels(kor.columns, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(kor))); ax.set_yticklabels(kor.columns, fontsize=8)
for i in range(len(kor)):
    for j in range(len(kor)):
        ax.text(j, i, f"{kor.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.3,
                color="white" if abs(kor.iloc[i, j]) > .6 else "black")
ax.grid(False); plt.colorbar(im, fraction=.046); ax.set_title("Korelasyon matrisi")
kaydet("A4_korelasyon.png")
SONUC["lineer"]["kor_sicaklik_his"] = round(float(kor.loc["sicaklik", "his_sicaklik"]), 4)
SONUC["lineer"]["kor_cnt_sicaklik"] = round(float(kor.loc["cnt", "sicaklik"]), 4)


# ---------------------------------------------------------------------
def varsayim_testleri(model, X, etiket, yaz=True):
    """Lineer regresyonun 5 varsayımı için testler + tanı grafikleri"""
    r = model.resid
    sw = stats.shapiro(r)
    ks_d, ks_p = lilliefors(r, dist="norm")
    bp = het_breuschpagan(r, model.model.exog)
    wh = white_test(r, X)
    dw = durbin_watson(r)
    lb = acorr_ljungbox(r, lags=[7], return_df=True)
    vif = vif_tablosu(X)
    s = {"shapiro_W": round(sw.statistic, 4), "shapiro_p": float(sw.pvalue),
         "ks_D": round(ks_d, 4), "ks_p": float(ks_p),
         "carpiklik": round(float(stats.skew(r)), 3), "basiklik": round(float(stats.kurtosis(r)), 3),
         "bp_LM": round(bp[0], 3), "bp_p": float(bp[1]),
         "white_LM": round(float(wh[0]), 3), "white_p": float(wh[1]), "white_sd": wh[2],
         "durbin_watson": round(dw, 4), "rho1": round(float(np.corrcoef(r[1:], r[:-1])[0, 1]), 4),
         "ljungbox7_Q": round(float(lb.lb_stat.iloc[0]), 2), "ljungbox7_p": float(lb.lb_pvalue.iloc[0]),
         "vif": vif.set_index("degisken")["VIF"].to_dict()}
    if yaz:
        print(f"\n[{etiket}]")
        for k, v in s.items():
            if k != "vif":
                print(f"   {k:>13}: {v}")
        print(vif.to_string(index=False))

    fig, ax = plt.subplots(2, 2, figsize=(10, 7.2))
    ax[0, 0].scatter(model.fittedvalues, r, s=8, alpha=.55, color=RENK1)
    lw = sm.nonparametric.lowess(r, model.fittedvalues, frac=.4)
    ax[0, 0].plot(lw[:, 0], lw[:, 1], color=RENK2)
    ax[0, 0].axhline(0, color="gray", lw=.8)
    ax[0, 0].set_title("Artık - tahmin"); ax[0, 0].set_xlabel("Tahmin"); ax[0, 0].set_ylabel("Artık")
    sm.qqplot(r, line="s", ax=ax[0, 1], markersize=3, alpha=.6, color=RENK1)
    ax[0, 1].set_title("Normal Q-Q"); ax[0, 1].set_xlabel("Teorik kantiller"); ax[0, 1].set_ylabel("Örneklem kantilleri")
    std_r = model.get_influence().resid_studentized_internal
    ax[1, 0].scatter(model.fittedvalues, np.sqrt(np.abs(std_r)), s=8, alpha=.55, color=RENK1)
    ax[1, 0].set_title("Ölçek-konum: √|std. artık|"); ax[1, 0].set_xlabel("Tahmin")
    ax[1, 1].plot(bis.dteday, r, lw=.7, color=RENK1)
    ax[1, 1].axhline(0, color=RENK2, lw=.8)
    ax[1, 1].set_title(f"Zamana göre artıklar (DW = {dw:.2f})")
    ax[1, 1].tick_params(axis="x", labelsize=7, rotation=30)
    plt.suptitle(f"{etiket} tanı grafikleri", y=1.01, fontweight="bold")
    kaydet(f"A_tani_{etiket}.png")
    return s


baslik("A2. İlk model (M0): elimdeki tüm açıklayıcılar")
M0_DEG = ["yr", "holiday", "workingday", "mnth", "weekday", "sicaklik", "his_sicaklik", "nem", "ruzgar"] + KUKLA
X0 = bis[M0_DEG]
m0 = sm.OLS(y, sm.add_constant(X0)).fit()
print(m0.summary())
t0 = varsayim_testleri(m0, X0, "M0")
SONUC["lineer"]["M0_testler"] = t0
SONUC["lineer"]["M0_R2"] = round(m0.rsquared, 4)

# doğrusallık: bileşen + artık grafikleri (M0)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, c in zip(ax, ["sicaklik", "nem", "ruzgar"]):
    kismi = m0.resid + m0.params[c] * X0[c]
    a.scatter(X0[c], kismi, s=8, alpha=.5, color=RENK1)
    lw = sm.nonparametric.lowess(kismi, X0[c], frac=.5)
    a.plot(lw[:, 0], lw[:, 1], color=RENK2, lw=2, label="LOWESS")
    a.plot(np.sort(X0[c]), m0.params[c] * np.sort(X0[c]), "k--", lw=1, label="doğrusal")
    a.set_title(f"Bileşen+artık: {c}"); a.legend(fontsize=7)
kaydet("A5_dogrusallik_M0.png")

# ---------------------------------------------------------------------
baslik("A3. Düzeltilmiş model (M1)")
# 1) his_sicaklik ile sicaklik neredeyse aynı (r≈0.99) -> his_sicaklik çıkarıldı
# 2) mnth hem mevsimle örtüşüyor hem de 1..12 sayısı olarak doğrusal girmesi anlamsız -> çıkarıldı
# 3) weekday 0..6 sayısal girmiş, sıralı bir anlamı yok; iş günü etkisi workingday ile zaten var -> çıkarıldı
# 4) sıcaklıkta ters U ilişki -> ortalamadan merkezlenmiş sıcaklık ve karesi
ort_sic = bis.sicaklik.mean()
bis["sic_m"] = bis.sicaklik - ort_sic
bis["sic_m2"] = bis.sic_m ** 2
M1_DEG = ["yr", "holiday", "workingday", "sic_m", "sic_m2", "nem", "ruzgar"] + KUKLA
X1 = bis[M1_DEG]
m1 = sm.OLS(y, sm.add_constant(X1)).fit()
print(m1.summary())
t1 = varsayim_testleri(m1, X1, "M1")
SONUC["lineer"]["M1_testler"] = t1
SONUC["lineer"]["ort_sicaklik"] = round(ort_sic, 3)
# karesel terim merkezlenmeseydi VIF ne olurdu?
SONUC["lineer"]["vif_merkezsiz_kare"] = vif_tablosu(
    pd.DataFrame({"sicaklik": bis.sicaklik, "sicaklik2": bis.sicaklik ** 2})).set_index("degisken")["VIF"].to_dict()

# ---------------------------------------------------------------------
baslik("A4. Otokorelasyon ve değişen varyans için düzeltme (M2: AR(1) hatalı GLS)")
# Günlük veride bugünkü hata dünküne benziyor. Cochrane-Orcutt mantığıyla çalışan
# yinelemeli GLSAR ile hata terimi e_t = rho*e_(t-1) + u_t olarak modellendi.
X1c = sm.add_constant(X1)
glsar = sm.GLSAR(y, X1c, rho=1)
glsar_fit = glsar.iterative_fit(maxiter=50)
rho = float(glsar.rho[0])
# Dönüştürülmüş (whitened) veride hâlâ değişen varyans ve haftalık döngüden gelen biraz bağımlılık
# kalıyor; bu yüzden standart hataları HAC (7 gün gecikmeli) ile hesapladım.
yw = pd.Series(glsar.wendog, name="cnt")
Xw = pd.DataFrame(glsar.wexog, columns=X1c.columns)
m2 = sm.OLS(yw, Xw).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
m2_ols = sm.OLS(yw, Xw).fit()
u = m2_ols.resid
bp2 = het_breuschpagan(u, Xw)
s2 = {"rho": round(rho, 4), "durbin_watson": round(durbin_watson(u), 4),
      "ljungbox7_p": float(acorr_ljungbox(u, lags=[7], return_df=True).lb_pvalue.iloc[0]),
      "bp_LM": round(bp2[0], 3), "bp_p": float(bp2[1]),
      "shapiro_W": round(stats.shapiro(u).statistic, 4), "shapiro_p": float(stats.shapiro(u).pvalue)}
print(s2)
SONUC["lineer"]["M2_testler"] = s2

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for a, (seri, ad) in zip(ax, [(m1.resid.values, "M1 (OLS)"), (u, "M2 (AR(1)-GLS)")]):
    lags = range(1, 15)
    acf = [np.corrcoef(seri[k:], seri[:-k])[0, 1] for k in lags]
    a.bar(lags, acf, color=RENK1, width=.6)
    a.axhline(1.96 / np.sqrt(len(seri)), color=RENK2, ls="--", lw=.8)
    a.axhline(-1.96 / np.sqrt(len(seri)), color=RENK2, ls="--", lw=.8)
    a.set_title(f"Artık otokorelasyonu: {ad}"); a.set_xlabel("Gecikme (gün)"); a.set_ylim(-.3, .75)
kaydet("A6_acf.png")

katsayi = pd.DataFrame({"B_OLS": m1.params, "p_OLS": m1.pvalues, "B": m2.params, "SE_HAC": m2.bse,
                        "z": m2.tvalues, "p": m2.pvalues,
                        "alt": m2.conf_int()[0], "ust": m2.conf_int()[1]}).round(4)
katsayi.index = ["const"] + M1_DEG
katsayi.to_csv(os.path.join(CIKTI, "M2_katsayilar.csv"))
print(katsayi)
SONUC["lineer"]["M2_katsayilar"] = katsayi.reset_index().rename(columns={"index": "degisken"}).to_dict("records")
b1, b2 = katsayi.loc["sic_m", "B"], katsayi.loc["sic_m2", "B"]
SONUC["lineer"]["optimum_sicaklik"] = round(float(ort_sic - b1 / (2 * b2)), 2)

# ---------------------------------------------------------------------
baslik("A5. Performans")


def ozet_perf(gercek, tahmin, k):
    n = len(gercek)
    r2 = r2_score(gercek, tahmin)
    return {"R2": round(r2, 4), "adjR2": round(1 - (1 - r2) * (n - 1) / (n - k - 1), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(gercek, tahmin))), 1),
            "MAE": round(float(mean_absolute_error(gercek, tahmin)), 1)}


perf = {}
for ad, m, X in [("M0", m0, X0), ("M1", m1, X1)]:
    perf[ad] = ozet_perf(y, m.fittedvalues, X.shape[1])
    perf[ad].update({"F": round(float(m.fvalue), 2), "F_p": float(m.f_pvalue),
                     "df1": int(m.df_model), "df2": int(m.df_resid)})
# M2: tahmin orijinal ölçekte = X*b + rho*(dünkü gerçek hata)
b_m2 = m2.params.values
on_tah = X1c.values @ b_m2
hata = y.values - on_tah
tah_m2 = on_tah.copy()
tah_m2[1:] = on_tah[1:] + rho * hata[:-1]
perf["M2"] = ozet_perf(y.values[1:], tah_m2[1:], X1.shape[1] + 1)
perf["M2"].update({"F": round(float(m2.fvalue), 2), "F_p": float(m2.f_pvalue),
                   "df1": int(m2.df_model), "df2": int(m2.df_resid), "F_tur": "HAC Wald F"})

# Zaman sırasını bozmamak için kronolojik ayrım: ilk %80 eğitim, son %20 test
kes = int(len(bis) * .8)
SONUC["lineer"]["test_baslangic"] = str(bis.dteday.iloc[kes].date())
for ad, X in [("M0", X0), ("M1", X1)]:
    mt = sm.OLS(y.iloc[:kes], sm.add_constant(X.iloc[:kes])).fit()
    tah = mt.predict(sm.add_constant(X.iloc[kes:], has_constant="add"))
    tp = ozet_perf(y.iloc[kes:], tah, X.shape[1])
    perf[ad].update({"test_R2": tp["R2"], "test_RMSE": tp["RMSE"], "test_MAE": tp["MAE"]})
g_tr = sm.GLSAR(y.iloc[:kes], X1c.iloc[:kes], rho=1)
g_tr_fit = g_tr.iterative_fit(maxiter=50)
on_te = X1c.iloc[kes:].values @ g_tr_fit.params.values
on_prev = X1c.iloc[kes - 1:-1].values @ g_tr_fit.params.values
tah_te = on_te + g_tr.rho[0] * (y.iloc[kes - 1:-1].values - on_prev)
tp = ozet_perf(y.iloc[kes:].values, tah_te, X1.shape[1] + 1)
perf["M2"].update({"test_R2": tp["R2"], "test_RMSE": tp["RMSE"], "test_MAE": tp["MAE"]})
print(pd.DataFrame(perf))
SONUC["lineer"]["performans"] = perf

fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(bis.dteday, y, color=RENK3, lw=.9, label="gerçek")
ax.plot(bis.dteday[1:], tah_m2[1:], color=RENK1, lw=.9, label="M2 tahmini")
ax.axvline(bis.dteday.iloc[kes], color=RENK2, ls="--")
ax.text(bis.dteday.iloc[kes], y.max() * .97, "  test dönemi →", color=RENK2, fontsize=8)
ax.set_title("Gerçek ve tahmin edilen günlük kiralama"); ax.legend(fontsize=8)
kaydet("A7_gercek_tahmin.png")

# =====================================================================
# BÖLÜM B - İKİLİ LOJİSTİK REGRESYON : PIMA DİYABET
# =====================================================================
baslik("B1. Veri yükleme ve ön işleme (Pima Indians Diabetes)")
SUTUNLAR = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
pima = pd.read_csv(os.path.join(VERI, "diabetes.csv"), header=None, names=SUTUNLAR)
print(pima.head(), "\nBoyut:", pima.shape)
SONUC["lojistik"]["ham_boyut"] = list(pima.shape)
SONUC["lojistik"]["acik_eksik"] = int(pima.isna().sum().sum())
SONUC["lojistik"]["tekrar"] = int(pima.duplicated().sum())

# Biyolojik olarak 0 olamayacak ölçümlerde 0 = kayıp veri
SIFIR_KAYIP = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
gizli_eksik = {c: int((pima[c] == 0).sum()) for c in SIFIR_KAYIP}
print("Gizli eksik (0) sayıları:", gizli_eksik)
SONUC["lojistik"]["gizli_eksik"] = gizli_eksik
SONUC["lojistik"]["ozet_ham"] = pima.describe().T.round(2).reset_index().to_dict("records")
pima.describe().T.round(2).to_csv(os.path.join(CIKTI, "pima_ozet_ham.csv"))

pima[SIFIR_KAYIP] = pima[SIFIR_KAYIP].replace(0, np.nan)
# Karar: Insulin (%48.7 eksik) ve SkinThickness (%29.6 eksik) çok fazla kayıp içerdiği
# ve medyanla doldurmak dağılımı ciddi şekilde bozacağı için modelden çıkarılır.
# Glucose, BloodPressure, BMI'daki az sayıdaki (%0.7-%4.6) eksik değer medyan ile doldurulur.
pima = pima.drop(columns=["Insulin", "SkinThickness"])
for c in ["Glucose", "BloodPressure", "BMI"]:
    pima[c] = pima[c].fillna(pima[c].median())

aykiri_p = {c: iqr_aykiri(pima[c])[0] for c in pima.columns if c != "Outcome"}
print("IQR aykırı değer sayıları:", aykiri_p)
SONUC["lojistik"]["aykiri"] = aykiri_p
ozet_temiz = pima.groupby("Outcome").mean().T.round(2)
ozet_temiz.to_csv(os.path.join(CIKTI, "pima_grup_ortalamalari.csv"))
SONUC["lojistik"]["grup_ort"] = ozet_temiz.reset_index().to_dict("records")

# Bağımlı değişken yapısı ve sınıf dengesi
sinif = pima.Outcome.value_counts().sort_index()
assert set(pima.Outcome.unique()) == {0, 1}
SONUC["lojistik"]["sinif"] = {int(k): int(v) for k, v in sinif.items()}
SONUC["lojistik"]["pozitif_oran"] = round(float(sinif[1] / sinif.sum()), 4)
print("Sınıf dağılımı:", sinif.to_dict(), "Pozitif oran:", SONUC["lojistik"]["pozitif_oran"])

ACIK = ["Pregnancies", "Glucose", "BloodPressure", "BMI", "DiabetesPedigreeFunction", "Age"]
fig, ax = plt.subplots(2, 3, figsize=(12, 6))
for a, c in zip(ax.ravel(), ACIK):
    a.hist(pima.loc[pima.Outcome == 0, c], bins=25, alpha=.6, color=RENK1, label="0: diyabet yok")
    a.hist(pima.loc[pima.Outcome == 1, c], bins=25, alpha=.6, color=RENK2, label="1: diyabet")
    a.set_title(c)
ax[0, 0].legend(fontsize=7)
kaydet("B1_sinif_dagilimlari.png")

fig, ax = plt.subplots(figsize=(4, 3))
ax.bar(["0 (yok)", "1 (var)"], sinif.values, color=[RENK1, RENK2])
for i, v in enumerate(sinif.values):
    ax.text(i, v + 5, f"{v} (%{100 * v / sinif.sum():.1f})".replace(".", ","), ha="center")
ax.set_title("Outcome sınıf dağılımı")
kaydet("B2_sinif_dengesi.png")

# ---------------------------------------------------------------------
baslik("B2. Logit doğrusallığı - Box-Tidwell testi")
# Pregnancies 0 içerebildiği için ln() tanımlı olsun diye +1 kaydırılır.
bt = pima.copy()
bt["Pregnancies"] = bt["Pregnancies"] + 1
bt_terimler = []
for c in ACIK:
    bt[f"{c}_xln"] = bt[c] * np.log(bt[c])
    bt_terimler.append(f"{c}_xln")
bt_model = sm.Logit(bt.Outcome, sm.add_constant(bt[ACIK + bt_terimler])).fit(disp=0)
bt_tablo = pd.DataFrame({"katsayi": bt_model.params[bt_terimler],
                         "p": bt_model.pvalues[bt_terimler]}).round(4)
print(bt_tablo)
SONUC["lojistik"]["box_tidwell"] = bt_tablo.reset_index().rename(columns={"index": "terim"}).to_dict("records")

# Görsel kontrol: ondalık dilimlere göre ampirik logit
fig, ax = plt.subplots(2, 3, figsize=(12, 6))
for a, c in zip(ax.ravel(), ACIK):
    gr = pd.qcut(pima[c], 10, duplicates="drop")
    tab = pima.groupby(gr, observed=True).agg(x=(c, "mean"), p=("Outcome", "mean"))
    p = tab.p.clip(.01, .99)
    a.plot(tab.x, np.log(p / (1 - p)), "o-", color=RENK1)
    a.set_title(f"Ampirik logit - {c}"); a.set_ylabel("log-odds")
kaydet("B3_ampirik_logit.png")

# Karar kuralı: 6 ayrı test yapıldığı için Bonferroni düzeltmesi -> alfa = 0.05/6 = 0.0083
alfa_bt = .05 / len(ACIK)
ihlal = [t.replace("_xln", "") for t in bt_terimler if bt_model.pvalues[t] < alfa_bt]
print("Bonferroni alfa:", round(alfa_bt, 4), "| Logit doğrusallığını ihlal eden:", ihlal)
SONUC["lojistik"]["bt_alfa"] = round(alfa_bt, 4)
SONUC["lojistik"]["bt_ihlal"] = ihlal

# Düzeltme: Age'in logit ile ilişkisi tersine U biçimli (50+ yaşta risk düşüyor).
# Age sürekli değil, 4 yaş grubu olarak (21-29 referans) modele alınır.
pima["YasGrubu"] = pd.cut(pima.Age, [20, 29, 39, 49, 120], labels=["21-29", "30-39", "40-49", "50+"])
yas_dummy = pd.get_dummies(pima.YasGrubu, prefix="Yas", drop_first=True, dtype=int)
yas_dummy.columns = ["Yas_30_39", "Yas_40_49", "Yas_50plus"]
SONUC["lojistik"]["yas_grubu"] = {
    "n": pima.YasGrubu.value_counts().sort_index().astype(int).to_dict(),
    "oran": pima.groupby("YasGrubu", observed=True).Outcome.mean().round(3).to_dict()}
SUREKLI = [c for c in ACIK if c != "Age"]

bt2 = bt[SUREKLI + [f"{c}_xln" for c in SUREKLI]].join(yas_dummy)
bt2_model = sm.Logit(pima.Outcome, sm.add_constant(bt2)).fit(disp=0)
bt2_ter = [f"{c}_xln" for c in SUREKLI]
bt2_tablo = pd.DataFrame({"katsayi": bt2_model.params[bt2_ter], "p": bt2_model.pvalues[bt2_ter]}).round(4)
SONUC["lojistik"]["bt2_alfa"] = round(.05 / len(SUREKLI), 4)
print("Düzeltilmiş modelde Box-Tidwell:\n", bt2_tablo)
SONUC["lojistik"]["box_tidwell_2"] = bt2_tablo.reset_index().rename(columns={"index": "terim"}).to_dict("records")

# ---------------------------------------------------------------------
baslik("B3. Çoklu doğrusal bağlantı (VIF)")
Xp = pima[SUREKLI].join(yas_dummy)          # nihai bağımsız değişken seti
vif_p = vif_tablosu(Xp)
print(vif_p)
SONUC["lojistik"]["vif"] = vif_p.set_index("degisken")["VIF"].to_dict()

# ---------------------------------------------------------------------
baslik("B4. Lojistik model (tüm veri - çıkarım amaçlı)")
logit_tam = sm.Logit(pima.Outcome, sm.add_constant(Xp)).fit(disp=0)
print(logit_tam.summary())
SONUC["lojistik"]["pseudo_R2"] = round(logit_tam.prsquared, 4)
SONUC["lojistik"]["LLR_p"] = float(logit_tam.llr_pvalue)
SONUC["lojistik"]["LLR"] = round(float(logit_tam.llr), 3)
SONUC["lojistik"]["AIC"] = round(float(logit_tam.aic), 2)
logit_ilk = sm.Logit(pima.Outcome, sm.add_constant(pima[ACIK])).fit(disp=0)
SONUC["lojistik"]["AIC_ilk"] = round(float(logit_ilk.aic), 2)
SONUC["lojistik"]["pseudo_R2_ilk"] = round(logit_ilk.prsquared, 4)

# ---------------------------------------------------------------------
baslik("B5. Uç değer ve etkili gözlem analizi")
glm = sm.GLM(pima.Outcome, sm.add_constant(Xp), family=sm.families.Binomial()).fit()
etki = glm.get_influence()
cook = etki.cooks_distance[0]
std_artik = etki.resid_studentized             # standartlaştırılmış Pearson artıkları
kaldirac = etki.hat_matrix_diag
esik_cook = 4 / len(pima)
etkili = np.where(cook > esik_cook)[0]
buyuk_artik = np.where(np.abs(std_artik) > 3)[0]
print(f"Cook > 4/n ({esik_cook:.4f}) olan gözlem: {len(etkili)}  |  |std. artık|>3: {len(buyuk_artik)}")
print("En yüksek 5 Cook D:", np.sort(cook)[-5:].round(4))
SONUC["lojistik"]["cook_esik"] = round(esik_cook, 5)
SONUC["lojistik"]["cook_asan"] = int(len(etkili))
SONUC["lojistik"]["cook_max"] = round(float(cook.max()), 4)
SONUC["lojistik"]["cook_gt1"] = int((cook > 1).sum())
SONUC["lojistik"]["std_artik_gt3"] = int(len(buyuk_artik))
SONUC["lojistik"]["std_artik_gt2"] = int((np.abs(std_artik) > 2).sum())

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].stem(np.arange(len(cook)), cook, markerfmt=" ", basefmt=" ")
ax[0].axhline(esik_cook, c=RENK2, ls="--", label="4/n"); ax[0].legend()
ax[0].set_title("Cook's Distance"); ax[0].set_xlabel("Gözlem")
ax[1].scatter(np.arange(len(std_artik)), std_artik, s=6, color=RENK1, alpha=.6)
for h in (-3, 3):
    ax[1].axhline(h, c=RENK2, ls="--")
ax[1].set_title("Standartlaştırılmış Pearson artıkları")
ax[2].scatter(kaldirac, std_artik, s=6 + 400 * cook, color=RENK1, alpha=.5)
ax[2].set_xlabel("Kaldıraç (hat)"); ax[2].set_ylabel("Std. artık")
ax[2].set_title("Kaldıraç - artık (nokta boyu: Cook D)")
kaydet("B4_cook_artiklar.png")

# Duyarlılık analizi: (a) |std. artık|>3 olan gözlemler çıkarılınca, (b) Cook>4/n olanlar çıkarılınca
karsilastir = pd.DataFrame({"B_tum": logit_tam.params})
for ad, indeks in [("B_artik3_cikar", buyuk_artik), ("B_cook4n_cikar", etkili)]:
    tm = pima.drop(index=pima.index[indeks])
    karsilastir[ad] = sm.Logit(tm.Outcome, sm.add_constant(Xp.loc[tm.index])).fit(disp=0).params
print(karsilastir.round(4))
SONUC["lojistik"]["duyarlilik"] = karsilastir.round(4).reset_index().rename(columns={"index": "degisken"}).to_dict("records")

# ---------------------------------------------------------------------
baslik("B6. Katsayılar ve Odds Oranları")
ga = logit_tam.conf_int()
or_tab = pd.DataFrame({
    "B": logit_tam.params, "SE": logit_tam.bse, "z": logit_tam.tvalues, "p": logit_tam.pvalues,
    "OR": np.exp(logit_tam.params), "OR_alt": np.exp(ga[0]), "OR_ust": np.exp(ga[1])}).round(4)
# Klinik olarak daha anlamlı birimler için ölçekli OR (ör. glukozda +10 mg/dL)
olcek = {"Glucose": 10, "BloodPressure": 10, "BMI": 5, "DiabetesPedigreeFunction": .5, "Pregnancies": 1}
or_tab["olcek"] = [olcek.get(i, np.nan) for i in or_tab.index]
or_tab["OR_olcekli"] = np.exp(logit_tam.params * or_tab["olcek"]).round(4)
print(or_tab)
or_tab.to_csv(os.path.join(CIKTI, "lojistik_odds_oranlari.csv"))
SONUC["lojistik"]["katsayilar"] = or_tab.reset_index().rename(columns={"index": "degisken"}).to_dict("records")

# ---------------------------------------------------------------------
baslik("B7. Sınıflandırma performansı (%75 eğitim / %25 test, tabakalı)")
Xtr, Xte, ytr, yte = train_test_split(Xp, pima.Outcome, test_size=.25,
                                      stratify=pima.Outcome, random_state=TOHUM)
logit_egt = sm.Logit(ytr, sm.add_constant(Xtr)).fit(disp=0)
olasilik = logit_egt.predict(sm.add_constant(Xte))
tahmin = (olasilik >= .5).astype(int)
cm = confusion_matrix(yte, tahmin)
metrik = {"accuracy": accuracy_score(yte, tahmin), "precision": precision_score(yte, tahmin),
          "recall": recall_score(yte, tahmin), "f1": f1_score(yte, tahmin),
          "roc_auc": roc_auc_score(yte, olasilik)}
metrik = {k: round(float(v), 4) for k, v in metrik.items()}
egitim_auc = roc_auc_score(ytr, logit_egt.predict(sm.add_constant(Xtr)))
metrik["egitim_auc"] = round(float(egitim_auc), 4)
metrik["test_n"] = int(len(yte)); metrik["egitim_n"] = int(len(ytr))
print(cm, metrik)
SONUC["lojistik"]["cm"] = cm.tolist()
SONUC["lojistik"]["metrik"] = metrik

# Eşik değerin etkisi (bilgi amaçlı): 0.3, 0.4, 0.5
esik_tab = []
for e in (.3, .4, .5):
    t = (olasilik >= e).astype(int)
    esik_tab.append({"esik": e, "precision": round(precision_score(yte, t), 3),
                     "recall": round(recall_score(yte, t), 3), "f1": round(f1_score(yte, t), 3)})
SONUC["lojistik"]["esik_tablosu"] = esik_tab
print(pd.DataFrame(esik_tab))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].imshow(cm, cmap="Blues"); ax[0].grid(False)
for i in range(2):
    for j in range(2):
        ax[0].text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                   color="white" if cm[i, j] > cm.max() / 2 else "black")
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["Tahmin 0", "Tahmin 1"])
ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(["Gerçek 0", "Gerçek 1"])
ax[0].set_title("Karmaşıklık Matrisi (eşik=0.5)")
fpr, tpr, _ = roc_curve(yte, olasilik)
ax[1].plot(fpr, tpr, color=RENK1, lw=2, label=f"Lojistik (AUC={metrik['roc_auc']:.3f})")
ax[1].plot([0, 1], [0, 1], "--", c="gray", label="Rastgele")
ax[1].set_xlabel("Yanlış pozitif oranı (1-Özgüllük)"); ax[1].set_ylabel("Duyarlılık")
ax[1].set_title("ROC eğrisi"); ax[1].legend()
kaydet("B5_cm_roc.png")

with open(os.path.join(CIKTI, "sonuclar.json"), "w", encoding="utf-8") as f:
    json.dump(SONUC, f, ensure_ascii=False, indent=2, default=float)
baslik("Tamamlandı. Şekiller: ./sekiller  |  Tablolar: ./ciktilar")
