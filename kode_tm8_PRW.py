# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.2
#   kernelspec:
#     display_name: WEEK 8 (3.12.13)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # TM 8 PRW

# %% [markdown]
# ## Library

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf as acf_func
from statsmodels.stats.diagnostic import het_arch
from statsmodels.tsa.arima.model import ARIMA
from scipy import stats
import yfinance as yf
import itertools
import warnings
warnings.filterwarnings('ignore')

# %% [markdown]
# ## Data Generate

# %% [markdown]
# ### Generate Data

# %%
np.random.seed(42)
n = 100
t = np.arange(n)

trend    = 0.5 * t
seasonal = 10 * np.sin(2 * np.pi * t / 12)
noise    = np.random.normal(0, 2, n)
y        = trend + seasonal + noise

df = pd.DataFrame({
    'time' : pd.date_range(start='2026-01-01', periods=n, freq='ME'),
    'value': y
})

# %% [markdown]
# ### Plot Data

# %%
print("\n" + "─" * 65)
print("  STEP 1: PLOT TIME SERIES")
print("─" * 65)

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle('STEP 1 — Plot Time Series & Eksplorasi Awal', 
             fontsize=13, fontweight='bold')

# Plot utama
axes[0,0].plot(df['time'], y, color='steelblue', linewidth=1.5)
axes[0,0].axhline(np.mean(y), color='red', linestyle='--', linewidth=1,
                  label=f'Mean={np.mean(y):.2f}')
axes[0,0].set_title('Time Series Asli')
axes[0,0].set_ylabel('Nilai')
axes[0,0].legend(fontsize=8)
axes[0,0].grid(True, alpha=0.3)

# Rolling mean & std (deteksi nonstasioner)
roll_mean = pd.Series(y).rolling(window=12).mean()
roll_std  = pd.Series(y).rolling(window=12).std()
axes[0,1].plot(y, color='steelblue', linewidth=1, label='Data')
axes[0,1].plot(roll_mean, color='red', linewidth=1.5, label='Rolling Mean(12)')
axes[0,1].plot(roll_std, color='orange', linewidth=1.5, label='Rolling Std(12)')
axes[0,1].set_title('Rolling Mean & Std')
axes[0,1].legend(fontsize=8)
axes[0,1].grid(True, alpha=0.3)

# Histogram
axes[1,0].hist(y, bins=20, color='steelblue', edgecolor='white', alpha=0.8)
axes[1,0].set_title('Distribusi Data')
axes[1,0].set_xlabel('Nilai')
axes[1,0].set_ylabel('Frekuensi')
axes[1,0].grid(True, alpha=0.3)

# Box plot per kuartil (cek varians)
q1 = y[:25]; q2 = y[25:50]; q3 = y[50:75]; q4 = y[75:]
axes[1,1].boxplot([q1, q2, q3, q4], labels=['Q1','Q2','Q3','Q4'],
                  patch_artist=True,
                  boxprops=dict(facecolor='steelblue', alpha=0.6))
axes[1,1].set_title('Box Plot per Kuartil (Cek Varians)')
axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('step1_plot_timeseries.png', dpi=120, bbox_inches='tight')
plt.show()

# Statistik deskriptif
print(f"\n  Statistik Deskriptif:")
print(f"  {'Mean':<20}: {np.mean(y):.4f}")
print(f"  {'Std Dev':<20}: {np.std(y):.4f}")
print(f"  {'Min':<20}: {np.min(y):.4f}")
print(f"  {'Max':<20}: {np.max(y):.4f}")
print(f"  {'Coef. Variasi':<20}: {(np.std(y)/np.mean(y))*100:.2f}%")

cv = abs((np.std(y) / np.mean(y)) * 100)
need_boxcox = cv > 50
print(f"\n  → CV = {cv:.2f}% {'> 50% → Indikasi perlu Box-Cox' if need_boxcox else '≤ 50% → Varians relatif stabil'}")


# %% [markdown]
# ### Plot ACF dan PACF

# %%
print("\n" + "─" * 65)
print("  STEP 2: PLOT ACF & PACF")
print("─" * 65)

fig, axes = plt.subplots(2, 1, figsize=(12, 7))
fig.suptitle('STEP 2 — Plot ACF & PACF (Data Asli)', 
             fontsize=13, fontweight='bold')

plot_acf(y, lags=30, ax=axes[0], color='steelblue',
         vlines_kwargs={'colors':'steelblue'})
axes[0].set_title('ACF — Data Asli')
axes[0].grid(True, alpha=0.3)

plot_pacf(y, lags=30, ax=axes[1], method='ywm', color='tomato',
          vlines_kwargs={'colors':'tomato'})
axes[1].set_title('PACF — Data Asli')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('step2_acf_pacf_asli.png', dpi=120, bbox_inches='tight')
plt.show()

# Cek kecepatan penurunan ACF
acf_vals = acf_func(y, nlags=15, fft=True)
ci        = 1.96 / np.sqrt(n)
lag_sig   = sum(1 for v in acf_vals[1:] if abs(v) > ci)

print(f"\n  Hasil Pembacaan ACF:")
print(f"  Lag signifikan (dari 15 lag) : {lag_sig}")
if lag_sig >= 10:
    print(f"  → ACF turun SANGAT LAMBAT → Indikasi NONSTASIONER pada mean")
    nonstasioner_mean = True
else:
    print(f"  → ACF relatif cepat turun → Mean kemungkinan stasioner")
    nonstasioner_mean = False

# %% [markdown]
# ### Uji ADF

# %%
print("\n" + "─" * 65)
print("  STEP 3: UJI ADF (Unit Root Test)")
print("─" * 65)

adf_result = adfuller(y, autolag='AIC')
adf_p      = adf_result[1]

print(f"\n  Model  : ΔZ_t = α + βZ_(t-1) + Σγ_i ΔZ_(t-i) + ε_t")
print(f"  H0     : Data mengandung unit root (tidak stasioner)")
print(f"  H1     : Data tidak mengandung unit root (stasioner)")
print(f"\n  ADF Statistic  : {adf_result[0]:.4f}")
print(f"  p-value        : {adf_p:.4f}")
print(f"  Lag digunakan  : {adf_result[2]}")
print(f"  Obs digunakan  : {adf_result[3]}")
print(f"\n  Critical Values:")
for k, v in adf_result[4].items():
    tanda = '←' if adf_result[0] < v else '  '
    print(f"    {k}: {v:.4f} {tanda}")

if adf_p < 0.05:
    print(f"\n  Kesimpulan: p={adf_p:.4f} < 0.05 → TOLAK H0 → Data STASIONER ✓")
    ada_unitroot = False
else:
    print(f"\n  Kesimpulan: p={adf_p:.4f} ≥ 0.05 → GAGAL TOLAK H0 → Ada UNIT ROOT ✗")
    ada_unitroot = True

# %% [markdown]
# ### Transformasi Data

# %%
print("\n" + "─" * 65)
print("  STEP 4: TRANSFORMASI")
print("─" * 65)

y_transformed = y.copy()
d_order       = 0
transform_log = []

# 4a. Box-Cox jika varians tidak stabil
if need_boxcox and np.all(y > 0):
    fitted_lambda = stats.boxcox_normmax(y)
    if abs(fitted_lambda) < 0.1:
        y_transformed = np.log(y_transformed)
        transform_log.append(f"Log transform (λ≈0)")
    else:
        y_transformed, fitted_lambda = stats.boxcox(y_transformed)
        transform_log.append(f"Box-Cox (λ={fitted_lambda:.3f})")
    print(f"\n  ✓ Box-Cox diterapkan: {transform_log[-1]}")
else:
    print(f"\n  → Box-Cox tidak diperlukan (CV={cv:.1f}% atau data ada nilai ≤ 0)")

# 4b. Differencing jika ada unit root
y_work = y_transformed.copy()
if ada_unitroot or nonstasioner_mean:
    y_diff  = np.diff(y_work)
    d_order = 1
    transform_log.append("First Differencing (d=1)")
    print(f"  ✓ First Differencing diterapkan (d=1)")

    # Cek lagi setelah differencing
    adf_diff = adfuller(y_diff, autolag='AIC')
    print(f"\n  ADF setelah differencing:")
    print(f"  ADF Stat = {adf_diff[0]:.4f}, p-value = {adf_diff[1]:.4f}")
    if adf_diff[1] < 0.05:
        print(f"  → STASIONER setelah first difference ✓")
    else:
        y_diff2  = np.diff(y_diff)
        d_order  = 2
        transform_log.append("Second Differencing (d=2)")
        print(f"  → Belum stasioner, terapkan second differencing (d=2)")
    y_work = y_diff
else:
    print(f"  → Differencing tidak diperlukan")

# Plot hasil transformasi
fig, axes = plt.subplots(2, 1, figsize=(12, 7))
fig.suptitle('STEP 4 — Hasil Transformasi', fontsize=13, fontweight='bold')

axes[0].plot(y, color='steelblue', linewidth=1.5)
axes[0].set_title('Data Asli')
axes[0].set_ylabel('Nilai')
axes[0].grid(True, alpha=0.3)

axes[1].plot(y_work, color='tomato', linewidth=1.5)
axes[1].set_title(f'Setelah Transformasi: {" → ".join(transform_log) if transform_log else "Tidak ada transformasi"}')
axes[1].set_ylabel('Nilai')
axes[1].axhline(0, color='black', linestyle='--', linewidth=0.8)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('step4_transformasi.png', dpi=120, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### Cek Trend Deterministik KPSS Test

# %%
print("\n" + "─" * 65)
print("  STEP 5: CEK TREND DETERMINISTIK & INTERSEP (KPSS Test)")
print("─" * 65)

kpss_result = kpss(y_work, regression='ct', nlags='auto')
kpss_p      = kpss_result[1]
mean_work   = np.mean(y_work)

print(f"\n  Bentuk data : W_t = (1-B)^d * Z_t")
print(f"  H0          : Tidak ada trend deterministik")
print(f"  H1          : Ada trend deterministik")
print(f"\n  KPSS Statistic : {kpss_result[0]:.4f}")
print(f"  p-value        : {kpss_p:.4f}")
print(f"  Mean data      : {mean_work:.4f}")
print(f"\n  Critical Values:")
for k, v in kpss_result[3].items():
    print(f"    {k}: {v:.4f}")

if kpss_p < 0.05:
    print(f"\n  Kesimpulan: p={kpss_p:.4f} < 0.05 → TOLAK H0 → Ada TREND DETERMINISTIK")
    include_trend  = True
    include_intercept = True
else:
    print(f"\n  Kesimpulan: p={kpss_p:.4f} ≥ 0.05 → GAGAL TOLAK H0 → Stasioner sekitar trend")
    include_trend = False
    include_intercept = abs(mean_work) > ci

print(f"\n  Mean ≠ 0? : {'Ya → Sertakan intersep' if include_intercept else 'Tidak'}")
trend_param = 't' if include_trend else ('c' if include_intercept else 'n')
print(f"  Parameter trend ARIMA: '{trend_param}'")

# %% [markdown]
# ### Identifikasi Model

# %%
print("\n" + "─" * 65)
print("  STEP 6: IDENTIFIKASI MODEL (p, d, q)")
print("─" * 65)

# Plot ACF & PACF data terwork
fig, axes = plt.subplots(2, 1, figsize=(12, 7))
fig.suptitle(f'STEP 6 — ACF & PACF (Data Terwork, d={d_order})', 
             fontsize=13, fontweight='bold')

plot_acf(y_work, lags=20, ax=axes[0], color='steelblue',
         vlines_kwargs={'colors':'steelblue'})
axes[0].set_title(f'ACF — Data Setelah Transformasi')
axes[0].grid(True, alpha=0.3)

plot_pacf(y_work, lags=20, ax=axes[1], method='ywm', color='tomato',
          vlines_kwargs={'colors':'tomato'})
axes[1].set_title(f'PACF — Data Setelah Transformasi')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('step6_acf_pacf_work.png', dpi=120, bbox_inches='tight')
plt.show()

# Baca pola ACF & PACF
acf_w  = acf_func(y_work, nlags=10, fft=True)
pacf_w = pacf(y_work, nlags=10, method='ywm')

print(f"\n  Batas Signifikansi: ±{ci:.4f}")
print(f"\n  {'Lag':<6} {'ACF':>8} {'Sig':>5}  {'PACF':>8} {'Sig':>5}")
print(f"  {'─'*35}")
for i in range(1, 11):
    a_sig = '✓' if abs(acf_w[i])  > ci else '✗'
    p_sig = '✓' if abs(pacf_w[i]) > ci else '✗'
    print(f"  {i:<6} {acf_w[i]:>8.4f} {a_sig:>5}  {pacf_w[i]:>8.4f} {p_sig:>5}")

# Tentukan kandidat orde berdasarkan pola
acf_cutoff  = next((i for i in range(1,11) if abs(acf_w[i])  <= ci), None)
pacf_cutoff = next((i for i in range(1,11) if abs(pacf_w[i]) <= ci), None)
q_candidate = (acf_cutoff  - 1) if acf_cutoff  else 2
p_candidate = (pacf_cutoff - 1) if pacf_cutoff else 2

print(f"\n  ACF  cut off setelah lag: {q_candidate}")
print(f"  PACF cut off setelah lag: {p_candidate}")

# Grid search AIC/BIC
p_range = range(0, min(p_candidate+2, 4))
q_range = range(0, min(q_candidate+2, 4))

results = []
failed  = []

for p, q in itertools.product(p_range, q_range):
    # Skip model trivial (0,d,0)
    if p == 0 and q == 0:
        continue
    try:
        model = ARIMA(y, order=(p, d_order, q), trend=trend_param)
        fit   = model.fit(method_kwargs={"warn_convergence": False})

        # Validasi hasil fit (pastikan AIC/BIC bukan NaN/inf)
        if np.isfinite(fit.aic) and np.isfinite(fit.bic):
            results.append({
                'order': (p, d_order, q),
                'aic'  : fit.aic,
                'bic'  : fit.bic,
                'model': fit
            })
            print(f"  ARIMA({p},{d_order},{q}){'':6} {fit.aic:>10.2f} {fit.bic:>10.2f}")
        else:
            failed.append(f"ARIMA({p},{d_order},{q})")
            print(f"  ARIMA({p},{d_order},{q}){'':6} {'NaN/Inf':>10} {'NaN/Inf':>10}")
    except Exception as e:
        failed.append(f"ARIMA({p},{d_order},{q})")
        print(f"  ARIMA({p},{d_order},{q}){'':6} {'Error':>10} {'Error':>10}  ← {str(e)[:30]}")

# Fallback jika semua model gagal
if not results:
    print(f"\n  ⚠ Semua model gagal dengan trend='{trend_param}', coba trend='n'...")
    for p, q in itertools.product(p_range, q_range):
        if p == 0 and q == 0:
            continue
        try:
            model = ARIMA(y, order=(p, d_order, q), trend='n')
            fit   = model.fit(method_kwargs={"warn_convergence": False})
            if np.isfinite(fit.aic) and np.isfinite(fit.bic):
                results.append({
                    'order': (p, d_order, q),
                    'aic'  : fit.aic,
                    'bic'  : fit.bic,
                    'model': fit
                })
                print(f"  ARIMA({p},{d_order},{q}) trend='n'  {fit.aic:>10.2f} {fit.bic:>10.2f}")
        except:
            pass

# Fallback terakhir: ARIMA(1,d,1)
if not results:
    print(f"\n  ⚠ Fallback ke ARIMA(1,{d_order},1)...")
    for trend_fb in ['c', 'n', 't']:
        try:
            model = ARIMA(y, order=(1, d_order, 1), trend=trend_fb)
            fit   = model.fit()
            if np.isfinite(fit.aic):
                results.append({
                    'order': (1, d_order, 1),
                    'aic'  : fit.aic,
                    'bic'  : fit.bic,
                    'model': fit
                })
                print(f"  ARIMA(1,{d_order},1) trend='{trend_fb}'  AIC={fit.aic:.2f}")
                break
        except:
            continue

# Jika masih kosong, raise error informatif
if not results:
    raise RuntimeError(
        "Semua kombinasi ARIMA gagal difit. "
        "Periksa data: pastikan tidak ada NaN, inf, atau data terlalu pendek."
    )

# Pilih model terbaik
best_aic = min(results, key=lambda x: x['aic'])
best_bic = min(results, key=lambda x: x['bic'])

if failed:
    print(f"\n  ⚠ Model yang gagal difit: {', '.join(failed)}")

print(f"\n  ✓ Model terbaik (AIC terkecil) : ARIMA{best_aic['order']} | AIC={best_aic['aic']:.2f}")
print(f"  ✓ Model terbaik (BIC terkecil) : ARIMA{best_bic['order']} | BIC={best_bic['bic']:.2f}")

best_model = best_aic['model']
best_order = best_aic['order']
print(f"\n  → Model dipilih: ARIMA{best_order} (berdasarkan AIC terkecil)")


# %% [markdown]
# ### Uji ARCH (Heteroskedastisitas)

# %%
print("\n" + "─" * 65)
print("  STEP 7: UJI ARCH (Cek Heteroskedastisitas)")
print("─" * 65)

residuals = best_model.resid

# ARCH-LM Test
arch_lm = het_arch(residuals, nlags=5)
arch_stat, arch_p, f_stat, f_p = arch_lm

print(f"\n  Model terpilih : ARIMA{best_order}")
print(f"  H0             : Varians KONSTAN (tidak ada efek ARCH)")
print(f"  H1             : Varians TIDAK KONSTAN (ada efek ARCH)")
print(f"\n  LM Statistic   : {arch_stat:.4f}")
print(f"  p-value (LM)   : {arch_p:.4f}")
print(f"  F Statistic    : {f_stat:.4f}")
print(f"  p-value (F)    : {f_p:.4f}")

if arch_p < 0.05:
    print(f"\n  Kesimpulan: p={arch_p:.4f} < 0.05 → TOLAK H0 → Ada efek ARCH ✗")
    print(f"  → Pertimbangkan model GARCH untuk menangani heteroskedastisitas")
    ada_arch = True
else:
    print(f"\n  Kesimpulan: p={arch_p:.4f} ≥ 0.05 → GAGAL TOLAK H0 → Varians KONSTAN ✓")
    ada_arch = False

# Plot diagnostik residual
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle(f'STEP 7 — Diagnostik Residual ARIMA{best_order}',
             fontsize=13, fontweight='bold')

axes[0,0].plot(residuals, color='steelblue', linewidth=1)
axes[0,0].axhline(0, color='red', linestyle='--', linewidth=1)
axes[0,0].set_title('Residual')
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(residuals**2, color='tomato', linewidth=1)
axes[0,1].set_title('Residual² (Indikasi ARCH)')
axes[0,1].grid(True, alpha=0.3)

plot_acf(residuals, lags=20, ax=axes[1,0], color='steelblue',
         vlines_kwargs={'colors':'steelblue'})
axes[1,0].set_title('ACF Residual')
axes[1,0].grid(True, alpha=0.3)

axes[1,1].hist(residuals, bins=20, color='steelblue',
               edgecolor='white', alpha=0.8)
axes[1,1].set_title('Distribusi Residual')
axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('step7_diagnostik_residual.png', dpi=120, bbox_inches='tight')
plt.show()

# %%
print("\n" + "=" * 65)
print("              RINGKASAN SPESIFIKASI MODEL")
print("=" * 65)
print(f"""
  STEP 1 — Plot Time Series
           CV = {cv:.1f}% → {'Perlu Box-Cox' if need_boxcox else 'Varians stabil'}

  STEP 2 — ACF & PACF
           Lag signifikan = {lag_sig}/15 → {'Nonstasioner mean' if nonstasioner_mean else 'Stasioner mean'}

  STEP 3 — Uji ADF
           p-value = {adf_p:.4f} → {'Ada unit root ✗' if ada_unitroot else 'Stasioner ✓'}

  STEP 4 — Transformasi
           {" → ".join(transform_log) if transform_log else "Tidak ada transformasi"}
           Orde differencing d = {d_order}

  STEP 5 — KPSS (Trend Deterministik)
           p-value = {kpss_p:.4f} → {'Ada trend deterministik' if include_trend else 'Tidak ada trend deterministik'}
           Parameter: trend='{trend_param}'

  STEP 6 — Identifikasi Model
           Kandidat: p={p_candidate}, d={d_order}, q={q_candidate}
           ✓ Model terpilih : ARIMA{best_order}
           ✓ AIC            : {best_aic['aic']:.2f}
           ✓ BIC            : {best_aic['bic']:.2f}

  STEP 7 — Uji ARCH
           LM p-value = {arch_p:.4f} → {'Ada efek ARCH ✗ → Pertimbangkan GARCH' if ada_arch else 'Tidak ada efek ARCH ✓'}
""")
print("=" * 65)
print("  File tersimpan:")
print("  📊 step1_plot_timeseries.png")
print("  📊 step2_acf_pacf_asli.png")
print("  📊 step4_transformasi.png")
print("  📊 step6_acf_pacf_work.png")
print("  📊 step7_diagnostik_residual.png")
print("=" * 65)

# %% [markdown]
# ## Data Crude Oil Price (Futures)

# %% [markdown]
# ### Data

# %%
data = yf.download("CL=F", period="6mo", interval="1d")
n=100

# Ambil 100 data terakhir
data_100 = data.tail(n)

# Hilangkan multiindex
data_100.columns = data_100.columns.droplevel(1)

# Reset index
data_oil = data_100.reset_index()

display(data_oil.head())

# Data
x = data_oil['Date']
y = data_oil['Close']

# %% [markdown]
# ### Plot Data

# %%
print("\n" + "─" * 65)
print("  STEP 1: PLOT TIME SERIES")
print("─" * 65)

fig, ax = plt.subplots(figsize=(14, 6))

# Data
x = data_oil['Date']
y = data_oil['Close']

# Rolling mean & rolling std
window = 12
roll_mean = data_oil['Close'].rolling(window=window).mean()
roll_std = data_oil['Close'].rolling(window=window).std()

# Range/band ±2 std (corong)
upper_2 = roll_mean + 2*roll_std
lower_2 = roll_mean - 2*roll_std

# Plot Close Price
ax.plot(x, y, color='steelblue', linewidth=1.5, label='Close Price', zorder=3)

# Plot Rolling Mean
ax.plot(x, roll_mean, color='red', linewidth=2, label='Rolling Mean (12)', zorder=4)

# Plot band/corong ±2 std (lebih lebar)
ax.fill_between(x, lower_2, upper_2, alpha=0.15, color='gray', label='±2 Std')

ax.set_title('STEP 1 -> Plot Data', fontsize=13, fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Close Price')
ax.legend(fontsize=10, loc='upper left')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Statistik deskriptif
print(f"\n  Statistik Deskriptif:")
print(f"  {'Mean':<20}: {np.mean(y):.4f}")
print(f"  {'Std Dev':<20}: {np.std(y):.4f}")
print(f"  {'Min':<20}: {np.min(y):.4f}")
print(f"  {'Max':<20}: {np.max(y):.4f}")
print(f"  {'Coef. Variasi':<20}: {(np.std(y)/np.mean(y))*100:.2f}%")

cv = abs((np.std(y) / np.mean(y)) * 100)
need_boxcox = cv > 50
print(f"\n  → CV = {cv:.2f}% {'> 50% → Indikasi perlu Box-Cox' if need_boxcox else '≤ 50% → Varians relatif stabil'}")

# %% [markdown]
# ### Plot ACF dan PACF 1

# %%
print("\n" + "─" * 65)
print("  STEP 2: PLOT ACF & PACF AWAL (Data Asli)")
print("─" * 65)

fig, axes = plt.subplots(2, 1, figsize=(12, 7))
fig.suptitle('STEP 2 -> Plot ACF & PACF (Data Asli)', 
             fontsize=13, fontweight='bold')

plot_acf(y, lags=30, ax=axes[0], color='steelblue',
         vlines_kwargs={'colors':'steelblue'})
axes[0].set_title('ACF')
axes[0].grid(True, alpha=0.3)

plot_pacf(y, lags=30, ax=axes[1], method='ywm', color='tomato',
          vlines_kwargs={'colors':'tomato'})
axes[1].set_title('PACF')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Cek kecepatan penurunan ACF
acf_vals = acf_func(y, nlags=15, fft=True)
ci        = 1.96 / np.sqrt(n)
lag_sig   = sum(1 for v in acf_vals[1:] if abs(v) > ci)

print(f"\n  Hasil Pembacaan ACF:")
print(f"  Lag signifikan (dari 15 lag) : {lag_sig}")
if lag_sig >= 10:
    print(f"  → ACF turun SANGAT LAMBAT → Indikasi NONSTASIONER pada mean")
    nonstasioner_mean = True
else:
    print(f"  → ACF relatif cepat turun → Mean kemungkinan stasioner")
    nonstasioner_mean = False

# %% [markdown]
# ### Transformasi Box Cox

# %%
# 4a. Box-Cox Transform
transform_log = []
fitted_lambda = stats.boxcox_normmax(y)
y_transformed, fitted_lambda = stats.boxcox(y)
transform_log.append(f"Box-Cox (λ={fitted_lambda:.3f})")
print(f"\n  ✓ Box-Cox diterapkan: {transform_log[-1]}")

# Plot hasil transformasi

fig, axes = plt.subplots(2, 1, figsize=(12, 7))
fig.suptitle('STEP 3 -> Hasil Transformasi Box-Cox', fontsize=13, fontweight='bold')

axes[0].plot(data_oil['Date'], y, color='steelblue', linewidth=1.5)
axes[0].set_title('Data Asli')
axes[0].set_ylabel('Nilai')
axes[0].grid(True, alpha=0.3)

axes[1].plot(data_oil['Date'], y_transformed, color='tomato', linewidth=1.5)
axes[1].set_title(f'Setelah Transformasi: {" → ".join(transform_log)}')
axes[1].set_ylabel('Nilai Transformasi')
axes[1].axhline(y=np.mean(y_transformed), color='black', linestyle='--', linewidth=0.8)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Print info skala
print(f"\n  Info Skala Data:")
print(f"  Data Asli       → range: [{np.min(y):.2f}, {np.max(y):.2f}], mean: {np.mean(y):.2f}")
print(f"  Setelah Box-Cox → range: [{np.min(y_transformed):.4f}, {np.max(y_transformed):.4f}], mean: {np.mean(y_transformed):.4f}")
print(f"  Lambda          → {fitted_lambda:.4f}")

# %% [markdown]
# ### Uji ADF 1

# %%
print("\n" + "─" * 65)
print("  STEP 4: UJI ADF (Unit Root Test) pada Data Asli")
print("─" * 65)

adf_result = adfuller(y_transformed, autolag='AIC')
adf_p      = adf_result[1]

print(f"\n  Model  : ΔZ_t = α + βZ_(t-1) + Σγ_i ΔZ_(t-i) + ε_t")
print(f"  H0     : Data mengandung unit root (tidak stasioner)")
print(f"  H1     : Data tidak mengandung unit root (stasioner)")
print(f"\n  ADF Statistic  : {adf_result[0]:.4f}")
print(f"  p-value        : {adf_p:.4f}")
print(f"  Lag digunakan  : {adf_result[2]}")
print(f"  Obs digunakan  : {adf_result[3]}")
print(f"\n  Critical Values:")
for k, v in adf_result[4].items():
    tanda = '←' if adf_result[0] < v else '  '
    print(f"    {k}: {v:.4f} {tanda}")

if adf_p < 0.05:
    print(f"\n  Kesimpulan: p={adf_p:.4f} < 0.05 → TOLAK H0 → Data STASIONER ✓")
    ada_unitroot = False
else:
    print(f"\n  Kesimpulan: p={adf_p:.4f} ≥ 0.05 → GAGAL TOLAK H0 → Ada UNIT ROOT ✗")
    ada_unitroot = True

# %% [markdown]
# ### Differencing d=1

# %%
# Differencing
y_work = y_transformed.copy()
y_diff = np.diff(y_work)
d_order = 1
transform_log.append("First Differencing (d=1)")
print(f"First Differencing diterapkan (d=1)")

# Cek stasioneritas setelah differencing
adf_diff = adfuller(y_diff, autolag='AIC')
print(f"\n  ADF setelah differencing:")
print(f"  ADF Stat = {adf_diff[0]:.4f}, p-value = {adf_diff[1]:.4f}")
print(f"  → {'STASIONER' if adf_diff[1] < 0.05 else 'BELUM STASIONER'} setelah first difference")

# Plot setelah differencing
fig, ax = plt.subplots(figsize=(14, 6))

# Konversi ke pandas Series untuk rolling
y_diff_series = pd.Series(y_diff, index=data_oil['Date'].iloc[1:])  # skip tanggal pertama
roll_mean = y_diff_series.rolling(window=12).mean()
roll_std = y_diff_series.rolling(window=12).std()

# Range/band ±2 std (corong)
upper_2 = roll_mean + 2*roll_std
lower_2 = roll_mean - 2*roll_std

# Plot
ax.plot(y_diff_series.index, y_diff_series.values, color='steelblue', linewidth=1.5, label='Differenced (d=1)')
ax.plot(y_diff_series.index, roll_mean.values, color='red', linewidth=2, label='Rolling Mean (12)')
ax.fill_between(data_oil['Date'].iloc[1:], lower_2, upper_2, alpha=0.15, color='gray', label='±2 Std')
ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)

ax.set_title('STEP 5 -> Plot Data Hasil Transformasi Setelah Differencing', fontsize=13, fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Differenced Value')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ### KPSS Test

# %%
print("\n" + "─" * 65)
print("  STEP 6: CEK TREND DETERMINISTIK & INTERSEP (KPSS Test) pada Data Differencing")
print("─" * 65)

kpss_result = kpss(y_diff, regression='ct', nlags='auto')
kpss_p      = kpss_result[1]
mean_diff   = np.mean(y_diff)

print(f"\n  Bentuk data : y_diff (setelah differencing d=1)")
print(f"  H0          : Tidak ada trend deterministik")
print(f"  H1          : Ada trend deterministik")
print(f"\n  KPSS Statistic : {kpss_result[0]:.4f}")
print(f"  p-value        : {kpss_p:.4f}")
print(f"  Mean data      : {mean_diff:.4f}")
print(f"\n  Critical Values:")
for k, v in kpss_result[3].items():
    print(f"    {k}: {v:.4f}")

if kpss_p < 0.05:
    print(f"\n  Kesimpulan: p={kpss_p:.4f} < 0.05 → TOLAK H0 → Ada TREND DETERMINISTIK")
    include_trend = True
    include_intercept = True
else:
    print(f"\n  Kesimpulan: p={kpss_p:.4f} ≥ 0.05 → GAGAL TOLAK H0 → Stasioner sekitar trend")
    include_trend = False
    include_intercept = abs(mean_diff) > 0.01  # threshold kecil untuk data differenced

print(f"\n  Mean ≠ 0? : {'Ya → Sertakan intersep' if include_intercept else 'Tidak (≈ 0)'}")
trend_param = 't' if include_trend else ('c' if include_intercept else 'n')
print(f"  Parameter trend ARIMA: '{trend_param}'")

# %% [markdown]
# ### Plot ACF dan PACF 2

# %%
print("\n" + "─" * 65)
print("  STEP 7: PLOT ACF & PACF (Data Differencing)")
print("─" * 65)

fig, axes = plt.subplots(2, 1, figsize=(12, 7))
fig.suptitle('STEP 7 -> Plot ACF & PACF (Data Differencing)', fontsize=13, fontweight='bold')

plot_acf(y_diff, lags=30, ax=axes[0], color='steelblue',
         vlines_kwargs={'colors':'steelblue'})
axes[0].set_title('ACF')
axes[0].grid(True, alpha=0.3)

plot_pacf(y_diff, lags=30, ax=axes[1], method='ywm', color='tomato',
          vlines_kwargs={'colors':'tomato'})
axes[1].set_title('PACF')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Cek kecepatan penurunan ACF
acf_vals = acf_func(y_diff, nlags=15, fft=True)
ci        = 1.96 / np.sqrt(n)
lag_sig   = sum(1 for v in acf_vals[1:] if abs(v) > ci)

print(f"\n  Hasil Pembacaan ACF:")
print(f"  Lag signifikan (dari 15 lag) : {lag_sig}")
if lag_sig >= 10:
    print(f"  → ACF turun SANGAT LAMBAT → Indikasi NONSTASIONER pada mean")
    nonstasioner_mean = True
else:
    print(f"  → ACF relatif cepat turun → Mean kemungkinan stasioner")
    nonstasioner_mean = False

# %% [markdown]
# ### Uji ADF 2

# %%
print("\n" + "─" * 65)
print("  STEP 8: UJI ADF (Unit Root Test) pada Data Differencing")
print("─" * 65)

adf_result = adfuller(y_diff, autolag='AIC')
adf_p      = adf_result[1]

print(f"\n  Model  : ΔZ_t = α + βZ_(t-1) + Σγ_i ΔZ_(t-i) + ε_t")
print(f"  H0     : Data mengandung unit root (tidak stasioner)")
print(f"  H1     : Data tidak mengandung unit root (stasioner)")
print(f"\n  ADF Statistic  : {adf_result[0]:.4f}")
print(f"  p-value        : {adf_p:.4f}")
print(f"  Lag digunakan  : {adf_result[2]}")
print(f"  Obs digunakan  : {adf_result[3]}")
print(f"\n  Critical Values:")
for k, v in adf_result[4].items():
    tanda = '←' if adf_result[0] < v else '  '
    print(f"    {k}: {v:.4f} {tanda}")

if adf_p < 0.05:
    print(f"\n  Kesimpulan: p={adf_p:.4f} < 0.05 → TOLAK H0 → Data STASIONER ✓")
    ada_unitroot = False
else:
    print(f"\n  Kesimpulan: p={adf_p:.4f} ≥ 0.05 → GAGAL TOLAK H0 → Ada UNIT ROOT ✗")
    ada_unitroot = True

# %% [markdown]
# ### Identifikasi Model

# %%
print("\n" + "─" * 65)
print("  STEP 9: IDENTIFIKASI MODEL ARIMA (p, d=1, q)")
print("─" * 65)

# Grid search AIC untuk kombinasi p dan q
p_range = range(0, 4)  # p = 0,1,2,3
q_range = range(0, 4)  # q = 0,1,2,3
d_order = 1

results = []
print(f"  Bentuk Data: Data Tranformasi Box-Cox (Belum Differencing)")
print(f"\n  Mencoba kombinasi p={list(p_range)}, q={list(q_range)}...")
print(f"\n  {'Model':<20} {'AIC':>10} {'BIC':>10}")
print(f"  {'─'*40}")

for p, q in itertools.product(p_range, q_range):
    if p == 0 and q == 0:
        continue
    
    try:
        model = ARIMA(y_transformed, order=(p, d_order, q))
        fit = model.fit()
        
        if np.isfinite(fit.aic) and np.isfinite(fit.bic):
            results.append({
                'order': (p, d_order, q),
                'aic': fit.aic,
                'bic': fit.bic,
                'model': fit
            })
            print(f"  ARIMA({p},{d_order},{q}){'':10} {fit.aic:>10.2f} {fit.bic:>10.2f}")
        else:
            print(f"  ARIMA({p},{d_order},{q}){'':10} {'GAGAL':>10}")
    except:
        print(f"  ARIMA({p},{d_order},{q}){'':10} {'ERROR':>10}")

# Pilih model terbaik
if results:
    best_aic = min(results, key=lambda x: x['aic'])
    best_bic = min(results, key=lambda x: x['bic'])
    
    print(f"\n  Model terbaik (AIC): ARIMA{best_aic['order']} | AIC={best_aic['aic']:.2f}")
    print(f"  Model terbaik (BIC): ARIMA{best_bic['order']} | BIC={best_bic['bic']:.2f}")
    
    best_model = best_aic['model']
    best_order = best_aic['order']
    print(f"\n  -> Model dipilih: ARIMA{best_order}")
else:
    print(f"\n  Tidak ada model yang berhasil!")

# %% [markdown]
# ### Uji ARCH

# %%
print("\n" + "─" * 65)
print("  STEP 10: UJI ARCH (Cek Heteroskedastisitas)")
print("─" * 65)

residuals = best_model.resid

# ARCH-LM Test
arch_lm = het_arch(residuals, nlags=5)
arch_stat, arch_p, f_stat, f_p = arch_lm

print(f"\n  Model terpilih : ARIMA{best_order}")
print(f"  H0             : Varians KONSTAN (tidak ada efek ARCH)")
print(f"  H1             : Varians TIDAK KONSTAN (ada efek ARCH)")
print(f"\n  LM Statistic   : {arch_stat:.4f}")
print(f"  p-value (LM)   : {arch_p:.4f}")
print(f"  F Statistic    : {f_stat:.4f}")
print(f"  p-value (F)    : {f_p:.4f}")

if arch_p < 0.05:
    print(f"\n  Kesimpulan: p={arch_p:.4f} < 0.05 → TOLAK H0 → Ada efek ARCH ✗")
    print(f"  → Pertimbangkan model GARCH untuk menangani heteroskedastisitas")
    ada_arch = True
else:
    print(f"\n  Kesimpulan: p={arch_p:.4f} ≥ 0.05 → GAGAL TOLAK H0 → Varians KONSTAN ✓")
    ada_arch = False

# Plot diagnostik residual
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle(f'STEP 7 — Diagnostik Residual ARIMA{best_order}',
             fontsize=13, fontweight='bold')

axes[0,0].plot(residuals, color='steelblue', linewidth=1)
axes[0,0].axhline(0, color='red', linestyle='--', linewidth=1)
axes[0,0].set_title('Residual')
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(residuals**2, color='tomato', linewidth=1)
axes[0,1].set_title('Residual² (Indikasi ARCH)')
axes[0,1].grid(True, alpha=0.3)

plot_acf(residuals, lags=20, ax=axes[1,0], color='steelblue',
         vlines_kwargs={'colors':'steelblue'})
axes[1,0].set_title('ACF Residual')
axes[1,0].grid(True, alpha=0.3)

axes[1,1].hist(residuals, bins=20, color='steelblue',
               edgecolor='white', alpha=0.8)
axes[1,1].set_title('Distribusi Residual')
axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
#
