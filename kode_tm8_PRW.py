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
import itertools
import warnings
warnings.filterwarnings('ignore')

# %%
# Set seed untuk reproducibility
np.random.seed(42)

n = 100
t = np.arange(n)

# Komponen time series
trend = 0.5 * t
seasonal = 10 * np.sin(2 * np.pi * t / 12)
noise = np.random.normal(0, 2, n)

# Gabungkan semua komponen
y = trend + seasonal + noise

# Buat DataFrame
df = pd.DataFrame({
    'time': pd.date_range(start='2020-01-01', periods=n, freq='ME'),
    'value': y
})

print(df.head(10))
print(f"\nTotal data: {len(df)}")
print(f"Range nilai: {y.min():.2f} - {y.max():.2f}")

# %%
# Plot
plt.figure(figsize=(12, 5))
plt.plot(df['time'], df['value'], color='steelblue', linewidth=1.5)
plt.title('Simulasi Data Time Series (n=100)')
plt.xlabel('Waktu')
plt.ylabel('Nilai')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# %%
# ─── 2. FUNGSI PLOT ACF & PACF MANUAL ────────────────────────────
def plot_acf_pacf(series, title_prefix="Data", lags=30, diff=False):
    if diff:
        series = np.diff(series)
        title_prefix += " (First Difference)"

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    fig.suptitle(f'Eksplorasi Time Series — {title_prefix}', 
                 fontsize=14, fontweight='bold', y=1.01)

    # ── Plot 1: Time Series ──
    axes[0].plot(series, color='steelblue', linewidth=1.5)
    axes[0].axhline(np.mean(series), color='red', linestyle='--', 
                    linewidth=1, label=f'Mean = {np.mean(series):.2f}')
    axes[0].set_title('Time Series Plot')
    axes[0].set_xlabel('Periode')
    axes[0].set_ylabel('Nilai')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # ── Plot 2: ACF ──
    plot_acf(series, lags=lags, ax=axes[1], 
             color='steelblue', vlines_kwargs={'colors': 'steelblue'})
    axes[1].set_title('ACF (Autocorrelation Function)')
    axes[1].set_xlabel('Lag')
    axes[1].set_ylabel('Korelasi')
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(0, color='black', linewidth=0.8)

    # ── Plot 3: PACF ──
    plot_pacf(series, lags=lags, ax=axes[2], method='ywm',
              color='tomato', vlines_kwargs={'colors': 'tomato'})
    axes[2].set_title('PACF (Partial Autocorrelation Function)')
    axes[2].set_xlabel('Lag')
    axes[2].set_ylabel('Korelasi Parsial')
    axes[2].grid(True, alpha=0.3)
    axes[2].axhline(0, color='black', linewidth=0.8)

    plt.tight_layout()
    plt.show()

    # ── Ringkasan nilai ACF & PACF ──
    acf_vals  = acf(series,  nlags=10, fft=True)
    pacf_vals = pacf(series, nlags=10, method='ywm')
    ci        = 1.96 / np.sqrt(len(series))  # batas signifikansi 95%

    print(f"\n{'─'*50}")
    print(f"  Ringkasan ACF & PACF — {title_prefix}")
    print(f"  Batas Signifikansi (±{ci:.4f})")
    print(f"{'─'*50}")
    print(f"  {'Lag':<6} {'ACF':>10} {'Signifikan':>12}  {'PACF':>10} {'Signifikan':>12}")
    print(f"  {'─'*52}")
    for i in range(1, 11):
        acf_sig  = '✓' if abs(acf_vals[i])  > ci else '✗'
        pacf_sig = '✓' if abs(pacf_vals[i]) > ci else '✗'
        print(f"  {i:<6} {acf_vals[i]:>10.4f} {acf_sig:>12}  {pacf_vals[i]:>10.4f} {pacf_sig:>12}")
    print(f"{'─'*50}\n")

    return series

# ─── 3. FUNGSI INTERPRETASI ──────────────────────────────────────
def interpret_adf(p_value, alpha=0.05):
    if p_value < alpha:
        return f"p={p_value:.4f} < {alpha} → TOLAK H0 → Data STASIONER ✓"
    else:
        return f"p={p_value:.4f} ≥ {alpha} → GAGAL TOLAK H0 → Data TIDAK STASIONER ✗"

def interpret_kpss(p_value, alpha=0.05):
    if p_value < alpha:
        return f"p={p_value:.4f} < {alpha} → TOLAK H0 → Ada TREND DETERMINISTIK ✗"
    else:
        return f"p={p_value:.4f} ≥ {alpha} → GAGAL TOLAK H0 → STASIONER di sekitar trend ✓"

# ─── 4. FUNGSI UJI ADF & KPSS ────────────────────────────────────
def run_uji_stasioneritas(series, label="Data Asli"):
    print(f"\n{'='*55}")
    print(f"   UJI STASIONERITAS — {label}")
    print(f"{'='*55}")

    # ADF
    adf = adfuller(series, autolag='AIC')
    print(f"\n[ADF Test]")
    print(f"  H0             : Ada unit root (tidak stasioner)")
    print(f"  ADF Statistic  : {adf[0]:.4f}")
    print(f"  Hasil          : {interpret_adf(adf[1])}")
    print(f"  Critical Values:")
    for k, v in adf[4].items():
        print(f"    {k}: {v:.4f}")

    # KPSS
    kpss_res = kpss(series, regression='ct', nlags='auto')
    print(f"\n[KPSS Test]")
    print(f"  H0             : Stasioner di sekitar trend deterministik")
    print(f"  KPSS Statistic : {kpss_res[0]:.4f}")
    print(f"  Hasil          : {interpret_kpss(kpss_res[1])}")
    print(f"  Critical Values:")
    for k, v in kpss_res[3].items():
        print(f"    {k}: {v:.4f}")

    return adf[1], kpss_res[1]


# %%
# ─── 5. JALANKAN ANALISIS ─────────────────────────────────────────

# Plot ACF & PACF — Data Asli
print(">>> TAHAP 1: Eksplorasi Data Asli")
plot_acf_pacf(y, title_prefix="Data Asli", lags=30)

# Uji Stasioneritas — Data Asli
adf_p, kpss_p = run_uji_stasioneritas(y, label="Data Asli")

# Jika tidak stasioner → differencing
if adf_p >= 0.05 or kpss_p < 0.05:
    print(f"\n>>> TAHAP 2: Data tidak stasioner → Lakukan First Differencing")
    plot_acf_pacf(y, title_prefix="Data", lags=30, diff=True)
    run_uji_stasioneritas(np.diff(y), label="First Difference")
else:
    print(f"\n>>> Data sudah stasioner, differencing tidak diperlukan.")

# %%
# ─── 6. KESIMPULAN AKHIR ──────────────────────────────────────────
y_diff  = np.diff(y)
adf_d   = adfuller(y_diff, autolag='AIC')
kpss_d  = kpss(y_diff, regression='ct', nlags='auto')

print(f"\n{'='*55}")
print(f"              KESIMPULAN AKHIR")
print(f"{'='*55}")
print(f"\n  {'Data':<22} {'ADF':<18} {'KPSS'}")
print(f"  {'─'*58}")

def status_adf(p):  return "Stasioner ✓"         if p < 0.05  else "Tidak Stasioner ✗"
def status_kpss(p): return "Stasioner ✓"         if p >= 0.05 else "Trend Deterministik ✗"

print(f"  {'Asli':<22} {status_adf(adf_p):<18} {status_kpss(kpss_p)}")
print(f"  {'First Difference':<22} {status_adf(adf_d[1]):<18} {status_kpss(kpss_d[1])}")
print(f"\n{'='*55}\n")

# %% [markdown]
# # Fix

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
