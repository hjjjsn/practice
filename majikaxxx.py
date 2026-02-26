"""
TDGL Type-I (κ=0.6) — Moving Particles (Ferromagnetic)
Particles (White dots) flow towards high B-field regions (Red).
Dynamics: Force Drift + Brownian Motion (Noise).
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.ndimage import gaussian_filter
import time # バッチモードの時間計測用

# ===============================
# Parameters
# ===============================
N = 256
DX = 0.25
u = 1.0
DT = 0.01
MICRO_STEPS = 1

kappa = 0.6 
sigma_A = 0.1    
gamma_J = 50.0   

USE_SELF_CONSISTENT_A = True

# ★粒子設定
USE_PARTICLES = True
NPART = 2000       # 粒子の数
PART_A = 5.0       # 粒子の移動速度（力の強さへの感度）
PART_T = 0.3       # 熱揺らぎ（ブラウン運動の激しさ）
CHI_SIGN = -1.0    # +1.0: 強磁性 (赤に集まる)

# Shape
SAMPLE_SHAPE = 'disk' # ringに変えると楽しいです
W_RATIO, H_RATIO, R_RATIO = 0.5, 0.45, 0.40
ETA_NORMAL = 5.0

# Feedback
Hext = 0.4
TARGET_FRAC = (0.7, 0.8) 
H_BIAS_STEP = 0.001
H_BIAS_CLAMP = 0.3
H_BIAS = {"val": 0.0}

# Initial condition
noise_amp = 0.8  
seed = 12
USE_PINNING = False
PIN_AMPL = 0.3
SAVE_EVERY = 100
WARMUP_FRAMES = 0 

# ===============================
# FFT helpers
# ===============================
kx = 2 * np.pi * np.fft.fftfreq(N, d=DX)
ky = 2 * np.pi * np.fft.fftfreq(N, d=DX)
KX, KY = np.meshgrid(kx, ky, indexing='ij')
K2 = KX * KX + KY * KY
K2[0, 0] = 1.0

x = (np.arange(N) - N // 2) * DX
X = np.repeat(x[None, :], N, axis=0)

# ===============================
# Masks
# ===============================
def build_mask(N: int) -> np.ndarray:
    yy, xx = np.mgrid[0:N, 0:N]
    cx, cy = N // 2, N // 2
    M = np.zeros((N, N))

    if SAMPLE_SHAPE == 'rect':
        w, h = int(W_RATIO * N), int(H_RATIO * N)
        M[cy - h // 2:cy + h // 2, cx - w // 2:cx + w // 2] = 1.0
    elif SAMPLE_SHAPE == 'disk':
        R = R_RATIO * N
        M[(xx - cx)**2 + (yy - cy)**2 <= R**2] = 1.0
    elif SAMPLE_SHAPE == 'ring':
        R_out = R_RATIO * N
        R_in  = R_out * 0.4
        r2 = (xx - cx)**2 + (yy - cy)**2
        M[(r2 <= R_out**2) & (r2 >= R_in**2)] = 1.0
    elif SAMPLE_SHAPE == 'triangle':
        size = R_RATIO * N * 2.5
        Y, X = yy - cy, xx - cx
        y_offset = size * 0.2
        M[(Y < -np.sqrt(3)*np.abs(X) + size/2 + y_offset) & (Y > -size/2 + y_offset)] = 1.0
    return M

def soften_mask(M, iters=3):
    for _ in range(iters):
        M = 0.25 * (
            np.roll(M, 1, 0) + np.roll(M, -1, 0) +
            np.roll(M, 1, 1) + np.roll(M, -1, 1)
        )
    return np.clip(M, 0, 1)

M_hard = build_mask(N)
M_soft = soften_mask(M_hard, 3)

# ===============================
# Operators
# ===============================
def build_A(H, ax, ay):
    return ax, H * X + ay

def build_links(Ax, Ay):
    return np.exp(-1j * Ax * DX), np.exp(-1j * Ay * DX)

def covariant_laplacian(psi, Ux, Uy):
    psi_xp = np.roll(psi, -1, 0)
    psi_xm = np.roll(psi,  1, 0)
    psi_yp = np.roll(psi, -1, 1)
    psi_ym = np.roll(psi,  1, 1)
    Ux_im1 = np.roll(Ux, 1, 0)
    Uy_jm1 = np.roll(Uy, 1, 1)
    return (
        Ux * psi_xp + np.conj(Ux_im1) * psi_xm +
        Uy * psi_yp + np.conj(Uy_jm1) * psi_ym -
        4 * psi
    ) / (DX * DX)

def supercurrent(psi, Ux, Uy):
    psi_xp = np.roll(psi, -1, 0)
    psi_yp = np.roll(psi, -1, 1)
    Dx = Ux * psi_xp - psi
    Dy = Uy * psi_yp - psi
    Jx = np.imag(np.conj(psi) * Dx) / DX
    Jy = np.imag(np.conj(psi) * Dy) / DX
    return Jx, Jy

def grad_central(F):
    dFy = (np.roll(F, -1, 0) - np.roll(F, 1, 0)) / (2 * DX)
    dFx = (np.roll(F, -1, 1) - np.roll(F, 1, 1)) / (2 * DX)
    return dFx, dFy

# ===============================
# TDGL core
# ===============================
def implicit_a_step(ax, ay, Jx, Jy):
    Axk = np.fft.fftn(ax)
    Ayk = np.fft.fftn(ay)
    Jxk = np.fft.fftn(Jx)
    Jyk = np.fft.fftn(Jy)

    DT_A = DT
    sigma_A_eff = sigma_A 
    denom = 1.0 + DT_A * sigma_A_eff * K2

    Axk_new = (Axk - DT_A * gamma_J * Jxk) / denom
    Ayk_new = (Ayk - DT_A * gamma_J * Jyk) / denom

    A_MAX = 10.0
    for Ak in (Axk_new, Ayk_new):
        mag = np.abs(Ak)
        mask = mag > A_MAX
        if np.any(mask):
            Ak[mask] *= (A_MAX / (mag[mask] + 1e-30))

    axn = np.fft.ifftn(Axk_new).real
    ayn = np.fft.ifftn(Ayk_new).real
    
    A_REAL_MAX = 5.0
    axn = np.clip(axn, -A_REAL_MAX, A_REAL_MAX)
    ayn = np.clip(ayn, -A_REAL_MAX, A_REAL_MAX)

    return project_div_free(axn, ayn)

def project_div_free(ax, ay):
    Axk = np.fft.fftn(ax)
    Ayk = np.fft.fftn(ay)
    divk = 1j * (KX * Axk + KY * Ayk)
    chik = divk / K2
    Axk -= 1j * KX * chik
    Ayk -= 1j * KY * chik
    axp = np.fft.ifftn(Axk).real
    ayp = np.fft.ifftn(Ayk).real
    return axp - axp.mean(), ayp - ayp.mean()

def step(psi, ax, ay, Hcur, eps):
    Ax, Ay = build_A(Hcur, ax, ay)
    Ux, Uy = build_links(Ax, Ay)

    D2 = covariant_laplacian(psi, Ux, Uy)
    
    NL_in  = psi * (1 - np.abs(psi)**2)
    NL_out = -ETA_NORMAL * psi
    NL = M_hard * NL_in + (1 - M_hard) * NL_out

    psi_new = psi + (DT / u) * (D2 + NL)
    psi_new *= M_hard

    amp = np.abs(psi_new)
    mask = amp > 2.0
    if np.any(mask):
        psi_new[mask] *= (2.0 / amp[mask])

    Jx, Jy = supercurrent(psi_new, Ux, Uy)
    Jx *= M_soft
    Jy *= M_soft

    if USE_SELF_CONSISTENT_A:
        ax_new, ay_new = implicit_a_step(ax, ay, Jx, Jy)
    else:
        ax_new, ay_new = ax, ay

    return psi_new, ax_new, ay_new

# ===============================
# Init
# ===============================
def initialize_psi(N, amp, seed):
    rng = np.random.default_rng(seed)
    base = 0.6
    noise = amp * (rng.random((N, N)) - 0.5) + 1j * amp * (rng.random((N, N)) - 0.5)
    psi0 = (base + noise) * M_hard
    return psi0

psi = initialize_psi(N, amp=noise_amp, seed=seed) 

ax = np.zeros((N, N))
ay = np.zeros((N, N))
eps = np.zeros((N, N))

# --- 粒子初期化 ---
rng_p = np.random.default_rng(seed + 1)
if USE_PARTICLES:
    # 画面全体にランダム配置
    px = rng_p.uniform(0, N, NPART)
    py = rng_p.uniform(0, N, NPART)
else:
    px, py = np.array([]), np.array([])

step_counter = {"k": 0}
last_H = {"val": Hext}

# ===============================
# Visualization
# ===============================
fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(16.8, 4.8))
fig.suptitle(f"TDGL: Particles (White Dots) flowing into Red Regions")

im1 = ax1.imshow(np.abs(psi), origin='lower', vmin=0, vmax=1.1, cmap='viridis')
ax1.set_title("|ψ|")

# 初回描画用の磁場計算（ここも修正ロジックで初期化）
Bz_ind_init = ((np.roll(ay, -1, 1) - np.roll(ay, 1, 1)) / (2 * DX) -
               (np.roll(ax, -1, 0) - np.roll(ax, 1, 0)) / (2 * DX))
Bz_init = Bz_ind_init + Hext
im2 = ax2.imshow(Bz_init * (M_soft > 0.5), origin='lower', cmap='jet')
ax2.set_title("Bz (Blue=0, Red=High)")

Ax_full, Ay_full = build_A(Hext, ax, ay)
Ux, Uy = build_links(Ax_full, Ay_full)
Jx, Jy = supercurrent(psi, Ux, Uy)
Jx *= M_soft
Jy *= M_soft
vort = ((np.roll(Jy, -1, 0) - np.roll(Jy, 1, 0)) / (2 * DX) -
        (np.roll(Jx, -1, 1) - np.roll(Jx, 1, 1)) / (2 * DX))
im3 = ax3.imshow(vort, origin='lower', cmap='bwr', vmin=-0.5, vmax=0.5)
ax3.set_title("curlJ")

inside_mask0 = (M_soft > 0.5)
B20 = Bz_init * Bz_init
dB2dx0, dB2dy0 = grad_central(B20)
F_mag0 = np.hypot(dB2dx0, dB2dy0) * inside_mask0

im4 = ax4.imshow(F_mag0, origin='lower', cmap='magma')
ax4.set_title("Force + Particles")

# 粒子の散布図 (Scatter)
sc = ax4.scatter(px, py, s=2, c='white', alpha=0.8)

plt.tight_layout()

def update(_):
    global psi, ax, ay, px, py
    
    inside = (M_hard > 0.5)
    abspsi = np.abs(psi)
    if np.any(inside):
        frac = float(np.mean(abspsi[inside] < 0.5))
    else:
        frac = 0.0

    # Breathing Feedback
    BREATHING_PERIOD = 2000
    TARGET_MIN = 0.35
    TARGET_MAX = 0.55
    phase = (step_counter["k"] % BREATHING_PERIOD) / BREATHING_PERIOD
    target = TARGET_MIN + (TARGET_MAX - TARGET_MIN) * (0.5 * (1 + np.sin(2 * np.pi * phase)))
    
    if frac < target:
        H_BIAS["val"] += H_BIAS_STEP
    elif frac > target:
        H_BIAS["val"] -= H_BIAS_STEP
    H_BIAS["val"] = np.clip(H_BIAS["val"], -H_BIAS_CLAMP, H_BIAS_CLAMP)

    Hcur = Hext + H_BIAS["val"]
    last_H["val"] = Hcur

    for _ in range(MICRO_STEPS):
        psi, ax, ay = step(psi, ax, ay, Hcur, eps)
        step_counter["k"] += 1

    # Visualization
    Ax_full, Ay_full = build_A(Hcur, ax, ay)
    Ux, Uy = build_links(Ax_full, Ay_full)
    inside_mask = (M_soft > 0.5)

    abspsi = np.abs(psi)
    im1.set_data(abspsi)

    # --- ★修正点1: 磁場Bzの計算方法を変更 ---
    # 以前の計算 (境界でスパイクする):
    # Bz = curl(Ay_full) - curl(Ax_full) 
    #
    # 新しい計算 (誘導成分のみ微分 + 外部磁場は足し算):
    Bz_induced = ((np.roll(ay, -1, 1) - np.roll(ay, 1, 1)) / (2 * DX) -
                  (np.roll(ax, -1, 0) - np.roll(ax, 1, 0)) / (2 * DX))
    Bz = Bz_induced + Hcur # <--- ここで外部磁場を単純加算
    
    im2.set_data(Bz * inside_mask)
    if np.any(inside_mask):
        im2.set_clim(vmin=0, vmax=max(0.01, Hcur*1.2))

    # 電流と渦度はリンク変数から計算 (こちらは変更なし)
    Jx, Jy = supercurrent(psi, Ux, Uy)
    Jx *= M_soft
    Jy *= M_soft
    vort = ((np.roll(Jy, -1, 0) - np.roll(Jy, 1, 0)) / (2 * DX) -
            (np.roll(Jx, -1, 1) - np.roll(Jx, 1, 1)) / (2 * DX))
    im3.set_data(vort)

    # 力の計算 (ここも修正後のBzを使うので自動的に直る)
    B2 = Bz * Bz
    B2_smooth = gaussian_filter(B2, sigma=5.0)
    dB2dx, dB2dy = grad_central(B2_smooth)
    
    # 強磁性粒子: 赤に向かう (+1.0)
    Fx, Fy = CHI_SIGN * dB2dx, CHI_SIGN * dB2dy 
    
    F_mag = np.hypot(Fx, Fy)
    im4.set_data(F_mag * inside_mask)
    if np.any(inside_mask):
        im4.set_clim(vmin=0, vmax=F_mag[inside_mask].max())

    # --- 粒子運動の計算 ---
    if USE_PARTICLES:
        # 1. 粒子の位置での力を取得 (Nearest Neighbor)
        ix = np.clip(px.astype(int), 0, N-1)
        iy = np.clip(py.astype(int), 0, N-1)
        
        fx_part = Fx[iy, ix]
        fy_part = Fy[iy, ix]
        
        # 2. 運動方程式: 位置 += 力 + 熱ノイズ
        noise_x = np.random.randn(NPART) * PART_T
        noise_y = np.random.randn(NPART) * PART_T
        
        px += fx_part * PART_A + noise_x
        py += fy_part * PART_A + noise_y
        
        # 3. 画面外に出ないようにクリップ
        px = np.clip(px, 0, N-1)
        py = np.clip(py, 0, N-1)
        
        # 4. 描画更新
        sc.set_offsets(np.c_[px, py])

    if step_counter["k"] % 50 == 0:
        print(f"Step={step_counter['k']:5d} H={Hcur:.4f} NormFrac={frac:.3f}")

    return im1, im2, im3, im4, sc

# ===============================
# Helper Functions
# ===============================
def plot_cross_section():
    """
    真ん中の行の磁場(Bz)の断面図を描画して保存。
    ★修正: 境界スパイクを除去する方法に変更
    """
    # --- ★修正点2: 断面図作成時の計算方法も変更 ---
    Bz_induced = ((np.roll(ay, -1, 1) - np.roll(ay, 1, 1)) / (2 * DX) -
                  (np.roll(ax, -1, 0) - np.roll(ax, 1, 0)) / (2 * DX))
    Bz_curr = Bz_induced + last_H["val"]
    
    # 中心行を切り出し
    mid = N // 2
    Bz_line = Bz_curr[mid, :]

    plt.figure(figsize=(10, 6))
    plt.plot(Bz_line, 'b-', label='Bz (Magnetic Field)')
    
    plt.title("Magnetic Field Cross-Section (Fixed)")
    plt.xlabel("Grid Position x")
    plt.ylabel("Bz")
    plt.axhline(last_H["val"], color='r', linestyle='--', label='External Field (Red Region)')
    plt.axhline(0, color='y', linestyle='--', label='Zero Field (Yellow Region)')
    plt.legend()
    plt.grid(True)
    
    plt.savefig("debug_cross_section.png")
    print("断面図を 'debug_cross_section.png' に保存しました。")
    plt.close()

# ===============================
# Smart Execution Controller
# ===============================
MODE = "ANIMATION"  # "ANIMATION" or "BATCH"

if MODE == "BATCH":
    print("アニメーションモードで開始します...")
    ani = FuncAnimation(fig, update, interval=30, blit=False, cache_frame_data=False)
    plt.show()
    plot_cross_section()

else: # BATCH MODE
    print("バッチモードで開始します (画面表示なし・高速計算)")
    
    TOTAL_STEPS = 2000  
    
    start_time = time.time()
    
    for i in range(TOTAL_STEPS):
        update(i) 
        
        if i % 100 == 0:
            elapsed = time.time() - start_time
            print(f"Progress: {i} / {TOTAL_STEPS} steps (Elapsed: {elapsed:.1f}s)")
            
    print("計算終了。結果を保存します...")
    
    # 1. 断面図の保存
    plot_cross_section()
    
    # 2. 最終状態のスナップショット（粒子＋磁場）も保存
    plt.figure(figsize=(8, 8))
    plt.imshow(np.abs(psi), origin='lower', cmap='viridis', extent=[0, N, 0, N])
    
    # --- ★修正点3: 最終保存時の磁場計算も変更 ---
    Bz_induced = ((np.roll(ay, -1, 1) - np.roll(ay, 1, 1)) / (2 * DX) -
                  (np.roll(ax, -1, 0) - np.roll(ax, 1, 0)) / (2 * DX))
    Bz_curr = Bz_induced + last_H["val"]
    
    plt.imshow(Bz_curr, origin='lower', cmap='jet', alpha=0.4, extent=[0, N, 0, N])
    
    # 粒子をプロット
    plt.scatter(px, py, c='white', s=5, alpha=0.8, label='Particles')
    plt.title(f"Final State (Steps={TOTAL_STEPS}, CHI={CHI_SIGN})")
    plt.legend(loc='upper right')
    plt.savefig("final_state_snapshot.png")
    print("最終状態を 'final_state_snapshot.png' に保存しました。")
    plt.close()