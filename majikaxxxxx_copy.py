"""
TDGL Type-I (κ=0.6) — Zoomed View of Intermediate State
Focuses on the central strip where magnetic flux penetrates.
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.ndimage import gaussian_filter
import time

# ===============================
# Parameters
# ===============================
N = 256
DX = 0.25
u = 1.0
DT = 0.01
MICRO_STEPS = 1

kappa = 0.6
sigma_A = 2.0
gamma_J = 1.0

USE_SELF_CONSISTENT_A = True

# ★粒子設定
USE_PARTICLES = True
NPART = 2000       
PART_A = 5.0       
PART_T = 0.3       
CHI_SIGN = +1.0    # +1.0: 強磁性 (赤に集まる), -1.0: 反磁性

# Shape
SAMPLE_SHAPE = 'circle'
W_RATIO, H_RATIO, R_RATIO = 0.5, 0.45, 0.40
ETA_NORMAL = 5.0

# Feedback
Hext = 0.3
TARGET_FRAC = (0.35, 0.5) 
H_BIAS_STEP = 0.001
H_BIAS_CLAMP = 0.3
H_BIAS = {"val": 0.0}

# Initial condition
noise_amp = 1.0
seed = 100
USE_PINNING = True
PIN_AMPL = 40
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
    
    # サイズ基準（R_RATIOを使う）
    R = R_RATIO * N
    
    if SAMPLE_SHAPE == 'circle':
        # 円の方程式: (x-cx)^2 + (y-cy)^2 <= R^2
        mask_condition = (xx - cx)**2 + (yy - cy)**2 <= R**2
        M[mask_condition] = 1.0

    elif SAMPLE_SHAPE == 'triangle':
        # 正三角形（上向き）を描くロジック
        # 重心を(cx, cy)とし、頂点を上に持ってくる
        # 高さ h = 1.5 * R (重心から頂点までR、底辺まで0.5R)
        
        # 頂点のY座標 (行列なので上が小さい値)
        y_tip = cy - R
        
        # 1. 頂点より下であること (yy >= y_tip)
        # 2. 底辺より上であること (重心から0.5R下まで)
        # 3. 左右の斜辺の内側であること (abs(x) < y / sqrt(3))
        
        dy = yy - y_tip
        width_condition = np.abs(xx - cx) <= (dy / np.sqrt(3))
        height_condition = (dy >= 0) & (dy <= 1.5 * R)
        
        M[width_condition & height_condition] = 1.0
        
    else:
        # デフォルト（矩形など）
        M[cx-int(R):cx+int(R), cy-int(R):cy+int(R)] = 1.0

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
    denom = 1.0 + DT_A * (sigma_A_eff / (kappa**2)) * K2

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
    
    NL_in  = psi * (Tc_map - np.abs(psi)**2)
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
# ===============================
# Init
# ===============================
# ... (initialize_psi関数のあと) ...

# ★追加: ピン止め（不純物）マップの作成
if USE_PINNING:
    # シードを固定せず、毎回違う不純物配置にするために seed=None 推奨
    rng_pin = np.random.default_rng(None) 
    # 1.0 を基準に、場所によって超伝導になりやすさをバラつかせる
    Tc_map = 1.0 + PIN_AMPL * (rng_pin.random((N, N)) - 0.5)
else:
    Tc_map = np.ones((N, N))

# ... (psi = initialize_psi(...) の行へ続く)
psi = initialize_psi(N, amp=noise_amp, seed=seed) 
ax = np.zeros((N, N))
ay = np.zeros((N, N))
eps = np.zeros((N, N))

rng_p = np.random.default_rng(seed + 1)
if USE_PARTICLES:
    px = rng_p.uniform(0, N, NPART)
    py = rng_p.uniform(0, N, NPART)
else:
    px, py = np.array([]), np.array([])

step_counter = {"k": 0}
last_H = {"val": Hext}

# ===============================
# Visualization (Zoomed)
# ===============================
fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(16.8, 4.8))
fig.suptitle(f"TDGL: Zoomed Center (Intermediate State Observation)")

# ★変更点: 表示範囲（Zoom）の定義
# N=256 なので、中央(128)の周辺 128 ± 45 くらいを切り出す
ZOOM_X_MIN, ZOOM_X_MAX = 83, 173
ZOOM_Y_MIN, ZOOM_Y_MAX = 83, 173

im1 = ax1.imshow(np.abs(psi), origin='lower', vmin=0, vmax=1.1, cmap='viridis')
ax1.set_title("|ψ|")
ax1.set_xlim(ZOOM_X_MIN, ZOOM_X_MAX) # ズーム
ax1.set_ylim(ZOOM_Y_MIN, ZOOM_Y_MAX)

Bz_ind_init = ((np.roll(ay, -1, 1) - np.roll(ay, 1, 1)) / (2 * DX) -
               (np.roll(ax, -1, 0) - np.roll(ax, 1, 0)) / (2 * DX))
Bz_init = Bz_ind_init + Hext

# スケールは中間状態が見えるように1.2固定
im2 = ax2.imshow(Bz_init * (M_soft > 0.5), origin='lower', cmap='jet', vmin=-0.1, vmax=1.2)
ax2.set_title("Bz (Scaled & Zoomed)")
ax2.set_xlim(ZOOM_X_MIN, ZOOM_X_MAX) # ズーム
ax2.set_ylim(ZOOM_Y_MIN, ZOOM_Y_MAX)

Ax_full, Ay_full = build_A(Hext, ax, ay)
Ux, Uy = build_links(Ax_full, Ay_full)
Jx, Jy = supercurrent(psi, Ux, Uy)
Jx *= M_soft
Jy *= M_soft
vort = ((np.roll(Jy, -1, 0) - np.roll(Jy, 1, 0)) / (2 * DX) -
        (np.roll(Jx, -1, 1) - np.roll(Jx, 1, 1)) / (2 * DX))
im3 = ax3.imshow(vort, origin='lower', cmap='bwr', vmin=-0.5, vmax=0.5)
ax3.set_title("curlJ")
ax3.set_xlim(ZOOM_X_MIN, ZOOM_X_MAX) # ズーム
ax3.set_ylim(ZOOM_Y_MIN, ZOOM_Y_MAX)

inside_mask0 = (M_soft > 0.5)
B20 = Bz_init * Bz_init
dB2dx0, dB2dy0 = grad_central(B20)
F_mag0 = np.hypot(dB2dx0, dB2dy0) * inside_mask0

im4 = ax4.imshow(F_mag0, origin='lower', cmap='magma')
ax4.set_title("Force + Particles")
ax4.set_xlim(ZOOM_X_MIN, ZOOM_X_MAX) # ズーム
ax4.set_ylim(ZOOM_Y_MIN, ZOOM_Y_MAX)

sc = ax4.scatter(px, py, s=3, c='white', alpha=0.9) # 粒子も少し大きく表示

plt.tight_layout()

def update(_):
    global psi, ax, ay, px, py
    
    # ... (Feedback and Step logic is same) ...
    inside = (M_hard > 0.5)
    abspsi = np.abs(psi)
    if np.any(inside):
        frac = float(np.mean(abspsi[inside] < 0.5))
    else:
        frac = 0.0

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

    Ax_full, Ay_full = build_A(Hcur, ax, ay)
    Ux, Uy = build_links(Ax_full, Ay_full)
    inside_mask = (M_soft > 0.5)

    abspsi = np.abs(psi)
    im1.set_data(abspsi)

    Bz_induced = ((np.roll(ay, -1, 1) - np.roll(ay, 1, 1)) / (2 * DX) -
                  (np.roll(ax, -1, 0) - np.roll(ax, 1, 0)) / (2 * DX))
    Bz = Bz_induced + Hcur 
    im2.set_data(Bz * inside_mask)

    Jx, Jy = supercurrent(psi, Ux, Uy)
    Jx *= M_soft
    Jy *= M_soft
    vort = ((np.roll(Jy, -1, 0) - np.roll(Jy, 1, 0)) / (2 * DX) -
            (np.roll(Jx, -1, 1) - np.roll(Jx, 1, 1)) / (2 * DX))
    im3.set_data(vort)

    B2 = Bz * Bz
    B2_smooth = gaussian_filter(B2, sigma=2.0)
    dB2dx, dB2dy = grad_central(B2_smooth)
    Fx, Fy = CHI_SIGN * dB2dx, CHI_SIGN * dB2dy 
    F_mag = np.hypot(Fx, Fy)
    im4.set_data(F_mag * inside_mask)
    if np.any(inside_mask):
        im4.set_clim(vmin=0, vmax=F_mag[inside_mask].max())

    if USE_PARTICLES:
        ix = np.clip(px.astype(int), 0, N-1)
        iy = np.clip(py.astype(int), 0, N-1)
        fx_part = Fx[iy, ix]
        fy_part = Fy[iy, ix]
        noise_x = np.random.randn(NPART) * PART_T
        noise_y = np.random.randn(NPART) * PART_T
        px += fx_part * PART_A + noise_x
        py += fy_part * PART_A + noise_y
        px = np.clip(px, 0, N-1)
        py = np.clip(py, 0, N-1)
        sc.set_offsets(np.c_[px, py])

    if step_counter["k"] % 50 == 0:
        print(f"Step={step_counter['k']:5d} H={Hcur:.4f}")

    return im1, im2, im3, im4, sc

# ===============================
# Helper Functions
# ===============================
def plot_cross_section_zoomed():
    """
    中央付近（中間状態）だけを切り取って断面図を表示
    """
    Bz_induced = ((np.roll(ay, -1, 1) - np.roll(ay, 1, 1)) / (2 * DX) -
                  (np.roll(ax, -1, 0) - np.roll(ax, 1, 0)) / (2 * DX))
    Bz_curr = Bz_induced + last_H["val"]
    
    mid = N // 2
    Bz_line = Bz_curr[mid, :]

    plt.figure(figsize=(10, 6))
    plt.plot(Bz_line, 'b-', label='Bz (Magnetic Field)')
    
    plt.title("Magnetic Field Cross-Section (Zoomed)")
    plt.xlabel("Grid Position x")
    plt.ylabel("Bz")
    plt.axhline(last_H["val"], color='r', linestyle='--', label='External Field')
    plt.axhline(0, color='y', linestyle='--', label='Zero Field')
    
    # ★変更点: X軸を中央に限定、Y軸も少し拡大
    plt.xlim(80, 176)  # 中央付近だけ表示
    plt.ylim(-0.2, 1.4)
    
    plt.legend()
    plt.grid(True)
    plt.savefig("debug_cross_section_zoomed.png")
    print("拡大断面図を 'debug_cross_section_zoomed.png' に保存しました。")
    plt.close()

    # ... (既存の plot_cross_section_zoomed 関数の後ろに貼り付け) ...

def plot_cross_section_zoomed_overlay():
    """
    psiとBzの断面図を重ねて表示し、位置関係を確認する関数
    """
    # 磁場の計算
    Bz_induced = ((np.roll(ay, -1, 1) - np.roll(ay, 1, 1)) / (2 * DX) -
                  (np.roll(ax, -1, 0) - np.roll(ax, 1, 0)) / (2 * DX))
    Bz_curr = Bz_induced + last_H["val"]
    
    mid = N // 2
    
    # 断面データの取得
    psi_line = np.abs(psi)[mid, :]  # psiの絶対値
    Bz_line = Bz_curr[mid, :]       # 磁場
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # 左軸：磁場 (Bz) - 赤色
    color = 'tab:red'
    ax1.set_xlabel('Grid Position x')
    ax1.set_ylabel('Bz (Magnetic Field)', color=color)
    ax1.plot(Bz_line, color=color, label='Bz', linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_ylim(-0.2, 1.4)

    # 右軸：秩序パラメータ (|psi|) - 青色
    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('|ψ| (Order Parameter)', color=color)
    ax2.plot(psi_line, color=color, label='|ψ|', linestyle='--', linewidth=2)
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.set_ylim(-0.1, 1.2)
    
    # ズーム範囲（中央付近）
    ax1.set_xlim(ZOOM_X_MIN, ZOOM_X_MAX)
    
    plt.title(f"Overlay: Bz vs |ψ| (k={kappa}, Type-I Check)")
    fig.tight_layout()
    plt.grid(True)
    plt.savefig("debug_overlay.png")
    print("確認画像 'debug_overlay.png' を保存しました。")
    plt.close()

# ===============================
# Smart Execution Controller
# ===============================
MODE = "ANIMATION"

if MODE == "ANIMATION":
    print("アニメーションモード（拡大表示）で開始します...")
    ani = FuncAnimation(fig, update, interval=30, blit=False, cache_frame_data=False)
    plt.show()
    plot_cross_section_zoomed_overlay()
    #plot_cross_section_zoomed()

else:
    print("バッチモード（拡大表示）で開始します...")
    TOTAL_STEPS = 2000  
    for i in range(TOTAL_STEPS):
        update(i) 
    
    print("計算終了。拡大結果を保存します...")
    plot_cross_section_zoomed()
    
    # 最終スナップショットも拡大して保存
    plt.figure(figsize=(8, 8))
    plt.imshow(np.abs(psi), origin='lower', cmap='viridis', extent=[0, N, 0, N])
    
    Bz_induced = ((np.roll(ay, -1, 1) - np.roll(ay, 1, 1)) / (2 * DX) -
                  (np.roll(ax, -1, 0) - np.roll(ax, 1, 0)) / (2 * DX))
    Bz_curr = Bz_induced + last_H["val"]
    plt.imshow(Bz_curr, origin='lower', cmap='jet', alpha=0.4, extent=[0, N, 0, N], vmin=-0.1, vmax=1.2)
    
    plt.scatter(px, py, c='white', s=20, alpha=0.9, label='Particles') # 粒子サイズ大きめ
    
    plt.xlim(80, 176) # ズーム
    plt.ylim(80, 176)
    
    plt.title(f"Final State Zoomed (CHI={CHI_SIGN})")
    plt.savefig("final_state_zoomed.png")
    print("保存完了: final_state_zoomed.png")
    plt.close()

