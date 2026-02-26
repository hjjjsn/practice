"""
TDGL Type-I (κ < 1/√2) — Finite Sample + Particle Control
Hard/Soft mask + Meissner warmup + Stable sweep
+ H floor after warmup + Asymmetric bias feedback (optional)
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ===============================
# Parameters
# ===============================
N = 256
DX = 0.3
DT = 0.00005     # 小さめ dt
MICRO_STEPS = 1   # 実質 dt をさらに小さく
u = 0.001

kappa = 0.3
sigma_A = 1.0
gamma_J = 1 # 自己無撞着 A 用の係数

# A を自己無撞着に動かすかどうか（まずは False 推奨）
USE_SELF_CONSISTENT_A = True

# Magnetic field schedule
USE_HEXT_SCHEDULE = True # まずは一定 Hext で実験
Hext = 0.8   # ここを 0.02 とか 0.05 にすると侵入実験ができる
H_UP0, H_UP1 = 1.2, 0.75
H_DOWN = 0.75
T_UP, T_HOLD, T_DOWN = 2000, 20000, 6000

# Initial condition
noise_amp = 0.04
seed = 0

# Sample geometry
SAMPLE_SHAPE = 'rect'
W_RATIO, H_RATIO, R_RATIO = 0.5, 0.45, 0.40
ETA_NORMAL = 2.0

# Pinning
USE_PINNING = False
PIN_AMPL = 0.3

# Feedback bias（今回は実質オフ）
TARGET_FRAC = (0.25, 0.60)
H_BIAS = {"val": 0.0}
H_BIAS_CLAMP = 1.0
H_BIAS_STEP = 0.0

H_FLOOR_AFTER_WARMUP = 0.0
ALLOW_NEGATIVE_BIAS = False

# Particles / force field 可視化
USE_PARTICLES = False
CHI_SIGN = +1.0
PART_A = 0.002
NPART = 200

SAVE_EVERY = 10
WARMUP_FRAMES = 100
FREEZE_A_DURING_WARMUP = False
NORMALIZE_AMPLITUDE_DURING_WARMUP = False

# ===============================
# FFT helpers
# ===============================
kx = 2 * np.pi * np.fft.fftfreq(N, d=DX)
ky = 2 * np.pi * np.fft.fftfreq(N, d=DX)
KX, KY = np.meshgrid(kx, ky, indexing='ij')
K2 = KX * KX + KY * KY
K2[0, 0] = 1.0  # ゼロ割り防止

x = (np.arange(N) - N // 2) * DX
X = np.repeat(x[None, :], N, axis=0)

# ===============================
# Masks
# ===============================
def build_mask(N: int) -> np.ndarray:
    yy, xx = np.mgrid[0:N, 0:N]
    cx, cy = N // 2, N // 2
    if SAMPLE_SHAPE == 'disk':
        R = R_RATIO * N
        M = ((xx - cx) ** 2 + (yy - cy) ** 2 <= R * R).astype(float)
    else:
        w, h = int(W_RATIO * N), int(H_RATIO * N)
        M = np.zeros((N, N))
        M[cy - h // 2:cy + h // 2, cx - w // 2:cx + w // 2] = 1.0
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
    # A_y に一様場 H * X を足す Landau gauge 風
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

    # --- A の時間ステップは ψ よりさらに 10 倍遅くする ---
    DT_A = DT

    # --- A にもっと強い「拡散」(ダンピング) をかける ---
    sigma_A_eff = 1.0   # 今 2.0 なのでかなり強めに

    denom = 1.0 + DT_A * sigma_A_eff * K2

    Axk_new = (Axk - DT_A * gamma_J * Jxk) / denom
    Ayk_new = (Ayk - DT_A * gamma_J * Jyk) / denom

    # ---- k 空間での安全クリップ (かなり小さくして良い) ----
    A_MAX = 10.0   # 1e3 → 10 に落とす
    for Ak in (Axk_new, Ayk_new):
        mag = np.abs(Ak)
        mask = mag > A_MAX
        if np.any(mask):
            Ak[mask] *= (A_MAX / (mag[mask] + 1e-30))
    # ---------------------------------------------------

    axn = np.fft.ifftn(Axk_new).real
    ayn = np.fft.ifftn(Ayk_new).real

    # NaN / inf ガード
    axn = np.nan_to_num(axn, nan=0.0, posinf=0.0, neginf=0.0)
    ayn = np.nan_to_num(ayn, nan=0.0, posinf=0.0, neginf=0.0)

    # --- 実空間でも A の振幅をクリップ ---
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
    # 平均を引いてゲージを固定
    return axp - axp.mean(), ayp - ayp.mean()

def step(psi, ax, ay, Hcur, eps):
    Ax, Ay = build_A(Hcur, ax, ay)
    Ux, Uy = build_links(Ax, Ay)

    D2 = covariant_laplacian(psi, Ux, Uy)

    NL_in  = psi * (1 - np.abs(psi)**2 + (eps if USE_PINNING else 0))
    NL_out = -ETA_NORMAL * psi
    NL = M_hard * NL_in + (1 - M_hard) * NL_out

    psi_new = psi + (DT / u) * (D2 + NL)

    amp = np.abs(psi_new)
    mask = amp > 2.0
    if np.any(mask):
        psi_new[mask] *= (2.0 / amp[mask])

    psi_new = np.nan_to_num(psi_new, nan=0.0, posinf=0.0, neginf=0.0)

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
    phase = np.exp(1j * 2 * np.pi * rng.random((N, N)))
    noise = amp * (rng.standard_normal((N, N)) +
                   1j * rng.standard_normal((N, N)))
    # ===============================
# Init (修正案)
# ===============================
    # 以前のコード（ZFC的）: 超伝導状態からスタート
    # psi0 = (1 + noise) * phase * M_hard 
    
    # 今回の修正（Field Cooling的）:
    # 常伝導状態（ほぼ0）からスタートさせます
    # これにより、最初から磁場が内部にあり、そこから超伝導が「生えてくる」形になります
    psi0 = 0.1 * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) * M_hard
    return psi0

psi = initialize_psi(N, noise_amp, seed)
ax = np.zeros((N, N))
ay = np.zeros((N, N))
eps = PIN_AMPL * np.random.default_rng(seed).standard_normal((N, N)) if USE_PINNING else np.zeros((N, N))

# ===============================
# H schedule
# ===============================
def H_of_k(k: int) -> float:
    if not USE_HEXT_SCHEDULE:
        return Hext
    if k < T_UP:
        return H_UP0 + (H_UP1 - H_UP0) * (k / max(1, T_UP))
    k2 = k - T_UP
    if k2 < T_HOLD:
        return H_UP1
    k3 = k2 - T_HOLD
    if k3 < T_DOWN:
        return H_UP1 + (H_DOWN - H_UP1) * (k3 / max(1, T_DOWN))
    return H_DOWN

H_MAX = 2000
step_counter = {"k": 0}

def H_total(k: int) -> float:
    base = H_of_k(k)
    ht = base + H_BIAS["val"]
    if step_counter["k"] >= WARMUP_FRAMES:
        ht = max(ht, H_FLOOR_AFTER_WARMUP)
    return float(np.clip(ht, 0, H_MAX))

last_H = {"val": H_total(0)}

# ===============================
# Visualization setup
# ===============================
fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(16.8, 4.8))
fig.suptitle("TDGL Type-I finite sample: |ψ|, Bz, curl J, −∇(B²)+particles")

im1 = ax1.imshow(np.abs(psi), origin='lower')
ax1.set_title("|ψ|")

Ax_full, Ay_full = build_A(H_total(0), ax, ay)
Bz = ((np.roll(Ay_full, -1, 1) - np.roll(Ay_full, 1, 1)) / (2 * DX) -
      (np.roll(Ax_full, -1, 0) - np.roll(Ax_full, 1, 0)) / (2 * DX))
im2 = ax2.imshow(Bz * (M_soft > 0.5), origin='lower')
ax2.set_title("Bz=curlA")

Ux, Uy = build_links(Ax_full, Ay_full)
Jx, Jy = supercurrent(psi, Ux, Uy)
Jx *= M_soft
Jy *= M_soft
vort = ((np.roll(Jy, -1, 0) - np.roll(Jy, 1, 0)) / (2 * DX) -
        (np.roll(Jx, -1, 1) - np.roll(Jx, 1, 1)) / (2 * DX))
im3 = ax3.imshow(vort, origin='lower')
ax3.set_title("curlJ")

inside_mask0 = (M_soft > 0.5)
B20 = Bz * Bz
dB2dx0, dB2dy0 = grad_central(B20)
Fx0, Fy0 = CHI_SIGN * dB2dx0, CHI_SIGN * dB2dy0
mag0 = np.hypot(Fx0, Fy0) * inside_mask0
im4 = ax4.imshow(mag0, origin='lower')
ax4.set_title("−∇(B²) + particles")

QSTEP = 8
yy, xx = np.mgrid[0:N, 0:N]
mask_s = inside_mask0 & ((yy % QSTEP == 0) & (xx % QSTEP == 0))
Yg, Xg = np.where(mask_s)
quiv4 = ax4.quiver(
    Xg, Yg,
    -Fx0[mask_s], -Fy0[mask_s],
    angles='xy', scale_units='xy', scale=1.0, width=0.002
)

plt.tight_layout()

# Particle init
rng_p = np.random.default_rng(0)
mask_idx = np.argwhere(M_hard > 0.5)
if USE_PARTICLES and len(mask_idx) >= NPART:
    sel = rng_p.choice(len(mask_idx), size=NPART, replace=False)
    p = mask_idx[sel].astype(float)
    sc = ax2.scatter(p[:, 1], p[:, 0], s=4, alpha=0.9)
    sc4 = ax4.scatter(p[:, 1], p[:, 0], s=5, alpha=0.9)
else:
    USE_PARTICLES = False
    p = None
    sc = sc4 = None

# Frame save toggles
os.makedirs("frames/best_snapshots", exist_ok=True)
save_frames = {"on": False}

def on_key(event):
    if event.key == 's':
        save_frames["on"] = not save_frames["on"]
        print(f"[frames] saving={save_frames['on']}")

fig.canvas.mpl_connect('key_press_event', on_key)

# ===============================
# Update loop
# ===============================
def update(_):
    global psi, ax, ay, p
    for _ in range(MICRO_STEPS):
        warming = (step_counter["k"] < WARMUP_FRAMES)
        Hcur = 0.0 if warming else H_total(step_counter["k"])

        # feedback（今回は H_BIAS_STEP=0 なので実質オフ）
        if not warming:
            abspsi = np.abs(psi)
            inside_h = (M_hard > 0.5)
            if np.any(inside_h):
                frac = float(np.mean(abspsi[inside_h] < 0.5))
            else:
                frac = 0.0
            if frac < TARGET_FRAC[0]:
                H_BIAS["val"] += H_BIAS_STEP
            elif frac > TARGET_FRAC[1] and ALLOW_NEGATIVE_BIAS:
                H_BIAS["val"] -= H_BIAS_STEP
            H_BIAS["val"] = float(np.clip(H_BIAS["val"], -H_BIAS_CLAMP, H_BIAS_CLAMP))

        psi, ax, ay = step(psi, ax, ay, Hcur, eps)

        if warming and FREEZE_A_DURING_WARMUP:
            ax[:] = 0.0
            ay[:] = 0.0
        if warming and NORMALIZE_AMPLITUDE_DURING_WARMUP:
            inside_h = (M_hard > 0.5)
            psi[inside_h] /= (np.abs(psi[inside_h]) + 1e-12)

        step_counter["k"] += 1
        last_H["val"] = Hcur

    # Visualization
    Ax_full, Ay_full = build_A(last_H["val"], ax, ay)
    Ux, Uy = build_links(Ax_full, Ay_full)
    inside_mask = (M_soft > 0.5)

    abspsi = np.abs(psi)
    im1.set_data(abspsi)

    Bz = ((np.roll(Ay_full, -1, 1) - np.roll(Ay_full, 1, 1)) / (2 * DX) -
          (np.roll(Ax_full, -1, 0) - np.roll(Ax_full, 1, 0)) / (2 * DX))
    im2.set_data(Bz * inside_mask)

    Jx, Jy = supercurrent(psi, Ux, Uy)
    Jx *= M_soft
    Jy *= M_soft
    vort = ((np.roll(Jy, -1, 0) - np.roll(Jy, 1, 0)) / (2 * DX) -
            (np.roll(Jx, -1, 1) - np.roll(Jx, 1, 1)) / (2 * DX))
    im3.set_data(vort)

    # −∇(B²) 可視化（オーバーフロー対策付き）
    B2 = Bz * Bz
    B2 = np.nan_to_num(B2, nan=0.0, posinf=0.0, neginf=0.0)
    dB2dx, dB2dy = grad_central(B2)
    Fx, Fy = CHI_SIGN * dB2dx, CHI_SIGN * dB2dy
    mag = np.hypot(Fx, Fy) * inside_mask
    im4.set_data(mag)
    quiv4.set_UVC(-Fx[mask_s], -Fy[mask_s])

    if sc4 is not None and p is not None:
        sc4.set_offsets(np.c_[p[:, 1], p[:, 0]])

    # Particle motion
    if USE_PARTICLES and p is not None:
        idx = p.astype(int)
        vpx = CHI_SIGN * dB2dx[idx[:, 0] % N, idx[:, 1] % N]
        vpy = CHI_SIGN * dB2dy[idx[:, 0] % N, idx[:, 1] % N]
        p[:, 1] += PART_A * vpx
        p[:, 0] += PART_A * vpy
        p[:, 0] = np.clip(p[:, 0], 0, N - 1)
        p[:, 1] = np.clip(p[:, 1], 0, N - 1)
        sc.set_offsets(np.c_[p[:, 1], p[:, 0]])

    # スナップ保存（暖機後＆中間状態っぽいとき）
    inside_h = (M_hard > 0.5)
    frac = float(np.mean(np.abs(psi)[inside_h] < 0.5))
    if (step_counter["k"] >= WARMUP_FRAMES and
        0.30 <= frac <= 0.65 and
        step_counter["k"] % 200 == 0):
        fname = f"frames/best_snapshots/stripe_k{step_counter['k']:06d}_H{last_H['val']:.3f}.png"
        plt.savefig(fname, dpi=160, bbox_inches='tight')
        print(f"[snap] saved {fname}")

    if save_frames["on"] and (step_counter["k"] % SAVE_EVERY == 0):
        plt.savefig(f"frames/finite_{step_counter['k']:05d}.png",
                    dpi=140, bbox_inches='tight')

    # Debug log
    if step_counter["k"] % 500 == 0:
        inside = (M_hard > 0.5)
        abspsi = np.abs(psi)
        mean_abs = float(abspsi[inside].mean())
        min_abs  = float(abspsi[inside].min())
        max_abs  = float(abspsi[inside].max())
        normal_frac = float(np.mean(abspsi[inside] < 0.5))  # ★ここ追加

        print(f"k={step_counter['k']:6d}  H={last_H['val']:.3f}, "
            f"|psi| mean={mean_abs:.3f}, min={min_abs:.3f}, max={max_abs:.3f}, "
            f"normal_frac={normal_frac:.3f}")
        print("  Bz   min/max:",
            float(Bz[inside].min()), float(Bz[inside].max()))
        print("  ax max| |:", float(np.abs(ax).max()),
            "  ay max| |:", float(np.abs(ay).max()))


    return im1, im2, im3, im4

ani = FuncAnimation(fig, update, interval=30, blit=False, cache_frame_data=False)
plt.show()
