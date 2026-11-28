import os
import sys
import argparse
from glob import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.ndimage import median_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)


from p1_2_post_processing import load_raw_keypoints, create_height_corrected_target, export_unity_csv

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "results", "assignment02")
UNITY_DIR = os.path.join(ROOT, "data", "unity_csv")     
os.makedirs(OUT_DIR, exist_ok=True)

FPS = 30


POSE_CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
]


BONES = {
    "L upper arm": (11, 13), "L forearm": (13, 15),
    "R upper arm": (12, 14), "R forearm": (14, 16),
    "L thigh": (23, 25), "L shin": (25, 27),
    "R thigh": (24, 26), "R shin": (26, 28),
}

L_WRIST, R_WRIST = 15, 16
L_FOOT, R_FOOT = 31, 32
L_HEEL, R_HEEL = 29, 30



def load_visibility(npz_path):
    
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    df = df.astype(float)
    vis = [g.sort_values("landmark")["visibility"].values for _, g in df.groupby("frame")]
    frames = df["frame"].unique()
    return np.array(vis), frames



def bone_lengths(seq):
    return {k: np.linalg.norm(seq[:, a] - seq[:, b], axis=1) for k, (a, b) in BONES.items()}


def joint_speed(seq):
    return np.linalg.norm(np.diff(seq, axis=0), axis=2)


def jitter(seq):
    acc = seq[2:] - 2 * seq[1:-1] + seq[:-2]
    return np.linalg.norm(acc, axis=2).mean()


def metrics(seq, name, low=None):
    bl = bone_lengths(seq)
    cv = np.mean([L.std() / L.mean() for L in bl.values()]) * 100
    sp = joint_speed(seq)
    foot = np.minimum(seq[:, L_FOOT, 1], seq[:, R_FOOT, 1])
    hip_y = (seq[:, 23, 1] + seq[:, 24, 1]) / 2
    d = {
        "data": name,
        "jitter (mean |acc|, m/frame^2)": round(float(jitter(seq)), 4),
        "speed spikes (>0.3 m/frame)": int((sp > 0.3).sum()),
        "bone length CV (%)": round(float(cv), 1),
        "lowest foot y: mean": round(float(foot.mean()), 3),
        "lowest foot y: std": round(float(foot.std()), 3),
        "points below ground (y<0)": int((seq[:, :, 1] < -1e-6).sum()),
        "hip y frame-to-frame change (p95, m)": round(float(np.percentile(np.abs(np.diff(hip_y)), 95)), 4),
    }
    if low is not None:   
        acc = np.linalg.norm(seq[2:] - 2 * seq[1:-1] + seq[:-2], axis=2)
        d["jitter of hidden joints (vis<0.5)"] = round(float(acc[low[1:-1]].mean()), 4)
    return d



def fix_low_visibility(seq, vis, thresh=0.5, window=31):
    
    med = median_filter(seq, size=(window, 1, 1), mode="nearest")   # 시간 축으로만 중앙값
    out = seq.copy()
    low = vis < thresh                                              # (T,33) 가려진 점
    out[low] = med[low]
    return out, low


def remove_spikes(seq, thresh=0.3):
    
    out = seq.copy()
    T = len(seq)
    sp = joint_speed(seq)                         # (T-1,33)
    bad = np.zeros((T, 33), dtype=bool)
    bad[1:] |= sp > thresh                        
    bad[:-1] |= sp > thresh                       
    t = np.arange(T)
    for j in range(33):
        ok = ~bad[:, j]
        if ok.sum() < 2:
            continue
        for c in range(3):
            out[~ok, j, c] = np.interp(t[~ok], t[ok], seq[ok, j, c])
    return out, bad


def smooth(seq, window=9, poly=2):
    return savgol_filter(seq, window_length=window, polyorder=poly, axis=0)


CHAIN = [
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),      # 왼팔 -> 왼손
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),      # 오른팔 -> 오른손
    (23, 25), (25, 27), (27, 29), (27, 31),                # 왼다리 -> 왼발
    (24, 26), (26, 28), (28, 30), (28, 32),                # 오른다리 -> 오른발
]


def fix_bone_lengths(seq):
    
    out = seq.copy()
    for p, c in CHAIN:
        vec = seq[:, c] - seq[:, p]                          # 원래 뼈 벡터
        length = np.linalg.norm(vec, axis=1, keepdims=True)
        target = np.median(length)                            
        out[:, c] = out[:, p] + vec / np.maximum(length, 1e-8) * target
    return out


def bonus_pipeline(raw, vis):
    
    visfixed, low = fix_low_visibility(raw, vis)
    despiked, bad = remove_spikes(visfixed)
    fixed = fix_bone_lengths(despiked)
    smoothed = smooth(fixed)
    return create_height_corrected_target(smoothed), bad, low



def draw_skeleton(ax, pts, view="front", color="tab:blue", ground=None):
    h = 0 if view == "front" else 2        # 앞에서 보면 x, 옆에서 보면 z 를 가로축으로
    for a, b in POSE_CONNECTIONS:
        ax.plot([pts[a, h], pts[b, h]], [pts[a, 1], pts[b, 1]], color=color, lw=2)
    ax.scatter(pts[11:, h], pts[11:, 1], s=8, color=color)
    if ground is not None:
        ax.axhline(ground, color="gray", ls="--", lw=1)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])


def fig_problems(raw, vis, out):
    T = len(raw)
    t = np.arange(T) / FPS
    sp = joint_speed(raw)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    ax = axes[0, 0]
    ax.plot(t[1:], sp[:, L_WRIST], lw=0.8, label="L wrist")
    ax.plot(t[1:], sp[:, R_WRIST], lw=0.8, label="R wrist")
    ax.axhline(0.3, color="red", ls="--", lw=1, label="0.3 m/frame")
    ax.set_title("(a) Wrist speed per frame - sudden jumps")
    ax.set_xlabel("time (s)"); ax.set_ylabel("m / frame"); ax.legend()

    ax = axes[0, 1]
    bl = bone_lengths(raw)
    for k in ["L forearm", "R forearm", "L thigh", "R shin"]:
        ax.plot(t, bl[k], lw=0.8, label=k)
    ax.set_title("(b) Bone length should be constant, but changes")
    ax.set_xlabel("time (s)"); ax.set_ylabel("length (m)"); ax.legend()

    ax = axes[1, 0]
    ax.plot(t, raw[:, L_FOOT, 1], lw=0.8, label="L foot y")
    ax.plot(t, raw[:, R_FOOT, 1], lw=0.8, label="R foot y")
    ax.plot(t, (raw[:, 23, 1] + raw[:, 24, 1]) / 2, lw=1.2, label="hip y")
    ax.set_title("(c) Raw y: hip fixed at 0, feet float (no ground)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("y (m)"); ax.legend()

    ax = axes[1, 1]
    ax.bar(np.arange(33), vis.mean(0), color="tab:gray")
    ax.set_title("(d) Mean visibility per landmark (hands/feet low)")
    ax.set_xlabel("landmark index"); ax.set_ylabel("visibility"); ax.set_ylim(0, 1.05)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_before_after(raw, tgt, out, frames=None):
    T = len(raw)
    t = np.arange(T) / FPS
    if frames is None:
        frames = [int(T * r) for r in (0.1, 0.35, 0.6, 0.85)]
    fig = plt.figure(figsize=(14, 8))

    for i, f in enumerate(frames):
        ax = fig.add_subplot(2, len(frames) * 2, 2 * i + 1)
        draw_skeleton(ax, raw[f], "side", "tab:blue", ground=None)
        ax.set_title(f"raw  #{f}", fontsize=9)
        ax.set_ylim(-1.1, 1.0)
        ax = fig.add_subplot(2, len(frames) * 2, 2 * i + 2)
        draw_skeleton(ax, tgt[f], "side", "tab:green", ground=0)
        ax.set_title(f"processed  #{f}", fontsize=9)
        ax.set_ylim(-0.2, 1.9)

    ax = fig.add_subplot(2, 2, 3)
    ax.plot(t, np.minimum(raw[:, L_FOOT, 1], raw[:, R_FOOT, 1]), lw=0.8, label="raw: lower foot y")
    ax.plot(t, np.minimum(tgt[:, L_FOOT, 1], tgt[:, R_FOOT, 1]), lw=1.2, label="processed: lower foot y")
    ax.set_title("Lower foot height: before vs after")
    ax.set_xlabel("time (s)"); ax.set_ylabel("y (m)"); ax.legend()

    ax = fig.add_subplot(2, 2, 4)
    ax.plot(t, (raw[:, 23, 1] + raw[:, 24, 1]) / 2, lw=0.8, label="raw hip y")
    ax.plot(t, (tgt[:, 23, 1] + tgt[:, 24, 1]) / 2, lw=0.8, label="processed hip y")
    ax.set_title("Hip height: before vs after")
    ax.set_xlabel("time (s)"); ax.set_ylabel("y (m)"); ax.legend()

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_bonus(tgt, bonus, vis, out, zoom=None):
    T = len(tgt)
    t = np.arange(T) / FPS
    sp_t = joint_speed(tgt)
    if zoom is None:                          
        c = int(np.argmax(sp_t[:, L_WRIST] + sp_t[:, R_WRIST]))
        zoom = (max(0, c - 60), min(T, c + 60))
    a, b = zoom
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.ravel()

    ax = axes[0]
    ax.plot(t[a:b], tgt[a:b, R_WRIST, 0], lw=1, label="provided post-proc.")
    ax.plot(t[a:b], bonus[a:b, R_WRIST, 0], lw=2, label="bonus")
    ax.set_title("R wrist x (zoom)"); ax.set_xlabel("time (s)"); ax.legend()

    ax = axes[1]
    hip_t = (tgt[:, 23, 1] + tgt[:, 24, 1]) / 2
    hip_b = (bonus[:, 23, 1] + bonus[:, 24, 1]) / 2
    ax.plot(t[a:b], hip_t[a:b], lw=1, label="provided post-proc.")
    ax.plot(t[a:b], hip_b[a:b], lw=2, label="bonus")
    ax.set_title("Hip height (zoom)"); ax.set_xlabel("time (s)"); ax.legend()

    ax = axes[2]
    bl_t, bl_b = bone_lengths(tgt), bone_lengths(bonus)
    names = list(BONES)
    cv_t = [bl_t[k].std() / bl_t[k].mean() * 100 for k in names]
    cv_b = [bl_b[k].std() / bl_b[k].mean() * 100 for k in names]
    x = np.arange(len(names))
    ax.bar(x - 0.2, cv_t, 0.4, label="provided")
    ax.bar(x + 0.2, cv_b, 0.4, label="bonus")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_title("Bone length variation (CV %, lower = better)"); ax.legend()

    w = L_WRIST if vis[:, L_WRIST].mean() < vis[:, R_WRIST].mean() else R_WRIST
    ax = axes[3]
    low = vis[:, w] < 0.5
    ax.fill_between(t, 0, 1, where=low, color="gray", alpha=0.15,
                    transform=ax.get_xaxis_transform(), label="hidden (vis<0.5)")
    ax.plot(t, tgt[:, w, 1], lw=0.8, label="provided post-proc.")
    ax.plot(t, bonus[:, w, 1], lw=1.8, label="bonus")
    side = "L" if w == L_WRIST else "R"
    ax.set_title(f"{side} wrist height - hidden arm should stay still")
    ax.set_xlabel("time (s)"); ax.set_ylabel("y (m)"); ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------
# main
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=None, help="raw_keypoints 안의 .npz 파일 (기본: 첫 번째)")
    parser.add_argument("--play", nargs="?", const="compare", default=None,
                        help="viser 재생: compare(raw vs 후처리) / bonus(후처리 vs 스무딩)")
    parser.add_argument("--unity", action="store_true",
                        help="data/unity_csv 에 raw / 제공 후처리 / 보너스 CSV 3개 저장")
    args = parser.parse_args()

    paths = sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "*.npz")))
    path = args.file or paths[0]
    print(f"File: {os.path.basename(path)}")

    # 1) Data acquisition 결과
    raw = load_raw_keypoints(path)                 # (T,33,3)
    vis, frames = load_visibility(path)
    T = len(raw)
    n_video = int(frames.max()) + 1
    print(f"shape {raw.shape} | {T} frames detected / {n_video} frames in video "
          f"({n_video - T} frames with no person)")

    # 2) 후처리 
    tgt = create_height_corrected_target(raw)

    # 3) Bonus
    bonus, bad, low = bonus_pipeline(raw, vis)
    print(f"[bonus] hidden points (vis<0.5) replaced: {int(low.sum())} | "
          f"spike points removed & interpolated: {int(bad.sum())}")

    # 4) 지표 비교
    table = pd.DataFrame([metrics(raw, "raw", low), metrics(tgt, "provided post-processing", low),
                          metrics(bonus, "bonus (vis+despike+bone+smooth+height)", low)]).set_index("data")
    pd.set_option("display.width", 200)
    print(table.T.to_string())
    table.T.to_csv(os.path.join(OUT_DIR, "metrics.csv"), encoding="utf-8-sig")

    # 5) 그림 저장
    fig_problems(raw, vis, os.path.join(OUT_DIR, "fig1_problems.png"))
    fig_before_after(raw, tgt, os.path.join(OUT_DIR, "fig2_before_after.png"))
    fig_bonus(tgt, bonus, vis, os.path.join(OUT_DIR, "fig3_bonus_smoothing.png"))
    np.save(os.path.join(ROOT, "data", "processed",
                         os.path.basename(path).replace(".npz", "_bonus.npy")), bonus)
    print(f"Saved figures & metrics -> {OUT_DIR}")

    # Unity 용 CSV. 파일 이름 순서 = Unity 의 Select CSV Data 번호
    if args.unity:
        os.makedirs(UNITY_DIR, exist_ok=True)
        for fname, seq in [("A_raw.csv", raw), ("B_provided.csv", tgt), ("C_bonus.csv", bonus)]:
            export_unity_csv(seq, os.path.join(UNITY_DIR, fname))

    # 6) 3D 재생 
    if args.play:
        from utils.viser_test import PoseViser
        vis3d = PoseViser(fps=FPS)
        if args.play == "bonus":
            vis3d.play_two_sequences(tgt, bonus)    
        else:
            vis3d.play_two_sequences(raw, tgt)     


if __name__ == "__main__":
    main()
