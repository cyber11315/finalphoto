"""影像處理工具箱 (Streamlit)
功能：色彩空間與直方圖 / 色彩調整滑桿 / 自訂卷積濾波+PSNR / 邊緣偵測與二值化 / 形態學 / 人臉偵測與馬賽克 / DCT 數位浮水印
"""
import os
import tempfile
import urllib.request

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

st.set_page_config(page_title="影像處理工具箱", page_icon="🖼️", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
SAMPLES = {"太空人（含人臉）": "sample_astronaut.png", "咖啡杯（無人臉）": "sample_coffee.png"}
ALLOWED = ["png", "jpg", "jpeg", "bmp"]
MAX_SIDE = 1200
MAX_KERNEL = 15
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_URLS = [
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/" + YUNET_FILE,
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET_FILE,
]


# ------------------------------------------------------------ 共用工具
def decode_image(data: bytes):
    """bytes -> RGB uint8；失敗回傳 None。過大影像等比縮小。"""
    raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    if raw.dtype != np.uint8:
        raw = cv2.convertScaleAbs(raw, alpha=255.0 / max(float(raw.max()), 1.0))
    if raw.ndim == 2:
        rgb = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
    elif raw.shape[2] == 4:
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return rgb


def show_pair(before, after, after_caption="處理後", filename="result.png"):
    c1, c2 = st.columns(2)
    c1.image(before, caption="處理前", width="stretch")
    c2.image(after, caption=after_caption, width="stretch")
    download(after, filename)


def download(img, filename):
    bgr = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if ok:
        st.download_button("⬇️ 下載處理結果 (PNG)", buf.tobytes(), file_name=filename, mime="image/png")


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


# ------------------------------------------------------------ 功能 1：色彩空間與直方圖
def rgb_to_yuv(rgb):
    """BT.601 full-range，U/V 加 128 偏移。"""
    f = rgb.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
    v = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
    return [np.clip(c, 0, 255).round().astype(np.uint8) for c in (y, u, v)]


def page_color(img):
    mode = st.radio("顯示模式", ["Original", "R", "G", "B", "Y", "U", "V"], horizontal=True)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = np.arange(256)
    if mode == "Original":
        shown = img
        for i, (c, n) in enumerate(zip(("#d62728", "#2ca02c", "#1f77b4"), "RGB")):
            ax.fill_between(x, np.bincount(img[..., i].ravel(), minlength=256), alpha=0.45, color=c, label=n)
        ax.legend()
    else:
        yuv = rgb_to_yuv(img)
        chans = {"R": img[..., 0], "G": img[..., 1], "B": img[..., 2], "Y": yuv[0], "U": yuv[1], "V": yuv[2]}
        shown = chans[mode]
        ax.bar(x, np.bincount(shown.ravel(), minlength=256), width=1.0, color="#555")
    ax.set_xlim(0, 255)
    ax.set_xlabel("Pixel intensity (0-255)")
    ax.set_ylabel("Pixel count")
    ax.set_title(f"Histogram - {mode}")
    fig.tight_layout()
    c1, c2 = st.columns(2)
    c1.image(shown, caption=mode, width="stretch", clamp=True)
    c2.pyplot(fig)
    plt.close(fig)
    download(shown, f"color_{mode}.png")
    with st.expander("原理說明"):
        st.markdown(
            "- **YUV（BT.601）**：`Y=0.299R+0.587G+0.114B`，`U=-0.1687R-0.3313G+0.5B+128`，"
            "`V=0.5R-0.4187G-0.0813B+128`。Y 是亮度，U/V 是色度，加 128 是為了讓負值能顯示。\n"
            "- **直方圖**：統計 0–255 每個強度的像素數；白色背景會在 255 附近形成尖峰。")


# ------------------------------------------------------------ 功能 2：自訂卷積 + PSNR
PRESETS = {
    "高斯平滑 3×3": "1 2 1\n2 4 2\n1 2 1",
    "平均模糊 3×3": "1 1 1\n1 1 1\n1 1 1",
    "銳化": "0 -1 0\n-1 5 -1\n0 -1 0",
    "Laplacian 邊緣": "-1 -1 -1\n-1 8 -1\n-1 -1 -1",
    "浮雕": "-2 -1 0\n-1 1 1\n0 1 2",
    "Sobel X": "-1 0 1\n-2 0 2\n-1 0 1",
    "恆等": "0 0 0\n0 1 0\n0 0 0",
}


def parse_kernel(text):
    rows = [r for r in (text or "").replace(";", "\n").strip().splitlines() if r.strip()]
    if not rows:
        raise ValueError("卷積核是空的，請輸入矩陣（每列一行，數值以空白或逗號分隔）。")
    try:
        mat = [[float(t) for t in r.replace(",", " ").split()] for r in rows]
    except ValueError:
        raise ValueError("卷積核含有非數值內容，請只輸入數字。")
    if len({len(r) for r in mat}) != 1:
        raise ValueError("各列的元素數量不一致，請輸入完整矩陣。")
    k = np.array(mat, dtype=np.float64)
    h, w = k.shape
    if h != w:
        raise ValueError(f"目前為 {h}×{w} 非方陣，請輸入方陣（如 3×3、5×5）。")
    if h % 2 == 0:
        raise ValueError(f"{h}×{h} 為偶數尺寸，卷積核需為奇數尺寸。")
    if h > MAX_KERNEL:
        raise ValueError(f"卷積核最大支援 {MAX_KERNEL}×{MAX_KERNEL}。")
    if not np.isfinite(k).all():
        raise ValueError("卷積核含有 NaN 或無限大。")
    return k


def convolve2d(img, k):
    """自行實作的 2D 卷積（核旋轉 180°，邊界以 edge 複製）。"""
    p = k.shape[0] // 2
    f = img.astype(np.float32)
    padded = np.pad(f, ((p, p), (p, p), (0, 0)), mode="edge")
    kf = k[::-1, ::-1]
    h, w = f.shape[:2]
    out = np.zeros_like(f)
    for i in range(k.shape[0]):
        for j in range(k.shape[1]):
            if kf[i, j] != 0:
                out += np.float32(kf[i, j]) * padded[i:i + h, j:j + w]
    return out


def page_filter(img):
    name = st.selectbox("預設核（可選）", list(PRESETS), index=0)
    text = st.text_area("卷積核（每列一行，數值以空白或逗號分隔）", PRESETS[name], height=130, key=f"k_{name}")
    c1, c2 = st.columns(2)
    norm = c1.checkbox("正規化（除以核總和）", value=True)
    offset = c2.number_input("輸出偏移量（浮雕可設 128）", value=0.0, step=1.0)
    try:
        k = parse_kernel(text)
    except ValueError as e:
        st.error(str(e))
        return
    if norm:
        s = k.sum()
        if abs(s) < 1e-12:
            st.warning("核的總和為 0（如邊緣/浮雕核），無法正規化，已略過。")
        else:
            k = k / s
    out = np.clip(convolve2d(img, k) + offset, 0, 255).round().astype(np.uint8)
    mse = float(np.mean((img.astype(np.float64) - out.astype(np.float64)) ** 2))
    psnr_txt = "∞ dB（完全相同）" if mse == 0 else f"{10 * np.log10(255.0 ** 2 / mse):.2f} dB"
    m1, m2 = st.columns(2)
    m1.metric("PSNR", psnr_txt)
    m2.metric("MSE", f"{mse:.2f}")
    show_pair(img, out, "濾波後", "filtered.png")
    with st.expander("原理說明"):
        st.markdown(
            "- **卷積**：`g(x,y)=Σ K(i,j)·f(x−i,y−j)`，核先旋轉 180° 再滑動相乘。\n"
            "- **PSNR** `= 10·log10(255² / MSE)`，MSE 為濾波前後的均方誤差；越高代表越接近原圖。\n"
            "- 平滑類濾波 PSNR 較高；邊緣/浮雕類輸出本來就與原圖差異大，PSNR 低是正常的。")


# ------------------------------------------------------------ 功能 3：邊緣偵測與二值化
def binarize(gray, method, thr, block, c):
    if method == "手動閾值":
        _, out = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
        return out, f"閾值 = {thr}"
    if method == "Otsu 自動閾值":
        t, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return out, f"Otsu 自動求得閾值 = {t:.0f}"
    out = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c)
    return out, f"自適應閾值（區塊 {block}、常數 C = {c}）"


def page_edge_binary(img):
    tab1, tab2 = st.tabs(["邊緣偵測", "二值化"])
    gray = to_gray(img)
    with tab1:
        method = st.radio("方法", ["Canny", "Sobel", "Laplacian"], horizontal=True)
        blur = st.slider("前處理高斯模糊核大小（1 = 不模糊）", 1, 11, 3, step=2)
        g = cv2.GaussianBlur(gray, (blur, blur), 0) if blur > 1 else gray
        if method == "Canny":
            lo, hi = st.slider("Canny 低 / 高閾值", 0, 255, (60, 150))
            out = cv2.Canny(g, lo, hi)
        elif method == "Sobel":
            ks = st.select_slider("Sobel 核大小", [3, 5, 7], value=3)
            gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=ks), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=ks)
            mag = cv2.magnitude(gx, gy)
            out = cv2.convertScaleAbs(mag * (255.0 / max(float(mag.max()), 1.0)))
        else:
            out = cv2.convertScaleAbs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
        show_pair(img, out, f"{method} 邊緣", "edges.png")
        with st.expander("原理說明"):
            st.markdown(
                "- **Canny**：高斯平滑 → 計算梯度 → 非極大值抑制 → 雙閾值（高於高閾值為強邊緣，介於兩者且與強邊緣相連者保留）。\n"
                "- **Sobel**：用 3×3 等核分別估計水平與垂直梯度，取梯度大小。\n"
                "- **Laplacian**：二階微分，對雜訊敏感，所以建議先模糊。")
    with tab2:
        method = st.radio("二值化方法", ["手動閾值", "Otsu 自動閾值", "自適應（高斯）"], horizontal=True)
        thr = st.slider("閾值", 0, 255, 127) if method == "手動閾值" else 127
        block, c = 11, 2
        if method == "自適應（高斯）":
            block = st.slider("區塊大小（奇數）", 3, 51, 11, step=2)
            c = st.slider("常數 C", -10, 20, 2)
        out, info = binarize(gray, method, thr, block, c)
        st.caption(info)
        show_pair(img, out, "二值化結果", "binary.png")


# ------------------------------------------------------------ 功能 4：形態學
def page_morph(img):
    gray = to_gray(img)
    c1, c2 = st.columns(2)
    method = c1.radio("先二值化", ["Otsu 自動閾值", "手動閾值"], horizontal=True)
    thr = c2.slider("手動閾值", 0, 255, 127) if method == "手動閾值" else 127
    binary, info = binarize(gray, method, thr, 11, 2)
    inv = st.checkbox("反相（讓前景為白色）", value=False)
    if inv:
        binary = cv2.bitwise_not(binary)
    op = st.selectbox("運算", ["侵蝕 Erosion", "膨脹 Dilation", "開運算 Opening", "閉運算 Closing", "形態學梯度 Gradient"])
    c1, c2, c3 = st.columns(3)
    shape = c1.selectbox("結構元素形狀", ["矩形", "橢圓", "十字"])
    size = c2.slider("結構元素大小（奇數）", 3, 25, 5, step=2)
    iters = c3.slider("迭代次數", 1, 5, 1)
    shp = {"矩形": cv2.MORPH_RECT, "橢圓": cv2.MORPH_ELLIPSE, "十字": cv2.MORPH_CROSS}[shape]
    se = cv2.getStructuringElement(shp, (size, size))
    codes = {"侵蝕 Erosion": cv2.MORPH_ERODE, "膨脹 Dilation": cv2.MORPH_DILATE, "開運算 Opening": cv2.MORPH_OPEN,
             "閉運算 Closing": cv2.MORPH_CLOSE, "形態學梯度 Gradient": cv2.MORPH_GRADIENT}
    out = cv2.morphologyEx(binary, codes[op], se, iterations=iters)
    st.caption(info)
    cols = st.columns(2)
    cols[0].image(binary, caption="二值化（處理前）", width="stretch")
    cols[1].image(out, caption=op, width="stretch")
    download(out, "morphology.png")
    with st.expander("原理說明"):
        st.markdown(
            "- **侵蝕**：前景縮小，可去除小雜點；**膨脹**：前景擴張，可填補細縫。\n"
            "- **開運算** = 先侵蝕後膨脹（去雜點）；**閉運算** = 先膨脹後侵蝕（補破洞）。\n"
            "- **梯度** = 膨脹 − 侵蝕，得到物體輪廓。")


# ------------------------------------------------------------ 功能 5：人臉偵測與馬賽克
@st.cache_resource(show_spinner="首次使用，正在下載人臉偵測模型…")
def yunet_path():
    for d in (ASSETS, tempfile.gettempdir()):
        p = os.path.join(d, YUNET_FILE)
        if os.path.exists(p) and os.path.getsize(p) > 100_000:
            return p
    dst = os.path.join(tempfile.gettempdir(), YUNET_FILE)
    for url in YUNET_URLS:
        try:
            urllib.request.urlretrieve(url, dst)
            if os.path.getsize(dst) > 100_000:
                return dst
            os.remove(dst)
        except Exception:
            continue
    return None


def detect_faces(img, min_conf):
    """回傳 (rows[(x1,y1,x2,y2,conf)], 引擎名稱)；全部失敗回傳 None。"""
    h, w = img.shape[:2]
    path = yunet_path()
    if path and hasattr(cv2, "FaceDetectorYN"):
        det = cv2.FaceDetectorYN.create(path, "", (w, h), float(min_conf), 0.3, 5000)
        _, faces = det.detect(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        rows = []
        for f in (faces if faces is not None else []):
            x, y, fw, fh = f[:4]
            rows.append((max(int(x), 0), max(int(y), 0), min(int(x + fw), w - 1), min(int(y + fh), h - 1), float(f[-1])))
        return rows, "YuNet（輕量級 CNN）"
    data_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
    casc = cv2.CascadeClassifier(os.path.join(data_dir, "haarcascade_frontalface_default.xml"))
    if casc.empty():
        return None
    boxes = casc.detectMultiScale(to_gray(img), 1.1, 6, minSize=(40, 40))
    return [(int(x), int(y), int(x + fw), int(y + fh), None) for (x, y, fw, fh) in boxes], "Haar-Cascade（備援，無信心度）"


def page_face(img):
    c1, c2 = st.columns(2)
    conf = c1.slider("最低信心度門檻", 0.1, 0.95, 0.6, step=0.05)
    mode = c2.radio("呈現方式", ["框選", "馬賽克", "高斯模糊"], horizontal=True)
    block = st.slider("馬賽克 / 模糊強度", 4, 40, 15) if mode != "框選" else 15
    res = detect_faces(img, conf)
    if res is None:
        st.error("找不到可用的人臉偵測模型，請稍後重試。")
        return
    rows, engine = res
    out = img.copy()
    for i, (x1, y1, x2, y2, c) in enumerate(rows, 1):
        if x2 <= x1 or y2 <= y1:
            continue
        roi = out[y1:y2, x1:x2]
        if mode == "馬賽克":
            small = cv2.resize(roi, (max((x2 - x1) // block, 1), max((y2 - y1) // block, 1)), interpolation=cv2.INTER_LINEAR)
            out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        elif mode == "高斯模糊":
            kk = block * 2 + 1
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (kk, kk), 0)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), max(2, img.shape[1] // 300))
            label = f"#{i}" + (f" {c:.2f}" if c is not None else "")
            cv2.putText(out, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, img.shape[1] / 1000), (0, 255, 0), 2)
    st.subheader(f"偵測到 {len(rows)} 張人臉")
    st.caption(f"引擎：{engine}")
    if not rows:
        st.info("未偵測到人臉，可嘗試調低信心度門檻或更換影像。")
    show_pair(img, out, mode, "faces.png")
    if rows:
        st.dataframe([{"#": i, "x": x1, "y": y1, "寬": x2 - x1, "高": y2 - y1, "信心度": None if c is None else round(c, 3)}
                      for i, (x1, y1, x2, y2, c) in enumerate(rows, 1)], hide_index=True)
    with st.expander("原理說明"):
        st.markdown(
            "- **YuNet**：輕量級卷積神經網路，直接輸出人臉框與信心度，對傾斜與小臉較穩健。\n"
            "- **馬賽克**：把人臉區域縮小再以最近鄰放大，得到方塊效果，可用於隱私遮蔽。\n"
            "- 若模型無法載入，退回 Haar-Cascade（沒有真正的信心度）。")



# ------------------------------------------------------------ 功能：色彩調整滑桿
COLOR_DEFAULTS = {"ca_bright": 0, "ca_contrast": 1.0, "ca_r": 1.0, "ca_g": 1.0, "ca_b": 1.0, "ca_y": 0, "ca_u": 0, "ca_v": 0}


def rgb_to_yuv_f(f):
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
    v = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
    return y, u, v


def yuv_to_rgb_f(y, u, v):
    r = y + 1.402 * (v - 128)
    g = y - 0.344136 * (u - 128) - 0.714136 * (v - 128)
    b = y + 1.772 * (u - 128)
    return np.stack([r, g, b], axis=-1)


def adjust_colors(img, bright, contrast, gr, gg, gb, dy, du, dv):
    """順序：RGB 通道增益 -> 對比/亮度 -> YUV 偏移。"""
    f = img.astype(np.float32) * np.array([gr, gg, gb], dtype=np.float32)
    f = np.clip((f - 128.0) * contrast + 128.0 + bright, 0, 255)
    y, u, v = rgb_to_yuv_f(f)
    out = yuv_to_rgb_f(y + dy, u + du, v + dv)
    return np.clip(out, 0, 255).round().astype(np.uint8)


def _reset_color():
    for k, v in COLOR_DEFAULTS.items():
        st.session_state[k] = v


def page_color_adjust(img):
    for k, v in COLOR_DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.markdown("**1. 色彩調整參數滑桿**")
    c1, c2, c3 = st.columns(3)
    bright = c1.slider("亮度 (Bright)", -100, 100, key="ca_bright")
    contrast = c2.slider("對比 (Contrast)", 0.0, 3.0, step=0.05, key="ca_contrast")
    c3.write("")
    c3.button("↩️ 全部重設", on_click=_reset_color)
    c1, c2, c3 = st.columns(3)
    gr = c1.slider("紅通道增益", 0.0, 2.0, step=0.05, key="ca_r")
    gg = c2.slider("綠通道增益", 0.0, 2.0, step=0.05, key="ca_g")
    gb = c3.slider("藍通道增益", 0.0, 2.0, step=0.05, key="ca_b")
    c1, c2, c3 = st.columns(3)
    dy = c1.slider("Y 亮度偏移", -100, 100, key="ca_y")
    du = c2.slider("U 色度偏移", -100, 100, key="ca_u")
    dv = c3.slider("V 色度偏移", -100, 100, key="ca_v")
    out = adjust_colors(img, bright, contrast, gr, gg, gb, dy, du, dv)
    show_pair(img, out, "調整後", "color_adjusted.png")
    with st.expander("原理說明"):
        st.markdown(
            "- **處理順序**：RGB 各通道增益 → 對比與亮度 → 轉成 YUV 後加上 Y/U/V 偏移 → 轉回 RGB。\n"
            "- **對比 / 亮度**：`out = (in − 128) × 對比 + 128 + 亮度`，以 128 為中心拉伸或壓縮強度。\n"
            "- **YUV 偏移**：Y 偏移等同調整亮度；U 偏移讓影像偏黃/偏藍，V 偏移讓影像偏青/偏紅，"
            "因為 U、V 只改變色度，不會改變亮度。\n"
            "- 結果超出 0–255 的部分會被截斷（clip）。")


# ------------------------------------------------------------ 功能：DCT 數位浮水印
def _dct_matrix(n=8):
    k = np.arange(n)
    m = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    m[0, :] = np.sqrt(1.0 / n)
    return m


DCT_M = _dct_matrix()


def block_dct(gray):
    h, w = gray.shape
    b = gray.astype(np.float64).reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    return DCT_M @ b @ DCT_M.T


def block_idct(c):
    b = DCT_M.T @ c @ DCT_M
    nbi, nbj = b.shape[:2]
    return b.transpose(0, 2, 1, 3).reshape(nbi * 8, nbj * 8)


def spectrum_image(c):
    nbi, nbj = c.shape[:2]
    m = np.log1p(np.abs(c)).transpose(0, 2, 1, 3).reshape(nbi * 8, nbj * 8)
    return (255 * m / max(float(m.max()), 1e-6)).astype(np.uint8)


def prepare_cover(img, max_side=640):
    gray = to_gray(img)
    h, w = gray.shape
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    return gray[: h // 8 * 8, : w // 8 * 8]


def make_logo_bits(text, upload_bytes, lh, lw):
    """回傳 0/1 的浮水印位元矩陣，尺寸 (lh, lw)。"""
    if upload_bytes is not None:
        g = cv2.imdecode(np.frombuffer(upload_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise ValueError("Logo 圖片無法解碼，請換一張。")
        g = cv2.resize(g, (lw, lh), interpolation=cv2.INTER_AREA)
        _, b = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return (1 - b if b.mean() > 0.5 else b).astype(np.uint8)  # 假設 Logo 為少數像素
    text = (text or "").strip()
    if not text:
        raise ValueError("請輸入浮水印文字。")
    canvas = np.zeros((lh, lw), np.uint8)
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 1.0, 2)
    scale = min(0.85 * lw / tw, 0.6 * lh / th)
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    cv2.putText(canvas, text, ((lw - tw) // 2, (lh + th) // 2), font, scale, 255, thick, cv2.LINE_AA)
    return (canvas > 127).astype(np.uint8)


def _keystream(key, shape):
    return np.random.default_rng(int(key)).integers(0, 2, size=shape, dtype=np.uint8)


def embed_watermark(cover, bits, key, delta, iters=6):
    """每個 8x8 區塊的 DCT 係數 (u,v∈1..4) 以 QIM 嵌入 16 個位元。
    因為輸出要取整數並截斷到 0–255（純黑/純白區域會被截斷而破壞係數），
    所以重複「量化 → 反轉換 → 取整截斷」數次，讓嵌入值收斂。"""
    h, w = cover.shape
    nbi, nbj = h // 8, w // 8
    scrambled = bits ^ _keystream(key, bits.shape)
    b = scrambled.reshape(nbi, 4, nbj, 4).transpose(0, 2, 1, 3).astype(np.float64)
    c0 = block_dct(cover.astype(np.float64) - 128.0)
    g = cover.copy()
    for _ in range(iters):
        c = block_dct(g.astype(np.float64) - 128.0)
        sub = c[:, :, 1:5, 1:5]
        c[:, :, 1:5, 1:5] = np.round((sub - b * delta / 2) / delta) * delta + b * delta / 2
        g = np.clip(block_idct(c) + 128.0, 0, 255).round().astype(np.uint8)
    c_emb = block_dct(g.astype(np.float64) - 128.0)
    return g, c0, c_emb


def extract_watermark(g, key, delta, shape):
    c = block_dct(g.astype(np.float64) - 128.0)
    sub = c[:, :, 1:5, 1:5]
    d0 = np.abs(sub - np.round(sub / delta) * delta)
    d1 = np.abs(sub - (np.round((sub - delta / 2) / delta) * delta + delta / 2))
    bit = (d1 < d0).astype(np.uint8)
    nbi, nbj = bit.shape[:2]
    bits = bit.transpose(0, 2, 1, 3).reshape(nbi * 4, nbj * 4)
    return bits ^ _keystream(key, shape), c


def attack_image(g, kind, param):
    if kind == "JPEG 壓縮":
        ok, buf = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, int(param)])
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if kind == "高斯雜訊":
        noise = np.random.default_rng(0).normal(0, param, g.shape)
        return np.clip(g.astype(np.float64) + noise, 0, 255).round().astype(np.uint8)
    return g


def page_watermark(img):
    cover = prepare_cover(img)
    h, w = cover.shape
    if min(h, w) < 64:
        st.warning("影像太小（短邊需至少 64 px），請換一張較大的圖片。")
        return
    lh, lw = h // 2, w // 2
    c1, c2 = st.columns(2)
    mode = c1.radio("浮水印來源", ["輸入文字（英數）", "上傳 Logo 圖片"], horizontal=True)
    up = None
    text = "ISU"
    if mode == "輸入文字（英數）":
        text = c2.text_input("浮水印文字", "ISU", max_chars=8)
    else:
        f = c2.file_uploader("Logo 圖片（深色圖案、淺色背景為佳）", type=ALLOWED, key="logo_up")
        if f is None:
            st.info("請上傳 Logo 圖片，或切換成「輸入文字」。")
            return
        up = f.getvalue()
    c1, c2, c3 = st.columns(3)
    delta = c1.slider("嵌入強度 Δ（越大越耐攻擊，畫質越差）", 10, 100, 40, step=5)
    key_e = c2.number_input("加密金鑰（嵌入）", value=2026, step=1)
    key_x = c3.number_input("解密金鑰（提取）", value=2026, step=1)
    c1, c2 = st.columns(2)
    kind = c1.selectbox("攻擊測試（模擬傳輸後的破壞）", ["無", "JPEG 壓縮", "高斯雜訊"])
    param = 0
    if kind == "JPEG 壓縮":
        param = c2.slider("JPEG 品質", 10, 100, 80)
    elif kind == "高斯雜訊":
        param = c2.slider("雜訊標準差 σ", 1, 30, 5)
    try:
        bits = make_logo_bits(text, up, lh, lw)
    except ValueError as e:
        st.error(str(e))
        return
    g, c_orig, c_emb = embed_watermark(cover, bits, key_e, delta)
    mse = float(np.mean((cover.astype(np.float64) - g.astype(np.float64)) ** 2))
    psnr = float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
    g_atk = attack_image(g, kind, param)
    got, _ = extract_watermark(g_atk, key_x, delta, bits.shape)
    acc = float(np.mean(got == bits) * 100)
    m1, m2 = st.columns(2)
    m1.metric("嵌入後影像與原圖的 PSNR", "∞ dB" if np.isinf(psnr) else f"{psnr:.2f} dB")
    m2.metric("提取浮水印的還原準確度", f"{acc:.2f} %")
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.2))
    panels = [("1. f(x,y) Source (%dx%d)" % (w, h), cover), ("2. F(u,v) Block DCT Spectrum", spectrum_image(c_orig)),
              ("3. w(x,y) Logo (%dx%d)" % (lw, lh), bits * 255), ("6. g(x,y) Image with Logo", g),
              ("5. G(u,v) Embedded DCT Spectrum", spectrum_image(c_emb)), ("4. Extracted & Decrypted Logo", got * 255)]
    for ax, (t, im) in zip(axs.ravel(), [panels[0], panels[1], panels[2], panels[3], panels[4], panels[5]]):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    if key_e != key_x:
        st.caption("⚠️ 解密金鑰與加密金鑰不同，提取結果會是雜訊，可用來示範金鑰的作用。")
    download(g_atk if kind != "無" else g, "watermarked.png")
    with st.expander("原理說明"):
        st.markdown(
            "- **區塊 DCT**：把灰階影像切成 8×8 區塊，每塊做二維離散餘弦轉換（DCT），得到頻率係數。\n"
            "- **嵌入**：浮水印縮成原圖一半大小的黑白圖（每個 8×8 區塊剛好嵌入 4×4 = 16 位元）。"
            "先用金鑰產生的偽隨機位元做 XOR 加密，再用 **QIM（量化索引調變）** 把位元藏進區塊中低頻係數 (u,v ∈ 1..4)："
            "位元 0 量化到 Δ 的整數倍，位元 1 量化到整數倍再偏移 Δ/2。\n"
            "- **提取**：對影像重新做區塊 DCT，判斷每個係數較接近哪一組量化點，得到位元後以同樣金鑰 XOR 解密。\n"
            "- **評估**：PSNR 衡量嵌入造成的畫質損失；還原準確度 = 提取位元與原浮水印相同的比例。"
            "Δ 越大越耐 JPEG 與雜訊攻擊，但 PSNR 越低。")


# ------------------------------------------------------------ 主程式
PAGES = {
    "🎨 色彩空間與直方圖": page_color,
    "🎚️ 色彩調整滑桿": page_color_adjust,
    "🧮 自訂卷積濾波 + PSNR": page_filter,
    "✂️ 邊緣偵測與二值化": page_edge_binary,
    "🔧 形態學運算": page_morph,
    "🙂 人臉偵測與馬賽克": page_face,
    "💧 DCT 數位浮水印": page_watermark,
}


def main():
    st.title("🖼️ 影像處理工具箱")
    st.write("上傳一張圖片（或使用內建範例），在左側選擇功能，調整參數即可看到處理前後對照，並可下載結果。")
    with st.sidebar:
        st.header("1. 選擇影像")
        src = st.radio("來源", ["內建範例圖", "上傳我的圖片"], key="src")
        img = None
        if src == "內建範例圖":
            name = st.selectbox("範例圖", list(SAMPLES), key="sample")
            path = next((p for p in (os.path.join(ASSETS, SAMPLES[name]), os.path.join(HERE, SAMPLES[name]))
                         if os.path.exists(p)), None)
            if path is None:
                st.error(f"找不到範例圖 {SAMPLES[name]}。請確認 GitHub 上有 assets 資料夾與範例圖，或改用「上傳我的圖片」。")
            else:
                with open(path, "rb") as f:
                    img = decode_image(f.read())
        else:
            up = st.file_uploader("PNG / JPG / BMP", type=ALLOWED, key="upload")
            if up is not None:
                img = decode_image(up.getvalue())
                if img is None:
                    st.error("檔案無法解碼，可能已損毀，請換一張圖片。")
        st.header("2. 選擇功能")
        page = st.radio("功能", list(PAGES), key="func", label_visibility="collapsed")
    if img is None:
        st.info("👈 請先在左側上傳圖片，或切換到「內建範例圖」。")
        return
    h, w = img.shape[:2]
    st.caption(f"目前影像：{w} × {h} 像素（長邊超過 {MAX_SIDE}px 會自動縮小）")
    st.header(page)
    try:
        PAGES[page](img)
    except Exception as e:  # 最後防線：顯示訊息而不是整頁崩潰
        st.error(f"處理時發生錯誤：{e}")


main()