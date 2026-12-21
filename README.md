# 🖼️ 影像處理工具箱 Image Processing Toolbox

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://finalphoto.streamlit.app/)

**🔗 線上執行（免安裝，點開即用）：** https://finalphoto.streamlit.app/

一個可在瀏覽器直接操作的影像處理小程式，使用 Python、OpenCV 與 Streamlit 製作。上傳圖片或使用內建範例，調整參數即可看到處理前後對照，並可下載結果。

> 第一次開啟若顯示「Zzzz」休眠畫面，請按下 **Yes, get this app back up!** 並等待約 30 秒。

---

## ✨ 功能

| 功能 | 說明 |
|---|---|
| 🎨 色彩空間與直方圖 | Original / R / G / B / Y / U / V 切換，同步顯示 0–255 直方圖 |
| 🎚️ 色彩調整滑桿 | 亮度、對比、R/G/B 通道增益、Y/U/V 偏移，即時預覽並可一鍵重設 |
| 🧮 自訂卷積濾波 + PSNR | 自訂任意奇數方陣卷積核（可正規化、加偏移），計算 PSNR / MSE；內建高斯、銳化、浮雕等預設核 |
| ✂️ 邊緣偵測與二值化 | Canny / Sobel / Laplacian；手動、Otsu、自適應二值化 |
| 🔧 形態學運算 | 侵蝕、膨脹、開運算、閉運算、梯度，可調結構元素形狀、大小與迭代次數 |
| 🙂 人臉偵測與馬賽克 | YuNet 偵測人臉並顯示信心度，可選擇框選、馬賽克或高斯模糊 |
| 💧 DCT 數位浮水印 | 以區塊 DCT + QIM 將文字或 Logo 加密後藏入影像，可模擬 JPEG 壓縮與雜訊攻擊並提取，顯示 PSNR 與還原準確度 |

所有功能都有處理前後對照與 PNG 下載；未上傳圖片、檔案損毀、非法卷積核等情況都有提示訊息。

## 📖 操作方式

1. 左側選擇「內建範例圖」或「上傳我的圖片」（PNG / JPG / BMP）。
2. 左側選擇功能。
3. 調整參數，查看對照結果，按「下載處理結果」儲存。

## 📸 執行截圖

**色彩空間與直方圖**

![色彩空間與直方圖](docs/color.jpg)

**色彩調整滑桿**

![色彩調整滑桿](docs/coloradjust.jpg)

**自訂卷積濾波 + PSNR**

![自訂卷積濾波](docs/filter.jpg)

**邊緣偵測**

![邊緣偵測](docs/edge.jpg)

**形態學運算**

![形態學運算](docs/morphology.jpg)

**人臉偵測**

![人臉偵測](docs/face.jpg)

**DCT 數位浮水印**

![DCT 數位浮水印](docs/watermark.jpg)

## 💻 本機執行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 🛠️ 使用技術

Python、Streamlit、OpenCV（headless）、NumPy、Matplotlib。卷積、YUV 轉換、直方圖與 PSNR 為自行以 NumPy 實作。

## 📁 檔案結構

```text
app.py            主程式
requirements.txt  相依套件
assets/           範例圖片（來自 scikit-image 資料集）與人臉偵測模型
docs/             README 使用的截圖
```

## 📚 參考資料

- [OpenCV Zoo：YuNet 人臉偵測模型](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)（MIT 授權）
- [scikit-image 範例圖片](https://scikit-image.org/docs/stable/api/skimage.data.html)：astronaut（NASA，公有領域）、coffee（CC0）