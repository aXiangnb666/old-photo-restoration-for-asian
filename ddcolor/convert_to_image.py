import numpy as np
import cv2

# ======================
# 1. 读取模型输出
# ======================
ab = np.load("result.npy")   # (2, H, W)

ab = ab.transpose(1, 2, 0)    # → (H, W, 2)

# ======================
# 2. 读取原图（必须同一张）
# ======================
img = cv2.imread(r"<PROJECT_ROOT>\datasets\restoration_data\test\input\000003.jpg")

img = cv2.resize(img, (256, 256))

# 转 LAB
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

L = lab[:, :, 0]

# ======================
# 3. 合成 LAB
# ======================
lab_out = np.zeros((256, 256, 3), dtype=np.float32)

lab_out[:, :, 0] = L
lab_out[:, :, 1:] = ab

lab_out = np.clip(lab_out, 0, 255).astype(np.uint8)

# ======================
# 4. 转 RGB
# ======================
result = cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR)

cv2.imwrite("result.jpg", result)

print("完成：result.jpg")