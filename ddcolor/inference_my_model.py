import torch
import cv2
import numpy as np
from basicsr.archs.ddcolor_arch import DDColor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DDColor(
    encoder_name="convnext-l",
    encoder_from_pretrain=False,
    decoder_name="MultiScaleColorDecoder",
    num_queries=100,
    num_scales=3,
    dec_layers=9,
    last_norm="Spectral",
    num_output_channels=2,
    do_normalize=False
).to(device)

ckpt = torch.load(
    "basicsr/experiments/train_restoration/models/net_g_20000.pth",
    map_location=device
)

model.load_state_dict(ckpt["params"] if "params" in ckpt else ckpt)
model.eval()

print("模型加载成功")

# ======================
# RGB输入（关键修复）
# ======================
img_path = r"<PROJECT_ROOT>\datasets\restoration_data\test\input\000003.jpg"

img = cv2.imread(img_path)

if img is None:
    raise Exception("图片路径错误")

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (256, 256))

img = img.astype(np.float32) / 255.0
img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)

# ======================
# 推理
# ======================
with torch.no_grad():
    out = model(img)

out = out[0].cpu().numpy()

np.save("result.npy", out)

print("完成：result.npy")