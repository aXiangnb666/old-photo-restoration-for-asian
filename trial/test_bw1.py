import torch
import os
import numpy as np
from PIL import Image
from torchvision import transforms

print("="*50)
print("测试黑白图片: bw1.jpg")
print("="*50)

# 你的图片路径
YOUR_IMAGE_PATH = "<LOCAL>/bw1.jpg"
OUTPUT_PATH = "<LOCAL>/bw1_restored.jpg"

# 检查文件
if not os.path.exists(YOUR_IMAGE_PATH):
    print(f"❌ 找不到图片: {YOUR_IMAGE_PATH}")
    exit()
print(f"✅ 找到图片: bw1.jpg")

# 模型定义
class LoRAModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, 3, padding=1), torch.nn.BatchNorm2d(32), torch.nn.ReLU(),
            torch.nn.Conv2d(32, 32, 3, padding=1), torch.nn.BatchNorm2d(32), torch.nn.ReLU()
        )
        self.pool1 = torch.nn.MaxPool2d(2)
        self.enc2 = torch.nn.Sequential(
            torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.BatchNorm2d(64), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 64, 3, padding=1), torch.nn.BatchNorm2d(64), torch.nn.ReLU()
        )
        self.pool2 = torch.nn.MaxPool2d(2)
        self.enc3 = torch.nn.Sequential(
            torch.nn.Conv2d(64, 128, 3, padding=1), torch.nn.BatchNorm2d(128), torch.nn.ReLU(),
            torch.nn.Conv2d(128, 128, 3, padding=1), torch.nn.BatchNorm2d(128), torch.nn.ReLU()
        )
        self.pool3 = torch.nn.MaxPool2d(2)
        self.bottleneck = torch.nn.Sequential(
            torch.nn.Conv2d(128, 256, 3, padding=1), torch.nn.BatchNorm2d(256), torch.nn.ReLU(),
            torch.nn.Conv2d(256, 128, 3, padding=1), torch.nn.BatchNorm2d(128), torch.nn.ReLU()
        )
        self.up3 = torch.nn.ConvTranspose2d(128, 128, 2, stride=2)
        self.dec3 = torch.nn.Sequential(
            torch.nn.Conv2d(256, 128, 3, padding=1), torch.nn.BatchNorm2d(128), torch.nn.ReLU(),
            torch.nn.Conv2d(128, 64, 3, padding=1), torch.nn.BatchNorm2d(64), torch.nn.ReLU()
        )
        self.up2 = torch.nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.dec2 = torch.nn.Sequential(
            torch.nn.Conv2d(128, 64, 3, padding=1), torch.nn.BatchNorm2d(64), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 32, 3, padding=1), torch.nn.BatchNorm2d(32), torch.nn.ReLU()
        )
        self.up1 = torch.nn.ConvTranspose2d(32, 32, 2, stride=2)
        self.dec1 = torch.nn.Sequential(
            torch.nn.Conv2d(64, 32, 3, padding=1), torch.nn.BatchNorm2d(32), torch.nn.ReLU(),
            torch.nn.Conv2d(32, 16, 3, padding=1), torch.nn.BatchNorm2d(16), torch.nn.ReLU()
        )
        self.final = torch.nn.Sequential(
            torch.nn.Conv2d(16, 3, 3, padding=1),
            torch.nn.Tanh()
        )
    
    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        b = self.bottleneck(p3)
        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        return self.final(d1)

# 加载模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

model = LoRAModel().to(device)

if os.path.exists('lora_model_best.pth'):
    model.load_state_dict(torch.load('lora_model_best.pth', map_location=device))
    print("✅ 已加载微调模型")
else:
    print("❌ 找不到 lora_model_best.pth")
    print("请确保在 CodeFormer 文件夹下运行")
    exit()

model.eval()

# 预处理
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# 读取并处理
print(f"\n📷 正在处理 bw1.jpg ...")
input_img = Image.open(YOUR_IMAGE_PATH).convert('RGB')
print(f"   原始尺寸: {input_img.size}")

input_tensor = transform(input_img).unsqueeze(0).to(device)

# 推理
with torch.no_grad():
    output_tensor = model(input_tensor)

# 转换回图片
output_img = output_tensor.squeeze(0).cpu().permute(1, 2, 0).numpy()
output_img = (output_img * 0.5 + 0.5) * 255
output_img = output_img.clip(0, 255).astype(np.uint8)

# 保存结果
Image.fromarray(output_img).save(OUTPUT_PATH)
print(f"\n✅ 修复完成！")
print(f"   输出位置: <LOCAL>/bw1_restored.jpg")

# 保存输入对比图
input_img.resize((256, 256)).save("<LOCAL>/bw1_input.jpg")
print(f"   输入备份: <LOCAL>/bw1_input.jpg")

print("\n" + "="*50)
print("请打开桌面查看效果：")
print("  📸 bw1.jpg - 原始黑白图片")
print("  🎨 bw1_restored.jpg - AI修复后的彩色图片")
print("  📊 bw1_input.jpg - 缩放后的输入")
print("="*50)