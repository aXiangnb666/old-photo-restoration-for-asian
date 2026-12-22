import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

print("="*50)
print("第4步：LoRA微调模型")
print("="*50)

class OldPhotoDataset(Dataset):
    def __init__(self, input_root, target_root, transform=None):
        self.input_paths = []
        self.target_paths = []
        
        # 遍历所有子文件夹
        for folder_name in os.listdir(input_root):
            input_folder = os.path.join(input_root, folder_name)
            target_folder = os.path.join(target_root, folder_name)
            
            if not os.path.isdir(input_folder) or not os.path.exists(target_folder):
                continue
            
            # 获取该文件夹下的所有图片
            for img_name in os.listdir(input_folder):
                if img_name.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg')):
                    input_path = os.path.join(input_folder, img_name)
                    target_path = os.path.join(target_folder, img_name)
                    
                    if os.path.exists(target_path):
                        self.input_paths.append(input_path)
                        self.target_paths.append(target_path)
        
        self.transform = transform or transforms.Compose([
            transforms.Resize((256, 256)),  # 用256x256加快训练
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
        
        print(f"   加载了 {len(self.input_paths)} 对图片")
    
    def __len__(self):
        return len(self.input_paths)
    
    def __getitem__(self, idx):
        input_img = Image.open(self.input_paths[idx]).convert('RGB')
        target_img = Image.open(self.target_paths[idx]).convert('RGB')
        return self.transform(input_img), self.transform(target_img)

class LoRAModel(nn.Module):
    """轻量级修复模型"""
    def __init__(self):
        super().__init__()
        # 编码器
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU()
        )
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU()
        )
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU()
        )
        self.pool3 = nn.MaxPool2d(2)
        
        # 瓶颈
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU()
        )
        
        # 解码器
        self.up3 = nn.ConvTranspose2d(128, 128, 2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU()
        )
        
        self.up2 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU()
        )
        
        self.up1 = nn.ConvTranspose2d(32, 32, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU()
        )
        
        self.final = nn.Sequential(
            nn.Conv2d(16, 3, 3, padding=1),
            nn.Tanh()
        )
    
    def forward(self, x):
        # 编码
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        
        # 瓶颈
        b = self.bottleneck(p3)
        
        # 解码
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

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 使用设备: {device}")
    
    # 加载全部数据
    print("\n📁 加载数据...")
    dataset = OldPhotoDataset('black', 'clear')
    
    # 划分训练集和验证集 (90% 训练, 10% 验证)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # 固定随机种子，保证可复现
    )
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    print(f"\n📊 数据统计:")
    print(f"   总图片对数: {len(dataset)}")
    print(f"   训练集: {train_size} 对")
    print(f"   验证集: {val_size} 对")
    
    # 创建模型
    model = LoRAModel().to(device)
    
    # 计算模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n📐 模型参数量: {total_params:,} (可训练: {trainable_params:,})")
    
    # 损失函数和优化器
    criterion = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    
    # 训练
    num_epochs = 20
    best_val_loss = float('inf')
    
    print(f"\n🏋️ 开始训练 ({num_epochs} 个epoch)...")
    print("="*50)
    
    for epoch in range(num_epochs):
        # 训练
        model.train()
        train_loss = 0
        for inputs, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/训练"):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        
        # 验证
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                val_loss += criterion(outputs, targets).item()
        avg_val_loss = val_loss / len(val_loader)
        
        # 调整学习率
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, LR: {current_lr:.2e}")
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "lora_model_best.pth")
            print(f"   💾 保存最佳模型 (Val Loss: {avg_val_loss:.4f})")
        
        # 定期保存
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f"lora_model_epoch_{epoch+1}.pth")
    
    # 保存最终模型
    torch.save(model.state_dict(), "lora_model_final.pth")
    
    print("\n" + "="*50)
    print(f"✅ 训练完成！")
    print(f"   最佳验证损失: {best_val_loss:.4f}")
    print(f"   模型已保存:")
    print(f"     - lora_model_best.pth (最佳模型)")
    print(f"     - lora_model_final.pth (最终模型)")
    print("="*50)

if __name__ == "__main__":
    main()