import os
import shutil

print("="*50)
print("第3步：准备训练数据")
print("="*50)

# 路径设置
clear_root = "<LOCAL>/CodeFormer/clear"
black_root = "<LOCAL>/CodeFormer/black"

# 创建训练数据文件夹
train_gt = "<LOCAL>/CodeFormer/training/gt"
train_input = "<LOCAL>/CodeFormer/training/input"

os.makedirs(train_gt, exist_ok=True)
os.makedirs(train_input, exist_ok=True)

total = 0

# 遍历所有子文件夹
for folder_name in sorted(os.listdir(clear_root)):
    clear_folder = os.path.join(clear_root, folder_name)
    black_folder = os.path.join(black_root, folder_name)
    
    if not os.path.isdir(clear_folder) or not os.path.isdir(black_folder):
        continue
    
    # 获取clear文件夹中的所有图片
    for img_name in os.listdir(clear_folder):
        if img_name.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg')):
            clear_path = os.path.join(clear_folder, img_name)
            black_path = os.path.join(black_folder, img_name)
            
            # 检查black文件夹中是否有同名文件
            if os.path.exists(black_path):
                # 直接使用原文件名
                shutil.copy2(clear_path, os.path.join(train_gt, img_name))
                shutil.copy2(black_path, os.path.join(train_input, img_name))
                total += 1
    
    print(f"✅ 已处理文件夹: {folder_name}")

print("\n" + "="*50)
print(f"📊 训练数据准备完成！")
print(f"   配对图片数量: {total} 对")
print(f"   目标文件夹: {train_gt}")
print(f"   输入文件夹: {train_input}")
print("="*50)