import os
from PIL import Image, ImageEnhance
import random
import shutil

# 设置你的彩色图片根文件夹路径
input_root = "<LOCAL>/CodeFormer/clear"
output_root = "<LOCAL>/CodeFormer/black"

# 创建输出根文件夹
os.makedirs(output_root, exist_ok=True)

def add_old_style(img):
    """为黑白图片添加一些年代感的微调"""
    # 1. 随机降低对比度，模仿老旧照片的"发灰"效果
    enhancer = ImageEnhance.Contrast(img)
    factor = random.uniform(0.7, 0.95)
    img = enhancer.enhance(factor)
    
    # 2. 模拟泛黄的褐色效果
    if random.random() > 0.6:
        yellow_overlay = Image.new('RGB', img.size, (210, 180, 140))
        img = Image.blend(img, yellow_overlay, alpha=0.15)
    return img

# 统计
total_processed = 0
total_folders = 0

# 遍历所有子文件夹（001, 002, ..., 200）
for folder_name in sorted(os.listdir(input_root)):
    folder_path = os.path.join(input_root, folder_name)
    
    # 只处理文件夹
    if not os.path.isdir(folder_path):
        continue
    
    total_folders += 1
    # 在输出目录中创建对应的子文件夹
    output_folder = os.path.join(output_root, folder_name)
    os.makedirs(output_folder, exist_ok=True)
    
    # 遍历该子文件夹中的所有图片
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            filepath = os.path.join(folder_path, filename)
            try:
                with Image.open(filepath) as img:
                    # 转换为黑白
                    bw_img = img.convert('L').convert('RGB')
                    # 应用年代感微调
                    final_img = add_old_style(bw_img)
                    # 保存到对应的输出子文件夹
                    save_path = os.path.join(output_folder, filename)
                    final_img.save(save_path)
                    total_processed += 1
                    print(f"✅ 已处理: {folder_name}/{filename}")
            except Exception as e:
                print(f"❌ 处理 {folder_name}/{filename} 时出错: {e}")

print("\n" + "="*50)
print(f"📊 处理完成！")
print(f"   处理了 {total_folders} 个子文件夹")
print(f"   处理了 {total_processed} 张图片")
print(f"   输出位置: {output_root}")
print("="*50)