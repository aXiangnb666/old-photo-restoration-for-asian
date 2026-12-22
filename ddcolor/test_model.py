# test_model.py
import os
import cv2
import torch
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ddcolor import DDColor
from ddcolor.pipeline import build_ddcolor_model, ColorizationPipeline

def main():
    # 配置路径
    model_path = r"basicsr/experiments/train_restoration/models/net_g_20000.pth"
    input_dir = r"<PROJECT_ROOT>\test_demo"
    output_dir = r"<PROJECT_ROOT>\test_results"
    
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载模型 - 参数必须与训练时完全一致
    print("加载模型中...")
    model = build_ddcolor_model(
        DDColor,
        model_path=model_path,
        input_size=224,           # 训练时的 input_size
        model_size='large',       # convnext-l 对应 large
        decoder_type='MultiScaleColorDecoder',
        num_queries=256,          # 训练时的 num_queries
        num_scales=3,             # 训练时的 num_scales
        dec_layers=9,             # 训练时的 dec_layers
        device=device,
    )
    
    pipeline = ColorizationPipeline(model, input_size=224, device=device)
    print("模型加载成功！")
    
    # 处理图片
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = [f for f in os.listdir(input_dir) 
                   if os.path.splitext(f)[1].lower() in image_extensions]
    
    print(f"找到 {len(image_files)} 张图片")
    
    for img_file in image_files:
        input_path = os.path.join(input_dir, img_file)
        output_path = os.path.join(output_dir, f"restored_{img_file}")
        
        print(f"处理: {img_file}")
        img = cv2.imread(input_path)
        if img is None:
            print(f"  无法读取: {img_file}")
            continue
        
        result = pipeline.process(img)
        cv2.imwrite(output_path, result)
        print(f"  保存到: {output_path}")
    
    print(f"\n完成！结果保存在: {output_dir}")

if __name__ == '__main__':
    main()