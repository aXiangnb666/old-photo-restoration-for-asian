# train_restoration.py
import os
import sys

if __name__ == '__main__':
    # 设置GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    
    # 切换到 basicsr 目录运行
    os.chdir('basicsr')
    
    # 设置命令行参数
    sys.argv = [
        'train.py',
        '-opt', '../options/train/train_restoration.yml'
    ]
    
    # 导入并运行训练
    from basicsr.train import train_pipeline
    train_pipeline()