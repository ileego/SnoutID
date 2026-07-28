import os
import shutil
import argparse

def organize_dataset(raw_dir, output_dir, train_ratio=0.8):
    train_dir = os.path.join(output_dir, 'train')
    val_dir = os.path.join(output_dir, 'val')
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    
    dog_folders = [f for f in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, f))]
    dog_folders.sort(key=lambda x: int(x))
    
    print(f"发现 {len(dog_folders)} 只狗的数据")
    
    train_count = 0
    val_count = 0
    train_dog_count = 0
    val_dog_count = 0
    
    for i, dog_folder in enumerate(dog_folders):
        src_path = os.path.join(raw_dir, dog_folder)
        images = [f for f in os.listdir(src_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        if len(images) < 2:
            print(f"跳过 {dog_folder}：图片数量不足（{len(images)}张）")
            continue
        
        target_dog_id = f"dog_{i+1:04d}"
        
        if i < int(len(dog_folders) * train_ratio):
            dst_dir = os.path.join(train_dir, target_dog_id)
            train_dog_count += 1
            train_count += len(images)
        else:
            dst_dir = os.path.join(val_dir, target_dog_id)
            val_dog_count += 1
            val_count += len(images)
        
        os.makedirs(dst_dir, exist_ok=True)
        
        for img in images:
            src_img = os.path.join(src_path, img)
            dst_img = os.path.join(dst_dir, img)
            shutil.copy(src_img, dst_img)
    
    print(f"\n整理完成：")
    print(f"  训练集：{train_dog_count} 只狗，{train_count} 张图片")
    print(f"  验证集：{val_dog_count} 只狗，{val_count} 张图片")
    print(f"\n数据已保存到 {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='整理犬鼻纹数据集')
    parser.add_argument('--raw_dir', required=True, help='原始数据集目录（如 dir_train）')
    parser.add_argument('--output_dir', default='../data', help='输出目录')
    parser.add_argument('--train_ratio', type=float, default=0.8, help='训练集比例')
    args = parser.parse_args()
    
    organize_dataset(args.raw_dir, args.output_dir, args.train_ratio)