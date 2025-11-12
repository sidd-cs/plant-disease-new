"""
Dataset Preparation Script
Helps organize plant disease images into train/val/test splits
"""

import os
import shutil
from pathlib import Path
import random
from sklearn.model_selection import train_test_split

def organize_dataset(source_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Organize dataset into train/val/test folders
    
    Args:
        source_dir: Directory containing class folders with images
        output_dir: Output directory for organized dataset
        train_ratio: Ratio of training data (default: 0.7)
        val_ratio: Ratio of validation data (default: 0.15)
        test_ratio: Ratio of test data (default: 0.15)
    """
    
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Create output directories
    train_dir = output_path / 'train'
    val_dir = output_path / 'val'
    test_dir = output_path / 'test'
    
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all class folders
    class_folders = [d for d in source_path.iterdir() if d.is_dir()]
    
    print(f"Found {len(class_folders)} classes")
    print("Organizing dataset...")
    
    total_images = 0
    
    for class_folder in class_folders:
        class_name = class_folder.name
        
        # Get all images in this class folder
        image_files = list(class_folder.glob('*.jpg')) + \
                     list(class_folder.glob('*.jpeg')) + \
                     list(class_folder.glob('*.png')) + \
                     list(class_folder.glob('*.JPG'))
        
        if len(image_files) == 0:
            print(f"Warning: No images found in {class_name}")
            continue
        
        # Shuffle images
        random.shuffle(image_files)
        
        # Split images
        train_files, temp_files = train_test_split(
            image_files, 
            test_size=(1 - train_ratio), 
            random_state=42
        )
        
        val_files, test_files = train_test_split(
            temp_files,
            test_size=(test_ratio / (val_ratio + test_ratio)),
            random_state=42
        )
        
        # Create class directories in train/val/test
        (train_dir / class_name).mkdir(exist_ok=True)
        (val_dir / class_name).mkdir(exist_ok=True)
        (test_dir / class_name).mkdir(exist_ok=True)
        
        # Copy files
        for img_file in train_files:
            shutil.copy2(img_file, train_dir / class_name / img_file.name)
        
        for img_file in val_files:
            shutil.copy2(img_file, val_dir / class_name / img_file.name)
        
        for img_file in test_files:
            shutil.copy2(img_file, test_dir / class_name / img_file.name)
        
        total_images += len(image_files)
        print(f"{class_name}: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")
    
    print(f"\nDataset organized successfully!")
    print(f"Total images: {total_images}")
    print(f"Output directory: {output_dir}")

def count_images(dataset_dir):
    """Count images in each class"""
    dataset_path = Path(dataset_dir)
    
    if not dataset_path.exists():
        print(f"Directory {dataset_dir} does not exist!")
        return
    
    class_folders = [d for d in dataset_path.iterdir() if d.is_dir()]
    
    print(f"\nImage counts in {dataset_dir}:")
    print("-" * 50)
    
    total = 0
    for class_folder in sorted(class_folders):
        image_files = list(class_folder.glob('*.jpg')) + \
                     list(class_folder.glob('*.jpeg')) + \
                     list(class_folder.glob('*.png')) + \
                     list(class_folder.glob('*.JPG'))
        count = len(image_files)
        total += count
        print(f"{class_folder.name}: {count} images")
    
    print("-" * 50)
    print(f"Total: {total} images")

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python prepare_dataset.py organize <source_dir> <output_dir>")
        print("  python prepare_dataset.py count <dataset_dir>")
        print("\nExample:")
        print("  python prepare_dataset.py organize ./raw_data ./organized_data")
        print("  python prepare_dataset.py count ./organized_data/train")
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == 'organize':
        if len(sys.argv) < 4:
            print("Error: Please provide source and output directories")
            sys.exit(1)
        
        source_dir = sys.argv[2]
        output_dir = sys.argv[3]
        
        if not os.path.exists(source_dir):
            print(f"Error: Source directory '{source_dir}' does not exist!")
            sys.exit(1)
        
        organize_dataset(source_dir, output_dir)
        
    elif command == 'count':
        if len(sys.argv) < 3:
            print("Error: Please provide dataset directory")
            sys.exit(1)
        
        dataset_dir = sys.argv[2]
        count_images(dataset_dir)
    
    else:
        print(f"Unknown command: {command}")
        print("Available commands: organize, count")

