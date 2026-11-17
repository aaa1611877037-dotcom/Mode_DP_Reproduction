from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

# 整理后的数据集
source_dir = Path("datasets/NEU-CLS-organized")

# 划分后的数据集
target_dir = Path("datasets/NEU-CLS-split")

classes = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

image_extensions = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

random_seed = 42

if not source_dir.exists():
    raise FileNotFoundError(f"数据集目录不存在：{source_dir}")

# 清理旧划分结果，避免重复运行产生多余文件
if target_dir.exists():
    shutil.rmtree(target_dir)

for split_name in ["train", "val", "test"]:
    for class_name in classes:
        (target_dir / split_name / class_name).mkdir(
            parents=True,
            exist_ok=True
        )

total_counts = {
    "train": 0,
    "val": 0,
    "test": 0
}

for class_name in classes:

    class_dir = source_dir / class_name

    if not class_dir.exists():
        raise FileNotFoundError(f"类别目录不存在：{class_dir}")

    images = sorted([
        file for file in class_dir.iterdir()
        if file.is_file()
        and file.suffix.lower() in image_extensions
    ])

    if len(images) != 300:
        raise ValueError(
            f"{class_name} 图片数量异常：{len(images)}"
        )

    # 先划分训练集和临时集
    train_images, temp_images = train_test_split(
        images,
        test_size=0.4,
        random_state=random_seed,
        shuffle=True
    )

    # 再将临时集平均划分为验证集和测试集
    val_images, test_images = train_test_split(
        temp_images,
        test_size=0.5,
        random_state=random_seed,
        shuffle=True
    )

    split_data = {
        "train": train_images,
        "val": val_images,
        "test": test_images
    }

    for split_name, image_list in split_data.items():

        for image in image_list:
            destination = (
                target_dir / split_name / class_name / image.name
            )

            shutil.copy2(image, destination)

        total_counts[split_name] += len(image_list)

        print(
            f"{class_name} - {split_name}: "
            f"{len(image_list)} 张"
        )

print("\n" + "=" * 45)
print("数据集划分完成！")

for split_name, count in total_counts.items():
    print(f"{split_name}: {count} 张")

print(f"总计: {sum(total_counts.values())} 张")