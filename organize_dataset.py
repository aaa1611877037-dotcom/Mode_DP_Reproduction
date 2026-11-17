from pathlib import Path
import shutil

# 原始数据目录
source_dir = Path("datasets/NEU-CLS")

# 整理后的数据目录
target_dir = Path("datasets/NEU-CLS-organized")

# 文件名前缀与类别名称的对应关系
class_mapping = {
    "Cr": "crazing",
    "In": "inclusion",
    "Pa": "patches",
    "PS": "pitted_surface",
    "RS": "rolled-in_scale",
    "Sc": "scratches"
}

image_extensions = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

if not source_dir.exists():
    raise FileNotFoundError(f"原始数据目录不存在：{source_dir}")

# 创建类别目录
for class_name in class_mapping.values():
    (target_dir / class_name).mkdir(parents=True, exist_ok=True)

counts = {name: 0 for name in class_mapping.values()}
unknown_files = []

# 遍历原始图片
for file in source_dir.iterdir():

    if not file.is_file():
        continue

    if file.suffix.lower() not in image_extensions:
        continue

    matched_class = None

    for prefix, class_name in class_mapping.items():
        if file.stem.startswith(prefix):
            matched_class = class_name
            break

    if matched_class is None:
        unknown_files.append(file.name)
        continue

    target_file = target_dir / matched_class / file.name

    shutil.copy2(file, target_file)
    counts[matched_class] += 1

print("数据集整理完成！")
print("-" * 40)

for class_name, count in counts.items():
    print(f"{class_name}: {count} 张")

print("-" * 40)
print(f"复制图片总数：{sum(counts.values())}")
print(f"无法识别图片：{len(unknown_files)}")

if unknown_files:
    print("无法识别的文件：", unknown_files[:10])