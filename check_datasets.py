from pathlib import Path
from collections import Counter

dataset_dir = Path("datasets/NEU-CLS")

classes = [
    "Cr",
    "In",
    "Pa",
    "Ps",
    "Rs",
    "Sc"
]

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

if not dataset_dir.exists():
    raise FileNotFoundError(f"目录不存在：{dataset_dir}")

counts = Counter()
unknown_files = []

for file in dataset_dir.iterdir():
    if not file.is_file() or file.suffix.lower() not in image_extensions:
        continue

    filename = file.stem.lower()

    matched_class = None

    for class_name in classes:
        if filename.startswith(class_name.lower()):
            matched_class = class_name
            break

    if matched_class:
        counts[matched_class] += 1
    else:
        unknown_files.append(file.name)

print("各类别图片数量：")

for class_name in classes:
    print(f"{class_name}: {counts[class_name]} 张")

print("-" * 40)
print(f"图片总数：{sum(counts.values())}")
print(f"无法识别的图片：{len(unknown_files)}")

if unknown_files:
    print("无法识别的文件示例：", unknown_files[:10])

if sum(counts.values()) == 1800 and all(counts[c] == 300 for c in classes):
    print("数据集检查通过！")
else:
    print("数据集检查未通过，请检查文件命名或图片数量。")