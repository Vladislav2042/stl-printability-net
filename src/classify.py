# classify_thingi.py
# Размечает скачанные модели из Thingi10K на good (printable) / bad (не printable)

import trimesh
import os
import shutil
from tqdm import tqdm  # для красивого прогресс-бара (если не стоит — pip install tqdm)

# Пути (можно изменить)
RAW_DIR = "dataset/raw"
GOOD_DIR = "dataset/good"
BAD_DIR = "dataset/bad"

os.makedirs(GOOD_DIR, exist_ok=True)
os.makedirs(BAD_DIR, exist_ok=True)

# Счётчики
good_count = 0
bad_count = 0
error_count = 0
total_files = 0

# Список файлов для обработки
files = [f for f in os.listdir(RAW_DIR) if f.lower().endswith(('.stl', '.obj'))]
total_files = len(files)

print(f"Найдено файлов для обработки: {total_files}\n")

for filename in tqdm(files, desc="Разметка моделей", unit="model"):
    file_path = os.path.join(RAW_DIR, filename)

    try:
        mesh = trimesh.load(file_path, force='mesh')

        # Критерии "good" модели (printable)
        is_good = (
                mesh.is_watertight  # замкнутая (без дыр)
                and mesh.is_volume  # имеет объём
                and mesh.volume > 1e-6  # объём больше "почти нуля"
                and not mesh.is_empty  # не пустая
                and mesh.is_winding_consistent  # корректная ориентация
                and len(mesh.faces) > 0  # есть хотя бы грани
        )

        # Можно добавить более строгие проверки, если хочешь:
        # and not mesh.contains(np.array([[0,0,0]])) == False  # тест на self-intersection
        # and mesh.area > 1e-4  # минимальная площадь поверхности

        target_dir = GOOD_DIR if is_good else BAD_DIR

        new_path = os.path.join(target_dir, filename)
        shutil.move(file_path, new_path)

        status = "GOOD" if is_good else "BAD"
        print(f"  {filename} → {status}")

        if is_good:
            good_count += 1
        else:
            bad_count += 1

    except Exception as e:
        error_count += 1
        print(f"  ОШИБКА {filename}: {str(e)[:100]}...")
        # перемещаем битые в bad
        bad_path = os.path.join(BAD_DIR, filename)
        try:
            shutil.move(file_path, bad_path)
        except:
            pass

print("\n" + "=" * 60)
print(f"ИТОГ РАЗМЕТКИ ({total_files} файлов):")
print(f"  GOOD (printable):     {good_count:4d} шт.")
print(f"  BAD  (не printable):  {bad_count:4d} шт.")
print(f"  Ошибки загрузки:      {error_count:4d} шт.")
print(f"Папки: good → {GOOD_DIR}")
print(f"       bad  → {BAD_DIR}")
print("=" * 60)