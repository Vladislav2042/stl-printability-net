import thingi10k
import os
import shutil
import trimesh

# Инициализация — скачает npz-вариант (~несколько ГБ, но кэшируется)
thingi10k.init()  # если хочешь raw STL — thingi10k.init(variant='raw')

# Папки для наших good/bad
good_dir = "dataset/good"
bad_dir = "dataset/bad"
os.makedirs(good_dir, exist_ok=True)
os.makedirs(bad_dir, exist_ok=True)

count_good = 0
count_bad = 0
max_models = 200  # сколько взять (можно увеличить до 500)

for i, entry in enumerate(thingi10k.dataset()):
    if i >= max_models:
        break

    file_path = entry['file_path']
    file_id = entry['file_id']

    # Проверяем, printable ли (по меткам из датасета или Trimesh)
    try:
        mesh = trimesh.load(file_path)
        is_good = (
            mesh.is_watertight and
            mesh.is_volume and
            mesh.volume > 1e-6 and
            not mesh.is_empty and
            entry.get('non_manifold', False) == False  # если есть метка в entry
        )

        target_dir = good_dir if is_good else bad_dir
        shutil.copy(file_path, os.path.join(target_dir, f"{file_id}.stl"))
        print(f"{file_id} → {'good' if is_good else 'bad'}")

        if is_good:
            count_good += 1
        else:
            count_bad += 1

    except Exception as e:
        print(f"Ошибка {file_id}: {e}")
        # Считаем bad
        shutil.copy(file_path, os.path.join(bad_dir, f"{file_id}.stl"))
        count_bad += 1

print(f"\nИтог: good = {count_good}, bad = {count_bad}")