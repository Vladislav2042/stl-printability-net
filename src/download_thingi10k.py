import requests
import os
import time

output_dir = "dataset/raw"
os.makedirs(output_dir, exist_ok=True)

# 50 моделей для начала (можно увеличить)
model_ids = list(range(100001, 100051))

for model_id in model_ids:
    url = f"https://ten-thousand-models.appspot.com/files/{model_id}.stl"
    file_path = os.path.join(output_dir, f"{model_id}.stl")

    if os.path.exists(file_path):
        print(f"Уже есть: {model_id}")
        continue

    print(f"Скачиваю {model_id}...")
    try:
        r = requests.get(url, timeout=20)
        if r.status_code == 200:
            with open(file_path, 'wb') as f:
                f.write(r.content)
            print(f"OK: {model_id}")
        else:
            print(f"Не найдено {model_id}")
    except Exception as e:
        print(f"Ошибка {model_id}: {e}")

    time.sleep(1.5)