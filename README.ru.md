[English](README.md) | **Русский**

# Классификатор технологичности печати STL-моделей (PointNet)

Нейросетевая проверка того, можно ли действительно изготовить 3D-модель: сеть получает сетку (файл
`.stl`) и предсказывает **пригодна / непригодна для печати** в смысле аддитивного производства — то есть
является ли деталь корректным, изготавливаемым телом, а не повреждённой оболочкой.

Конвейер: `.stl` → облако точек поверхности (2048 точек) → PointNet → бинарная метка. Обученный
чекпойнт включён в репозиторий, поэтому собственные модели можно классифицировать сразу.

Университетский курсовой проект / хобби-проект, приведённый в порядок для публикации. Комментарии в коде —
на русском (как в оригинале); данный файл — перевод README на русский.

## Зачем

Прежде чем деталь отправится на принтер или в механический цех, она должна быть *замкнутым, многообразным
телом с положительным объёмом*. Стандартные проверки (`mesh.is_watertight`, `mesh.is_volume`) необходимы,
но недостаточны — они пропускают геометрию, которая технически замкнута, но не может быть изготовлена
(самопересечения, вырожденные грани, стенки нулевой толщины). Этот проект учится распознавать такие случаи
на примерах вместо того, чтобы перечислять их вручную, — это тот вид отсеивания, который экономит печать
или фрезерную операцию.

## Модель

`src/train_pointnet.py` реализует PointNet для классификации:

```
input (3, 2048) → conv 64 → conv 128 → conv 1024 → global max-pool
                → fc 512 → fc 256 → fc 2
```

с пакетной нормализацией в каждом блоке. Обучение: Adam, `lr = 1e-3`, batch 16, 20 эпох — рассчитано на
запуск на ноутбуке/CPU, `num_workers = 0` из-за Windows.

Сэмплирование точек (`load_and_prepare`): `trimesh.sample.sample_surface(mesh, 2048)`, затем центрирование
по среднему облака точек и масштабирование по максимальной абсолютной координате, что даёт вход,
инвариантный к сдвигу и масштабу.

## Набор данных

Построен на основе **Thingi10K**: всего 7 844 модели — **5 976 пригодных для печати** (`good/`) и
**1 868 непригодных** (`bad/`).

Сами модели (~29 GB) **не** версионируются в этом репозитории. Восстановить их можно так:

```bash
python src/get_thingi10k.py       # Thingi10K API, npz variant
python src/download_thingi.py     # direct STL download by id (small batches)
python src/classify.py            # sorts dataset/raw into dataset/good and dataset/bad
```

`src/classify.py` выполняет разметку: загружает каждую исходную сетку через Trimesh, проверяет
замкнутость, объём и корректность граней и перемещает файл в соответствующую папку.

## Структура репозитория

```
stl-printability-net/
├─ src/
│  ├─ train_pointnet.py      # PointNet definition + training loop
│  ├─ classify.py            # raw Thingi10K models -> good/bad labels
│  ├─ get_thingi10k.py       # dataset download through the Thingi10K API
│  ├─ download_thingi10k.py  # direct download by model id
│  ├─ predict_custom.py      # run the trained checkpoint on your own STLs
│  ├─ sanity_check.py        # library versions, CUDA availability, loader smoke test
│  └─ cuda_check.py          # one-liner GPU check
├─ weights/
│  └─ pointnet_printable.pth # trained checkpoint (~3 MB)
├─ test_models/              # sample STLs: mustang, navesita, var-3-10
└─ requirements.txt
```

## Быстрый старт

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Классифицируйте свои модели с помощью включённого чекпойнта (запускайте из корня репозитория, чтобы пути
`test_models/` и `weights/` разрешались):

```bash
python src\predict_custom.py
```

Проверьте, что окружение в порядке (версии, CUDA, загрузчик):

```bash
python src\sanity_check.py
```

Переобучение с нуля:

```bash
python src\get_thingi10k.py
python src\classify.py
python src\train_pointnet.py
```

## Замечания и ограничения

* PointNet работает с сэмплированным облаком точек, поэтому очень тонкие элементы могут быть упущены при
  2048 точках.
* Метки получены из геометрических эвристик, применённых к сеткам Thingi10K, а не из реальных результатов
  печати, — модель наследует эти эвристики как эталонные значения.
* Только бинарная классификация; нет оценки того, *почему* модель непригодна для печати (для этого
  потребовалась бы сегментация или отдельная голова восстановления).

## Стек

Python 3.10+ · PyTorch · Trimesh · Open3D · NumPy · tqdm
