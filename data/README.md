# Набор данных HIGGS

`higgs_sample_10000.csv` — первые 10 000 строк HIGGS, включённые в GitHub-репозиторий для проверки сборки и запуска. Это начало выборки `higgs_1m.csv`, использованной в эксперименте. Заголовка в CSV нет. В каждой строке записаны бинарная метка и 28 числовых признаков. Компактный архив исходников этот CSV не содержит.

Полная выборка `higgs_1m.csv` содержит первые 1 000 000 строк набора. В ней 470 327 строк с меткой `0` и 529 673 строки с меткой `1`. Размер файла — 308 744 488 байт. Файл хранится в репозитории с помощью Git LFS. Для получения данных при клонировании нужен установленный и настроенный Git LFS. Полный архив также доступен в [GitHub Release](https://github.com/ivanchetvergov/supercomp/releases/tag/coursework-final). Если CSV не скачался с Git LFS, его можно восстановить из исходного HDF5:

CSV можно восстановить из корня проекта:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements-data.txt
.venv/bin/python scripts/prepare_data.py --rows 1000000 --output data/higgs_1m.csv
```

Скрипт читает нужные диапазоны HDF5-файла, размещённого в UCI MLPhysics, и сохраняет выбранные строки без изменения порядка.

- [UCI Machine Learning Repository: HIGGS](https://archive.ics.uci.edu/dataset/280/higgs)
- [HDF5-файл в UCI MLPhysics](https://mlphysics.ics.uci.edu/data/higgs/HIGGS.h5)

Лицензия набора — CC BY 4.0.
