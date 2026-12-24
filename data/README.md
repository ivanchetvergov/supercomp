# Набор данных HIGGS

`higgs_1m.csv` — первые 1 000 000 строк набора HIGGS. В каждой строке записаны бинарная метка и 28 числовых признаков. Заголовка в CSV нет. В выборке 470 327 строк с меткой `0` и 529 673 строки с меткой `1`. Размер файла — 308 744 488 байт.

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
