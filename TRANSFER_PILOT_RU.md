# Пилот переноса на новые перестановки MNIST

Это исследовательская проверка переноса заданной конфигурации на новые последовательности задач, а не полноценное независимое prospective-подтверждение. Архивные результаты репозитория включают Permuted-MNIST с seed 0–4; здесь использованы другие seed 100–104 и задачи с исходными индексами 5–9. Каждый seed генерирует собственную последовательность перестановок, поэтому разброс объединяет влияние инициализации и различий самих задач; методы спарены по одному seed. В отличие от отдельного датасета все перестановки используют те же базовые изображения MNIST. Историческое использование MNIST и старых результатов для настройки контроллера может создавать зависимость; перенос на новые классы, датасеты или потоки этими данными не доказан.

## Процедура

Взяты фиксированные ранее для пилота Split-MNIST конфигурации adaptive и uniform: hidden=64, lr=0.01, batch=128, 1 эпоха, buffer=200, sleep=10, wake replay включён, CPU, строгий режим. Пороги adaptive 0.65 и 0.05 не подбирались на этой серии. Каждая модель обучается с нуля на выбранных пяти задачах по порядку; измеряется final ACC на validation для этих **уже обученных** задач. Это не zero-shot оценка на ещё не изученных классах. Один и тот же стратифицированный split базового официального train 80/20 с split seed 2026 используется для всех перестановок; официальный test в этой серии не оценивался. Другой независимый test/поток необходим для подтверждения.

Команда для методов `uniform_sleep`, `adaptive` и seed 100–104:

```bash
python train.py --method METHOD --dataset permuted_mnist \
  --task-indices 5 6 7 8 9 --seed SEED --cpu --strict-determinism \
  --epochs 1 --batch-size 128 --hidden 64 --buffer-size 200 --sleep-steps 10 \
  --validation-fraction 0.2 --split-seed 2026 --eval-split validation \
  --wake-replay --out-dir results/review_transfer
```

Для повторения укажите другой каталог, чтобы не перезаписать JSON. `METHOD` и `SEED` обозначают значения, а не переменные оболочки. Версии библиотек сохранены в JSON и `requirements-pilot-lock.txt`, hash исходников и состояние git записаны в артефактах; набор данных не включён в репозиторий. Исходный runner этих запусков ещё не учитывал FLOPs preparation/probe, в отличие от текущей версии.

## Результаты

Final ACC — доля верных ответов, усреднённая по пяти задачам после последней; SD — выборочное SD по 5 запускам, CI — описательный 95% percentile bootstrap по запускам (10 000 ресэмплов). Малое n ограничивает надёжность интервала. [График по seed](figures/review_transfer.png) можно воспроизвести скриптом `plot_review_results.py`.

| Метод | n | ACC mean ± SD | 95% CI |
|---|---:|---:|---:|
| Uniform sleep | 5 | 0.56525 ± 0.01279 | [0.55760, 0.57651] |
| Adaptive | 5 | 0.56525 ± 0.01279 | [0.55760, 0.57651] |

На всех 25 этапах adaptive выбрал uniform sleep. Пять разностей ACC adaptive − uniform равны нулю; двусторонний sign-flip p=1, bootstrap CI разности [0, 0]. Совпадение относится только к наблюдаемой метрике и ограниченному набору задач; веса здесь не сравнивались. Не следует интерпретировать p=1 или вырожденный bootstrap-интервал как доказательство универсальной эквивалентности либо non-inferiority.

```bash
python audit_runs.py results/review_transfer --strict --output transfer_audit.json
python compare_runs.py --a 'results/review_transfer/adaptive_permuted_mnist_seed*.json' \
  --b 'results/review_transfer/uniform_sleep_permuted_mnist_seed*.json' \
  --allow-difference method --output transfer_comparison.json
python plot_review_results.py results/review_transfer \
  --title 'New permutations of MNIST: exploratory transfer' --output figures/review_transfer.png
```
