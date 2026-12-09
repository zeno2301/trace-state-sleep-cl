# CIFAR-100: пилот с общим потолком тензоров буфера

Это исследовательское сравнение на **четырёх** задачах CIFAR-100, не полный benchmark и не равенство полного бюджета. Данные, source verification и ограничения описаны в [CIFAR100_DATA_RU.md](CIFAR100_DATA_RU.md); train экспорт не сверён с официальным архивом, есть дубликаты. Оценка — validation, тестовые изображения не использовались для оценки. Exact-pixel-группировка разбиения не обнаруживает близких дубликатов.

## Протокол

Первые четыре задачи по пять классов, все 100 logits участвуют в argmax; 5 seed 0–4, 80/20 train/validation, split seed 2026, CPU, строгий детерминизм, SimpleCNN hidden=32, lr=0.01, batch=128, одна эпоха, 10 шагов sleep, wake replay и sleep KL 0.5. Одинаковый **потолок выделенных тензоров буфера** 880 000 байт. Raw ER и DER++ combined замораживают encoder после первой задачи; sleep-методы фиксируют encoder по своему правилу при wake replay. Первую задачу encoder обучается. Объём примеров и вычисления различаются, как и время сохранения латентных представлений/logits. Joint в эту таблицу не включён, так как доступ к объединённому train не ограничен потолком буфера.

Команда для `METHOD` ∈ {`er`, `derpp_joint`, `uniform_sleep`, `adaptive`} и `SEED` ∈ {0,1,2,3,4}:

```bash
python train.py --method METHOD --dataset split_cifar100 \
  --cifar100-png-root data/cifar100-images \
  --cifar100-png-manifest docs/cifar100_export_verification.json \
  --task-indices 0 1 2 3 --seed SEED --cpu --strict-determinism \
  --epochs 1 --batch-size 128 --hidden 32 --buffer-budget-bytes 880000 \
  --freeze-encoder --sleep-steps 10 --validation-fraction 0.2 --split-seed 2026 \
  --eval-split validation --wake-replay --sleep-dark 0.5 --dark-loss kl \
  --out-dir results/review_cifar_budget
```

Подставьте конкретные значения и используйте новый каталог при повторении, чтобы не перезаписать результаты. См. также [таблицу без потолка буфера и Joint](CIFAR100_PILOT_RU.md).

## Результаты

Final ACC — средняя validation accuracy четырёх виденных задач после последней; n=5, ± выборочное SD, 95% CI — описательный percentile bootstrap по запускам. При n=5 покрытие ограничено. FLOPs — среднее приближение по подготовке, wake и sleep; evaluation и многие операции исключены.

| Метод | Ёмкость | Выделенные байты тензоров | ACC mean ± SD | 95% CI | FLOPs, среднее |
|---|---:|---:|---:|---:|---:|
| ER frozen | 143 | 879 736 | 0.04660 ± 0.00601 | [0.04110, 0.04990] | 3.856e11 |
| DER++ combined frozen | 138 | 876 576 | 0.05330 ± 0.00608 | [0.05000, 0.05890] | 4.924e11 |
| Uniform sleep + KL | 200 | 879 584 | 0.09990 ± 0.01893 | [0.08380, 0.11210] | 5.600e11 |
| Adaptive + KL | 200 | 879 584 | 0.09990 ± 0.01893 | [0.08380, 0.11210] | 6.006e11 |

[График отдельных запусков и CI](figures/cifar_budget_pilot.png); [график ACC, FLOPs и выделенных байтов](figures/cifar_budget_resource_tradeoffs.png) с [машинным манифестом](results/review_cifar_budget_resources.json). Например, средний оценочный расход adaptive составляет примерно 1.22× расход DER++ combined, несмотря на близкие выделенные тензорные байты; это отношение приблизительных счётчиков, не измерение полного энергопотребления или времени. Потолок не включает модель, optimizer, anchor, Python/RNG, allocator или временные данные. FLOPs приблизительны и существенно различаются. Следовательно, назвать это превосходством при равных полных ресурсах нельзя.

Исследовательское семейство из трёх сравнений: `results/review_cifar_budget_family.json`, вывод `results/review_cifar_budget_comparisons.json`. Adaptive − DER++ combined: средняя парная разность 0.0466, описательный bootstrap CI [0.0310, 0.0603], точный sign-flip p=0.0625, Holm p=0.1875. DER++ combined − ER: 0.0067, CI [0.0007, 0.0128], p=0.125, Holm p=0.25. CI не скорректированы на множественность; при n=5 минимально возможное двустороннее p равно 0.0625. Сравнения не были зарегистрированы заранее и расходятся по FLOPs, числу образцов и реализации replay. Нельзя заключать ни об убедительном превосходстве, ни об эквивалентности из отсутствия значимости.

```bash
python audit_runs.py results/review_cifar_budget --strict --output cifar_budget_audit.json
python compare_family.py results/review_cifar_budget_family.json --output cifar_budget_comparisons.json
python plot_review_results.py results/review_cifar_budget \
  --title 'CIFAR-100 4 tasks: common buffer-tensor ceiling' --output figures/cifar_budget_pilot.png
python plot_resource_tradeoffs.py results/review_cifar_budget \
  --title 'CIFAR-100: four-task buffer-ceiling pilot' \
  --output figures/cifar_budget_resource_tradeoffs.png --summary results/review_cifar_budget_resources.json
```
