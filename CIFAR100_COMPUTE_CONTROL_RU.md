# CIFAR-100: исследовательский контроль приближённых вычислений

## Статус и область

Выполнены **пять новых запусков** DER++ combined, seed 0–4, на четырёх задачах CIFAR-100. Использованы только доступные данные и код проекта. До новых запусков записан [план](docs/cifar100_compute_control_protocol.md), но после просмотра предыдущих результатов: это **не preregistration и не независимая подтверждающая проверка**. Validation split уже использовался. PNG train не аутентифицирован оригинальным train; test не оценивался. См. [ограничения данных](CIFAR100_DATA_RU.md).

От [пилота с потолком буфера](CIFAR100_BUDGET_PILOT_RU.md) изменён только `replay_batch`: 50 → 75. Сохраняются первые четыре задачи, 100 немаскированных logits, SimpleCNN hidden=32, одна эпоха, batch=128, lr=0.01, frozen encoder после первой задачи, потолок выделенных тензоров буфера 880000 байт, validation 20%, split seed 2026, CPU и строгий детерминизм. Размер 75 выбран как исследовательская попытка приблизить FLOP-счётчик к существующему adaptive, не по новой accuracy. Это изменяет и обучающее воздействие, а не только расход.

## Результаты

ACC — средняя validation accuracy четырёх задач после последней; ± выборочное SD по пяти seed. FLOPs — средний приближённый счётчик; это не полные вычисления, время или энергия.

| Условие | ACC mean ± SD | Средние FLOPs | Выделенные тензорные байты | Ёмкость |
|---|---:|---:|---:|---:|
| DER++ combined, replay 50 (прежний) | 0.05330 ± 0.00608 | 4.923739392e11 | 876576 | 138 |
| DER++ combined, replay 75 (новый) | 0.05180 ± 0.00297 | 6.008339328e11 | 876576 | 138 |
| Adaptive (прежний) | 0.09990 ± 0.01893 | 6.006359409e11 | 879584 | 200 |

Новый счётчик DER++ примерно на **0.033% выше** adaptive (отношение 1.000330). Это близость конкретного приближённого счётчика, а не доказательство равенства compute: счётчик использует одинаковый множитель для forward-only и frozen операций и исключает evaluation и другие операции. Не включены память модели, optimizer, anchor, Python/RNG, allocator и временные данные. Ёмкости, правила обучения и пластичность по-прежнему различаются.

По seed 0–4 новая ACC DER++: **0.0500, 0.0565, 0.0495, 0.0500, 0.0530**. Повышение размера replay не улучшило среднюю ACC в этой серии; оно не устанавливает причин низкой CIFAR-точности и не исключает пользу других настроек.

[График ACC, FLOPs и байтов](figures/cifar_compute_control.png), [машинная сводка с путями запусков](results/review_cifar_compute_resources.json).

## Исследовательская статистика

Два заранее перечисленных для этой новой серии сравнения, точный двусторонний sign-flip и Holm по семейству из двух; CI — описательные нескорректированные percentile bootstrap по парным разностям.

| Разность ACC | Средняя | 95% CI | p | Holm p |
|---|---:|---:|---:|---:|
| Adaptive − DER++ replay 75 | 0.04810 | [0.03150, 0.06140] | 0.0625 | 0.1250 |
| DER++ replay 75 − replay 50 | −0.00150 | [−0.00470, 0.00120] | 0.6250 | 0.6250 |

При пяти парах минимальное точное двустороннее sign-flip p равно 0.0625; отсутствие значимости не означает эквивалентность. Положительный описательный CI первого сравнения при p>0.05 не противоречие: bootstrap CI и дискретный sign-flip — разные процедуры, CI не инвертирует этот тест. Нельзя объявлять доказанное превосходство по полному бюджету. Всего четыре задачи и одна эпоха; результат не переносится автоматически на 20 задач.

## Проверки и повторение

- [Строгий аудит](results/review_cifar_compute_audit.json): пять разных seed, одна конфигурация.
- [Provenance](results/review_cifar_compute_provenance.json): проверены новые пять и прежние двадцать запусков; совпали записанные задачи, split, окружение и хеши обучающих исходников. Это не повторный хеш всех пикселей и не аутентификация train.
- [Семейство](results/review_cifar_compute_family.json), [статистика](results/review_cifar_compute_comparisons.json).

Команда для каждого SEED ∈ {0,1,2,3,4}; при повторении используйте новый каталог, чтобы не перезаписывать сырые данные:

```bash
python train.py --method derpp_joint --dataset split_cifar100 \
  --cifar100-png-root data/cifar100-images \
  --cifar100-png-manifest docs/cifar100_export_verification.json \
  --task-indices 0 1 2 3 --seed SEED --cpu --strict-determinism \
  --epochs 1 --batch-size 128 --hidden 32 --buffer-budget-bytes 880000 \
  --freeze-encoder --replay-batch 75 --sleep-steps 10 \
  --validation-fraction 0.2 --split-seed 2026 --eval-split validation \
  --wake-replay --sleep-dark 0.5 --dark-loss kl --out-dir results/review_cifar_compute

python audit_runs.py results/review_cifar_compute --strict \
  --output results/review_cifar_compute_audit.json
python verify_cifar_run_provenance.py results/review_cifar_compute results/review_cifar_budget \
  --output results/review_cifar_compute_provenance.json
python compare_family.py results/review_cifar_compute_family.json \
  --output results/review_cifar_compute_comparisons.json
python plot_resource_tradeoffs.py \
  'results/review_cifar_budget/adaptive_split_cifar100_seed*.json' \
  'results/review_cifar_compute/derpp_joint_split_cifar100_seed*.json' \
  --allow-difference replay_batch \
  --title 'CIFAR-100: four-task approximate-compute control' \
  --output figures/cifar_compute_control.png \
  --summary results/review_cifar_compute_resources.json
```
