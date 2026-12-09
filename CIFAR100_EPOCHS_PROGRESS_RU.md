# CIFAR-100: исследовательский пилот увеличения числа эпох

Сравнение исследовательское, не зарегистрировано до просмотра одноэпоховых результатов; описанная [схема анализа](docs/cifar100_analysis_protocol.md) фиксирует оставшиеся сравнения, но не делает анализ подтверждающим. Используется сторонний PNG-экспорт с ограничениями из [CIFAR100_DATA_RU.md](CIFAR100_DATA_RU.md), первые 4 из 20 задач и 100 немаскированных выходов. Оценка ведётся на validation, а не на test. Это не измерение полного CIFAR-100 benchmark.

## Дизайн

Для Joint, DER++ combined и adaptive повторяются настройки одноэпохового [пилота](CIFAR100_PILOT_RU.md), но число эпох обучения каждой выбранной задачи увеличено с 1 до 3; Joint обучается на объединении четырёх train-задач. Все прочие записанные настройки, разбиение и seed 0–4 совпадают. Увеличение эпох означает больше вычислений и повторное предъявление данных; для replay меняется и поток пополнения reservoir. Это не изолирует единственную причину изменения ACC.

Команда для каждого `METHOD` ∈ {`joint`, `derpp_joint`, `adaptive`} и каждого `SEED` 0–4:

```bash
python train.py --method METHOD --dataset split_cifar100 \
  --cifar100-png-root data/cifar100-images \
  --cifar100-png-manifest docs/cifar100_export_verification.json \
  --task-indices 0 1 2 3 --seed SEED --cpu --strict-determinism \
  --epochs 3 --batch-size 128 --hidden 32 --buffer-size 200 --sleep-steps 10 \
  --validation-fraction 0.2 --split-seed 2026 --eval-split validation \
  --wake-replay --sleep-dark 0.5 --dark-loss kl --out-dir results/review_cifar_epochs3
```

Подставьте конкретные значения; при повторении выберите новый каталог. Сырые JSON включают поэпоховые онлайн-показатели свежих батчей и итоговые оценки после задач; provenance исходников и манифеста данных фиксируется отдельно для каждого запуска.

## Результаты и ограничения

Все 15 запусков (три метода × пять seed 0–4) завершены; строгий аудит не обнаружил дубликатов или недостатка seed: `results/review_cifar_epochs3_audit.json`. Проверка всех 45 записей одно- и трёхэпоховых серий подтвердила совпадение записанных определений задач, хешей split и среды/исходников: `results/review_cifar_epochs_provenance.json`; хеш записанного манифеста совпадает с текущим файлом. Это проверка метаданных, а не повторный пересчёт хешей всех пикселей или аутентификация исходного train. Парные сравнения с одноэпоховой серией и Holm для всей исследовательской семьи: `results/review_cifar_epochs_comparisons.json`. План анализа записан после просмотра ранних результатов и не является предварительной регистрацией.

| Метод | 1 эпоха ACC mean ± SD | 3 эпохи ACC mean ± SD | Парная разность 3 − 1, 95% CI | p sign-flip | p Holm |
|---|---:|---:|---:|---:|---:|
| Joint | 0.0900 ± 0.0255 | 0.2493 ± 0.0229 | 0.1593 [0.1329, 0.1857] | 0.0625 | 0.1875 |
| DER++ combined | 0.0499 ± 0.0002 | 0.0545 ± 0.0100 | 0.0046 [−0.0020, 0.0135] | 0.5000 | 0.6250 |
| Adaptive | 0.0999 ± 0.0189 | 0.0811 ± 0.0370 | −0.0188 [−0.0461, 0.0108] | 0.3125 | 0.6250 |

Единица наблюдения — завершённый run, n=5 пар. Интервалы — описательные percentile bootstrap по парным разностям, не скорректированы на множественность; пять пар дают минимальное двустороннее sign-flip p=0.0625. При столь малой выборке покрытие интервалов ненадёжно. Одинаковый seed не гарантирует совпадение потоков случайных чисел. Полные индивидуальные значения приведены в JSON. Неотклонение гипотезы не доказывает равенства, а результаты не являются подтверждающими.

Увеличение числа эпох связано с большим наблюдаемым приростом Joint, но не с аналогичным стабильным приростом DER++ или adaptive в этом пилоте. Дополнительные эпохи также изменяют вычисления, порядок обновлений и поток записей reservoir, поэтому нельзя изолировать единственную причину. Joint использует все выбранные train-данные и не является гарантированной верхней границей. Оценка — только validation первых четырёх задач, train-экспорт не аутентифицирован; выводы не распространяются автоматически на полный benchmark или независимый test.

Диагностика по эпохам: [Joint](figures/cifar_joint_epochs3.png), [DER++](figures/cifar_derpp_joint_epochs3.png), [adaptive](figures/cifar_adaptive_epochs3.png). Онлайн-метрики считаются на свежих обучающих батчах; validation для continual-методов — только после каждой задачи, для Joint — после обучения. Полосы обозначают выборочное SD по пяти запускам.

## Воспроизведение анализа

```bash
python audit_runs.py results/review_cifar_epochs3 --strict --output results/review_cifar_epochs3_audit.json
python verify_cifar_run_provenance.py results/review_cifar_baselines results/review_cifar_epochs3 --output results/review_cifar_epochs_provenance.json
python compare_family.py results/review_cifar_epochs_family.json --output results/review_cifar_epochs_comparisons.json
python plot_joint_epochs.py 'results/review_cifar_epochs3/joint_split_cifar100_seed*.json' --output figures/cifar_joint_epochs3.png
python plot_training_diagnostics.py results/review_cifar_epochs3 --method derpp_joint --output figures/cifar_derpp_joint_epochs3.png
python plot_training_diagnostics.py results/review_cifar_epochs3 --method adaptive --output figures/cifar_adaptive_epochs3.png
```
