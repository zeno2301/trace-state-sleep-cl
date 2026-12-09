# CIFAR-100, 20 задач: завершённый исследовательский validation-пилот

Результаты **не подтверждающие**: PNG-экспорт со стороны третьего лица, train которого не аутентифицирован против официального архива (см. [происхождение](CIFAR100_DATA_RU.md)); оценка на validation, не на независимом test. Правила анализа [зафиксированы после просмотра ранних результатов](docs/cifar100_analysis_protocol.md), поэтому это не предварительная регистрация. 20 задач по пять классов, 100 выходов участвуют в argmax без маски. SimpleCNN hidden=32, одна эпоха на задачу, lr=0.01, batch=128, replay capacity=200, sleep=10, wake replay и sleep-KL=0.5, CPU. Joint обучается на объединении всех train-задач за одну эпоху; он имеет доступ ко всем данным и не является гарантированной верхней границей.

Все 25 запусков завершены: пять методов и seed 0–4. Строгий [аудит](results/review_cifar_full_audit.json) не обнаружил дубликатов или недостатка seed; дополнительно сверены точные списки 0–4. Записанные task definition, хеши split и среда/хеши исходников совпадают для всех 25 файлов ([проверка](results/review_cifar_full_provenance.json)); записанный SHA-256 манифеста совпадает с текущим манифестом. Это проверка метаданных, а не повторная проверка всех пикселей или аутентификация train.

## Итоговая ACC и ресурсы

Final ACC — среднее validation accuracy всех 20 задач после последней, n=5; SD выборочное, CI — описательный 95% percentile bootstrap по целым запускам. `FLOPs` — среднее приближение по подготовке, wake и sleep; evaluation и другие операции не учтены. Тензорные байты не включают модель, optimizer и другое потребление памяти.

| Метод | ACC mean ± SD | 95% CI среднего | Выделенные тензорные байты | Средние приближённые FLOPs |
|---|---:|---:|---:|---:|
| Joint | 0.05816 ± 0.00822 | [0.05096, 0.06382] | 0 | 1.377e12 |
| ER | 0.01002 ± 0.00004 | [0.01000, 0.01006] | 1,230,400 | 1.928e12 |
| DER++ combined | 0.01132 ± 0.00197 | [0.01000, 0.01308] | 1,270,400 | 2.476e12 |
| Uniform sleep+KL | 0.01686 ± 0.00785 | [0.01080, 0.02292] | 879,584 | 2.803e12 |
| Adaptive sleep+KL | 0.01686 ± 0.00785 | [0.01080, 0.02292] | 879,584 | 2.846e12 |

[График](figures/cifar_full_pilot.png) показывает отдельные запуски и описательные CI средних; [ресурсный график](figures/cifar_full_resource_tradeoffs.png) добавляет приближённые FLOPs и тензорные байты, исходные значения перечислены в [манифесте](results/review_cifar_full_resources.json). Все методы обучались короткое время; Joint не обучается по тем же ограничениям последовательного доступа. Совпадение отдельных значений ACC около 1% с уровнем равномерного выбора одного из 100 выходов не доказывает случайного поведения. Сравнение смешивает различия в памяти, пластичности encoder, правилах обновления и FLOPs; равные sample capacities не означают равного полного бюджета.

## Заданное исследовательское семейство сравнений

Пять парных seed; интервалы ниже — описательные bootstrap CI разностей, **без поправки на множественность**; p-value двухстороннего точного sign-flip теста и Holm по трём сравнениям. При пяти парах точность теста низкая; корректность предполагает обменность знаков разностей. Одинаковый seed не гарантирует одинаковых случайных траекторий.

| Разность | Средняя разность | 95% CI | p | p Holm |
|---|---:|---:|---:|---:|
| Adaptive − uniform | 0.00000 | [0.00000, 0.00000] | 1.0000 | 1.0000 |
| DER++ combined − ER | 0.00130 | [−0.00004, 0.00308] | 0.5000 | 1.0000 |
| Adaptive − DER++ combined | 0.00554 | [0.00036, 0.01198] | 0.2500 | 0.7500 |

Все пять пар adaptive/uniform имеют одинаковую записанную ACC, а adaptive выбирал uniform во всех 100 решениях; веса не сравнивались. Нулевой bootstrap CI описывает именно наблюдённые разности, но не доказывает побитовую идентичность, эквивалентность популяций или non-inferiority. Нулевой не входит в нескорректированный интервал adaptive − DER++, но с p Holm=0.75 и различными ресурсами нельзя заявлять подтверждающее превосходство. Данные семейства и индивидуальные пары: `results/review_cifar_full_comparisons.json`.

## Воспроизведение

Для полного повторения установите среду `requirements-pilot-lock.txt`, восстановите данные и манифест по [инструкции](CIFAR100_DATA_RU.md). Используйте новый пустой каталог, чтобы не перезаписать исходные результаты. Здесь явно перечислены все методы и seed:

```bash
for METHOD in joint er derpp_joint uniform_sleep adaptive; do
  for SEED in 0 1 2 3 4; do
    python train.py --method "$METHOD" --dataset split_cifar100 \
      --cifar100-png-root data/cifar100-images \
      --cifar100-png-manifest docs/cifar100_export_verification.json \
      --seed "$SEED" --cpu --strict-determinism --epochs 1 --batch-size 128 \
      --hidden 32 --buffer-size 200 --sleep-steps 10 \
      --validation-fraction 0.2 --split-seed 2026 --eval-split validation \
      --wake-replay --sleep-dark 0.5 --dark-loss kl --out-dir results/my_cifar_full
  done
done
```

Для сверки сохранённых оригинальных результатов (не новой папки) используйте:

```bash
python audit_runs.py results/review_cifar_full_preliminary --strict --output results/review_cifar_full_audit.json
python verify_cifar_run_provenance.py results/review_cifar_full_preliminary --output results/review_cifar_full_provenance.json
sha256sum docs/cifar100_export_verification.json
python compare_family.py results/review_cifar_full_family.json --output results/review_cifar_full_comparisons.json
python plot_review_results.py results/review_cifar_full_preliminary \
  --title 'CIFAR-100 20-task validation: one epoch' --output figures/cifar_full_pilot.png
python plot_resource_tradeoffs.py results/review_cifar_full_preliminary \
  --title 'CIFAR-100: full 20-task validation pilot' \
  --output figures/cifar_full_resource_tradeoffs.png --summary results/review_cifar_full_resources.json
```

Необходимы дальнейшие проверенные данные, корректно согласованные ресурсы, более длительное обучение и независимая подтверждающая оценка. Пилот не доказывает причин низкой accuracy и не может заменить эти работы.
