# Критический аудит GGC v2.0 — P1–P5

**Дата:** 09.12.2026. **Статус:** завершён (P1–P5), исправления зафиксированы в **v2.0.2**.
**Правило аудита:** корректность механизма проверяется **ДО** интерпретации основных
результатов. Все runs в `results/review_ggc/` до этого документа (pilot v2.0.0,
одиничные v2.0.1) **не являются confirmatory** и не используются в выводах.
**v1.5 не изменён** (baseline-путь `adaptive_sleep` тронут не был; все правки —
внутри класса `GGC` и в аудиторских скриптах).

---

## Сводка найденных ошибок и исправлений

| # | Аудит | Найденное (в v2.0.0 / v2.0.1) | Исправление (v2.0.2) | Проверка |
|---|-------|-------------------------------|----------------------|----------|
| E1 | P1.2 | Штраф `c` измерялся по **всем** seen-классам: собственное улучшение группы частично гасило вред другим классам — направление reward/penalty искажено | `c` — только по **complement** `O_k = seen − C_k` (`_seen_labels()`, `complement=True` в `_cv_batch/_cv_loss`) | unit-тесты `OldTaskPenaltyTest` (2), `HarmfulGroupRejectedTest` (1) |
| E2 | P4.1 | Rollback восстанавливал `state_dict` без train/eval mode — модель могла остаться в `train()` после отклонённого обновления | восстановление `pre_training` + `model.train(pre_training)` | `RollbackExactRestoreTest` (state бит-идентичен + функциональный check) |
| E3 | P4.3 | Eviction мог опустить класс **ниже `min_per_class`** (guard только на входе, без per-class cap в victims) | cap жертв: `len(members) − min_per_class` на класс | `EvictionBoundaryProtectionTest` (2), `CompressionToggleTest` (2) |
| E4 | P5.2 | **Cosine-gate FLOPs не учитывались** в `total_extra_flops` (учитывался только virtual) — стоимость GUE занижена | `FlopCounter` вокруг обоих градиентных проходов cosine-группы, сумма в `ggc_gue_flops` | smoke-check (2.7e6 FLOPs считаются), `test_cosine_mode` переписан |
| — | P2 | — (валидность GUE, а не ошибка) | — | `ggc_gue_validation.py`, 100 групп |
| — | P3 | — (интеграция данных, а не ошибка) | audit log всех обращений к controller-val добавлен в v2.0.2 (`ggc_cv_access_log`) | `ggc_data_integrity.py` — OVERALL ok=True |

Всего юнит-тестов: **82/82 OK** (до аудита 67; +15 в `tests/test_ggc_audit.py`,
из них 4 — новые A/B «с/без» P4-тесты).

---

## P1. Математическая корректность

### Фиксированная конвенция знаков (v2.0.2, задокументирована в docstring `GGC` и в коде)

```
u_k = L_V(θ; C_k) − L_V(θ'; C_k)          > 0 = польза группе k
c_k = max(0, L_V(θ'; O_k) − L_V(θ; O_k))  > 0 = вред остальным (O_k = seen − C_k)
g_k = u_k − λ_old · c_k                   > 0 = принять
cosine: g_k = cos(∇CE(replay_k), ∇CE(CV)) ∈ [−1, 1], > 0 = aligned
```

Virtual и cosine используют **одну** конвенцию результата: `gate > 0` — принять,
и дальше один общий `select` (`_select_from_gates`).

### Найденное

**E1 (P1.2, критическое для смысла механизма).** В v2.0.0/v2.0.1 штраф
`c_k = max(0, L(θ'; seen) − L(θ; seen))` измерялся по **всем** seen-классам.
Если группа сама улучшает свои классы сильнее, чем ухудшает чужие, общий
seen-loss может **упасть**, и `c_k = 0` — хотя чужие классы реально ухудшились.
Обратно: группа с малым собственным выигрышем получает штраф за «фоновое»
движение. Направление reward/penalty было искажено в обоих случаях.
Исправлено: штраф только по complement.

### Unit-тесты (`tests/test_ggc_audit.py`, честный mini-протокол:
CV = сырые входы 8d, буфер = латенты `encode(x)`, «нуждающаяся модель» —
сломанный head при сохранённом обученном encoder)

| Тест | Что доказано |
|------|--------------|
| `PositiveUtilityTest.test_positive_utility_and_sign_convention` | u>0 при полезном replay; c=0 при пустом complement; gate=u; **независимый пересчёт u = before − after** (совпадение в 2e-3) |
| `PositiveUtilityTest.test_u_positive_when_improving` | u>0 на одном классе при сломанном head |
| `OldTaskPenaltyTest.test_penalty_fires_on_other_classes` | на геометрии интерференции (overlapping-кластеры) c>0 **только** из-за других классов; `gate == u − λ·c` точно (1e-4) |
| `OldTaskPenaltyTest.test_penalty_reduces_gate_vs_zero_lambda` | λ=1 даёт gate строго меньше λ=0 (идентичные модели, seed 1234) |
| `HarmfulGroupRejectedTest.test_corrupted_memory_is_rejected` | группа с повёрнутыми метками (class-0 латенты → label 1): **gate < 0 и c > 0** — вредные обновления отклоняются |
| `NoPositiveCandidatesTest` (3) | все gate ≤ 0 ⇒ `probs=None` (uniform-fallback) или `PRESERVE` (`ggc_no_fallback`); **бюджет не концентрируется** на одной группе: max item-prob < 1 − 0.5·ε_bg |

**Вердикт P1:** после E1 математика согласована; конвенция знаков единая;
направление reward/penalty проверено тестами на +utility, −utility и ухудшение
старых задач; при отсутствии положительных кандидатов механизм не направляет
бюджет на одну группу.

---

## P2. Валидность GUE (virtual vs реальное обновление)

**Протокол** (`ggc_gue_validation.py`, детерминированный): реальная Split-MNIST
модель в истинной точке решения (после wake задачи 1, encoder заморожен,
буфер 500 латентов задач 0–1). **100 кандидатных групп** (40 random + 20 damage +
20 novelty + 20 coverage, размер 50). Для каждой: virtual utility (16 шагов на
копии модели) vs **реальное обновление** (200 шагов на deepcopy чекпоинта,
lr 0.005), измеренная польза/вред по controller-val.
Отчёт: `results/review_ggc/audits/gue_validation.json`.

| Показатель | Pearson | Spearman |
|------------|---------|----------|
| virtual gate vs измеренный gate (benefit − harm) | **0.928** | **0.925** |
| virtual u vs измеренный benefit | **0.988** | **0.940** |
| virtual c vs измеренный harm | **0.995** | **0.955** |
| cosine gate vs измеренный gate | 0.712 | 0.503 |

Ошибки предсказания (в единицах loss): virtual gate MAE 1.87 / RMSE 2.06;
virtual u MAE 1.89; cosine gate MAE 7.46 (масштаб cosine другой — [−1,1]).
Согласие по принятию: **1.000** (см. ограничения).

**Stability при замене controller-val подмножества** (split seed 2026 → 999999 +
per-task resample seed 999999): Spearman gate **0.999**, Pearson 0.99999,
доля sign-flip **0.0** — виртуальные гейты не зависят от конкретного CV-самплa.

**Честные ограничения:**
1. Точка решения — ранняя (acc_before ≈ 0.48): почти все группы полезны
   (measured accept frac = 1.0), поэтому agreement 1.0 — частично тривиален.
   Режим «всё вредно» покрыт юнит-тестами (`HarmfulGroupRejectedTest`),
   режим «часть вредно» — damage-группами: 20/20 виртуальных c>0 совпали с
   20/20 измеренными harm>0 (Spearman c-vs-harm 0.955).
2. Virtual — 16 шагов против 200 реальных: это **краткосрочное** предсказание;
   абсолютная ошибка 1.8–2.1 loss-unit при диапазонах гейтов 1.4–12.3 (~20%).
3. Cosine-суррогат слабее (Spearman 0.50) — это обосновывает дефолт
   `gue_mode="virtual"`; cosine остаётся дешёвым режимом для A/B, а не
   основным оценщиком.

**Вердикт P2:** GUE предсказывает фактическую полезность replay-групп с
высокой ранговой корреляцией (≥0.92) и стабильностью к замене CV-субсета
(0.999). Механизм оценки полезен валиден как gate-критерий.

---

## P3. Интеграция данных

**Протокол** (`ggc_data_integrity.py`): для каждого бенчмарка — дизъюнктность
train/eval-val/controller-val по индексам, покрытие полным тренировочным
набором, стратификация по классам задачи во всех трёх сплитах (sha256 индексов
в отчёте), структурная дизъюнктность TEST (уровень файлов/каталогов).
Отчёт: `results/review_ggc/audits/data_integrity.json`. **OVERALL ok=True.**

| Бенчмарк | Задач | Сплит задачи 0 (tr/eval/ctrl) | Test-дизъюнктность |
|----------|-------|-------------------------------|--------------------|
| split_mnist | 5 | 10259 / 1266 / 1140 (= 80/10/10 от 12665) | разные файлы `training.pt`/`test.pt`, 60000/10000 |
| permuted_mnist | 10 | 48600 / 5999 / 5401 | те же файлы, разные наборы |
| split_cifar100 | 20 | 2025 / 250 / 225 (×20) | `train/` и `test/` — разные каталоги, 50000/10000, path overlap = 0 |
| split_cifar100_coarse | 10 | 4050 / 500 / 450 (×10) | то же |

Все 85 задач: pairwise disjoint, union = full, стратификация OK.

**Изоляция controller-val:**
- CV — вырезка **тренировочных** данных (10%), дисьюнктна от eval-val (10%)
  и от test; per-task доступность: `_cv_batch` физически не отдаёт примеры
  задач > current (видимость по task-id примера, а не класса).
- **Audit log каждого обращения** контроллера к validation добавлен в v2.0.2:
  `ggc_cv_access_log` в `extras()` (at_task, kind, classes, n_examples,
  task_ids, max_visible_task). Проверка по готовым runs: 0 нарушений
  (на момент аудита готовых v2.0.2 runs нет — 1 старый run без логирования;
  confirmatory runs под v2.0.2 будут нести лог, и проверка
  `cv_access_log_check()` включена в скрипт).
- Отдельный **locked test**: все reporting-runs идут по `eval_split=validation`;
  официальный test используется только серией `locked_test`, запуском **после**
  всех отборов (метод, гиперпараметры, seed-набор фиксированы), без
  последующего отбора по test. HP-подбора на locked test нет
  (`hyperparameter_tuning_on_test = False`; все гиперпараметры GGC — дефолты
  плана, зафиксированные до первых runs).

**Вердикт P3:** сплиты корректны и задокументированы (sha256), test изолирован
структурно и процедурно, доступы контроллера логируются и ограничены видимостью.

---

## P4. Rollback и eviction

### Найденное и исправленное

- **E2 (P4.1):** rollback без восстановления train/eval mode. Исправлено
  (`pre_training` + `model.train(pre_training)`).
- **E3 (P4.3):** eviction мог опустить класс ниже `min_per_class`. Исправлено
  per-class cap жертв.

### Тесты (`tests/test_ggc_audit.py`)

| Тест | Что доказано |
|------|--------------|
| `RollbackExactRestoreTest` | после принудительно разрушительного sleep весь `state_dict` **бит-идентичен** чекпоинту до sleep (все ключи), функциональный check: CV-loss **точно** равен до-sleep (delta 0.0), модель в eval |
| `RollbackToggleTest.test_rollback_on_restores_old_accuracy` (A/B «с/без rollback») | на геометрии интерференции вынужденный replay вредной группы (класс 2) **с** guard (τ=0.02): rollback срабатывает, old-task accuracy восстановлена **точно** (delta 0.0); **без** guard (τ=−1): rollback = 0, деградация **сохраняется** (post < pre) |
| `EvictionBoundaryProtectionTest` (2) | избыточные здоровые копии evictятся до пола `min_per_class=2`; нередундантные не трогаются; ни один класс не уходит ниже пола даже при заведомо мягком пороге |
| `CompressionToggleTest` (2) (A/B «с/без compression») | compression ON (`evict_max=64`): избыточные удалены, `buffer.n` уменьшился ровно на `ggc_evicted`; OFF (`evict_max=0`): 0 evicted, буфер не тронут |

**Влияние eviction на boundary examples:** жертвы отбираются только среди
(redundant ∧ healthy) — high-loss (boundary) примеры не удовлетворяют условию
`damage < τ_ev` и не удаляются; остаток класса ≥ `min_per_class`. Покрыто
тестами выше (эвристика «healthy» = low damage по контроллеру).

**Вердикт P4:** полный rollback состояния модели и обучения доказан
(бит-идентичность + функционально); оба переключателя (compression, rollback)
работают в A/B; eviction безопасен по boundary-примерам и полам классов.

---

## P5. Научная оценка и протокол

### P5.1 — CIFAR-100 coarse: переклассификация

`split_cifar100_coarse` (10 задач × 10 классов) — **альтернативный протокол
на тех же данных CIFAR-100**, а НЕ независимый датасет. В планах и отчётах
он не заявляется как evidence на независимых данных; он показывает
чувствительность к granularity последовательности. Независимым бенчмарком
в текущем доступе остаётся только Permuted MNIST (Domain-IL) — это
ограничение мощности evidence, фиксируется честно.

### P5.2 — Полный overhead GUE в FLOPs

- **Найдено (E4):** cosine-gate не учёл свои FLOPs. Исправлено в v2.0.2
  (`FlopCounter` на оба градиентных прохода каждой группы).
- Accounting: `ggc_gue_flops` (в `extras()`) = сумма FLOPs всех virtual
  обновлений (K групп × [S шагов × (fwd+bwd на латентах) + 4 CV-forward])
  или cosine (K × (fwd+bwd replay + fwd+bwd CV≤512)). Runner складывает
  `gue_flops` в `sleep_stats.flops` и `total_flops` — итоговые FLOPs runs
  GGC уже включают весь overhead; в сравнениях метод GGC оценивается
  **при своём фактическом бюджете**, а доля GUE выводится отдельно
  (`ggc_gue_flops / total_flops`) для ответа «сколько стоит оценщик».
- До E4 runs в cosine-режиме занижали свою стоимость — такие runs не
  используются; дефолтный режим (virtual) учитывался честно.

### P5.3 — Один split / seeds / бюджет

Все методы серии: `split_seed=2026`, 80/10/10 (train/eval-val/controller-val),
seeds 0–9, одна и та же последовательность задач, одинаковые buffer size и
train-бюджеты (одни шаги wake/sleep). Queue-драйвер (`run_ggc_queue.py`)
гарантирует идентичность запусков (claim-файлы, `--only series`).
Разница в фактических FLOPs (GGC > baseline) — **реальная стоимость механизма**
и отчитывается, а не выравнивается подтасовкой бюджета.

### P5.4 — Pilot v2.0.0 НЕ объединяется с confirmatory v2.0.1/v2.0.2

В `results/review_ggc/` 4 старых json (pilot/одиничные, код v2.0.0/v2.0.1,
смешанные версии): **выключены из всех таблиц**, помечены как invalid
(содержат E1/E2/E3/E4). Confirmatory серия запускается **только под замороженным
v2.0.2** (после этого аудита), с чистым `results/review_ggc/<series>/`;
v1.5-раны (adaptive_sleep) остаются валидными, т.к. код v1.5 не тронут.

### P5.5 — Прегистрация primary outcome, статтеста и критерия успеха

Зафиксировано **до** запуска confirmatory серии:

- **Primary outcome:** FWT (final wake accuracy на eval-validation, средний по
  задачам серии) per seed, Split-MNIST, 10 seeds; secondary — BWT,
  plasticity ratio, mean ACC, FLOPs (доля GUE), buffer bytes.
- **Статтест:** paired по seed (ggc − adaptive_sleep) на ΔFWT: двухсторонний
  paired t-test, α = 0.05, + bootstrap 95% CI среднего различия (10000
  resamples, seed 20261209). Многократность по бенчмаркам — не корректируется,
  но первичный вывод делается только по Split-MNIST (остальные — secondary,
  описательно).
- **Критерий успеха (механизм доказан, если):**
  1. аудиторские проверки P1–P4 — pass (выполнено в этом документе);
  2. **non-inferiority:** lower CI(ΔFWT) > −0.01 на Split-MNIST (GGC не хуже
     v1.5 в пределах 1 pp);
  3. **ценность гейта:** на ≥1 бенчмарке из {Permuted-MNIST, Split-CIFAR-100}
     GGC статистически значимо превосходит v1.5 по BWT или plasticity
     (p < 0.05) — т.е. generalization-utility критерий реально меняет исход;
  4. GUE-cost reported: доля GUE в FLOPs указана для каждого runs.
- **Запрет заявлений (P5.6):** до экспериментов на **неиспользованных
  последовательностях** (эксперименты D/E плана: новый порядок/перестановка
  задач, unseen task-mix) **не заявлять** «доказанное улучшение
  generalization» — только «улучшение на train-последовательностях при равных
  бюджетах». Утверждение о generalization требует превосходства на
  последовательности, на которой метод не обучался и не настраивался.

### P5.7 — Что следует из аудита для основных экспериментов

1. Confirmatory queue — **только v2.0.2**, чистые outputs; pilot исключён.
2. Все 11 серий × 10 seeds (278 jobs) — единый split/seeds/бюджет.
3. После серии: paired-тесты по P5.5, затем transfer-серии (независимые
   последовательности) — **до них** любые формулировки о generalization
   маркируются как preliminary.
4. Статья обновляется после confirmatory + transfer; неподтверждённые
   утверждения (v2.0.0-пилотные цифры) из неё удаляются.

---

## Артефакты аудита

| Файл | Содержимое |
|------|------------|
| `src/methods.py` (v2.0.2) | E1–E4 фиксы + `_cv_access_log` + `ggc_version="2.0.2"` |
| `tests/test_ggc_audit.py` | 15 unit-тестов (P1: 8, P4: 7), все pass |
| `ggc_gue_validation.py` → `results/review_ggc/audits/gue_validation.json` | P2 |
| `ggc_data_integrity.py` → `results/review_ggc/audits/data_integrity.json` | P3 |
| `GGC_V2_RESEARCH_PLAN_RU.md` § v2.0.2 | changelog + указатель на этот документ |
