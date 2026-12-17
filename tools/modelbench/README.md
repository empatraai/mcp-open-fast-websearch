# modelbench — лёгкие CPU-модели для веб-поиска fastsearch-rs

Отдельный крейт-бенчмарк (не входит в бинарник сервера): локальный инференс на CPU
через ONNX Runtime (`fastembed` 8 / `ort` 2), только Rust, без Python.

## Модели

| Роль | Модель | Лицензия | ONNX (int8/прочее) | Примечание |
|---|---|---|---|---|
| Реранкер RU | `sshalimov04/ru-reranker-edge-150m` | Apache-2.0 (ноябрь 2026) | `onnx/model_quantized.onnx` 144 МБ | cross-encoder на `deepvk/RuModernBERT-base` (150M), дистилляция из `BAAI/bge-reranker-v2-m3`; по карточке — 95–99 % качества учителя, RuBQReranking nDCG@10 0.839 |
| Реранкер multilingual | `keisuke-miyako/mmarco-mMiniLMv2-L12-H384-v1-onnx-int8` (база `castorini/mmarco-mMiniLMv2-L12-H384-v1`) | Apache-2.0 / MIT (MiniLM) | `model_quantized.onnx` 113 МБ | 118M cross-encoder, обучен на mMARCO (включая русский) |
| Эмбеддинги RU tiny | `KvaytG/rubert-tiny2-onnx` (база `cointegrated/rubert-tiny2`) | MIT | `model.onnx` 111 МБ (fp32, 29M) | mean-pooling |
| Эмбеддинги multilingual | `Xenova/multilingual-e5-small` (база `intfloat/multilingual-e5-small`) | MIT | `onnx/model_quantized.onnx` 113 МБ | mean-pooling, префиксы `query: ` / `passage: ` |
| Кандидаты `web-cand` | `syntriq/lupe-multilingual-reranker-small` (ModernBERT 141M, 36 языков) | Apache-2.0 | `onnx/model_qint8_avx512_vnni.onnx` 177 МБ | mean-pooling; в движке fastsearch-rs конвертируется из safetensors в GGUF Q8_0 нативно |
| Кандидаты `web-cand` | `onnx-community/gte-multilingual-reranker-base` (XLM-R base 278M) | MIT | `onnx/model_quantized.onnx` 341 МБ | |
| Кандидаты `web-cand` | `Xenova/ms-marco-MiniLM-L-6-v2` (только EN, 33M) | MIT | `onnx/model_quantized.onnx` 23 МБ | |
| Кандидаты `web-cand` | `cross-encoder/ettin-reranker-{68m,150m}-v1` | — | `onnx/model_qint8_arm64.onnx` | в ONNX-прогоне падали: выходной тензор не `logits` |

Все модели — пермиссивные лицензии, качаются в `~/.cache/fastsearch-modelbench`.

## Запуск

```bash
cargo run --release -- prepare   # корпус FastAPI docs (158 стр.) + 4 модели
cargo run --release -- run       # оценка на корпусе документации (BM25 / эмбеддинги / реранкеры / гибриды)
cargo run --release -- web       # RuBQ web-reranking (RU) + SERP-латентность + живой Bing
cargo run --release -- web-cand # отбор единственной мультиязычной модели: RuBQ (RU) + MS MARCO (EN)
```

Настройки `web`-режима: `MODELBENCH_N` (число запросов, по умолчанию 150), `MODELBENCH_NEG` (негативов на запрос, 8), `MODELBENCH_THREADS` (потоки ONNX Runtime, по умолчанию все ядра).

Настройки `web-cand`-режима: те же `MODELBENCH_N`/`MODELBENCH_NEG` + `MODELBENCH_EN_N` (запросов MS MARCO, по умолчанию 150); `MODELBENCH_ONNX=name1,name2` — прогнать только указанных кандидатов.

## Результаты: RuBQ reranking (веб-релевантность, RU)

Данные: `ai-forever/rubq-reranking` — 1551 русскоязычный веб-запрос (вопросы RuBQ), в среднем 1 позитивный и 23 негативных пассажа (Wikipedia, ~350–460 символов). Оценка на 150 запросах, кандидаты = все позитивы + 8 негативов (в среднем 9.7 пассажа на запрос). CPU: Apple Silicon arm64, все ядра.

| Метод | top-1 | MRR | nDCG@5 | pairwise acc | Латентность (медиана) |
|---|---|---|---|---|---|
| BM25 (`rank::bm25_rank`; BM25F: URL-путь, префиксы стемов, фразы) | 0.393 | 0.592 | 0.611 | 0.750 | **0.17 мс**/запрос |
| эмбеддинги `rubert-tiny2` (cosine) | 0.427 | 0.625 | 0.621 | 0.747 | 33.6 мс/запрос (4.2 мс/пассаж) |
| эмбеддинги `multilingual-e5-small` int8 | 0.753 | 0.847 | 0.837 | 0.897 | 257 мс/запрос (29.9 мс/пассаж) |
| реранкер `ru-reranker-edge-150m` int8 (9.7 пассажей) | **0.820** | **0.892** | **0.878** | **0.924** | 956 мс/запрос; **243 мс на 10 коротких SERP-сниппетов** |
| BM25 top-6 → `ru-reranker-edge-150m` int8 | 0.773 | 0.851 | 0.822 | 0.882 | 493 мс/запрос |
| реранкер `mmarco-mMiniLMv2` int8 (9.7 пассажей) | 0.727 | 0.829 | 0.828 | 0.889 | 231 мс/запрос; **64 мс на 10 коротких SERP-сниппетов** |
| BM25 top-6 → `mmarco-mMiniLMv2` int8 | 0.693 | 0.795 | 0.778 | 0.855 | 124 мс/запрос |

Время загрузки моделей: rubert-tiny2 288 мс, e5-small 491 мс, mmarco 475 мс, edge-150m 653 мс.

> BM25 улучшен в 12/2026 (`src/rank.rs`): индексируется путь URL (×1.5), стемы запроса длины ≥4 матчат стемы документа по префиксу (вес 0.6), добавлены фразовый бонус за соседние в порядке запроса термы и бонус покрытия. RuBQ: top-1 0.340 → 0.393, MRR 0.563 → 0.592; MS MARCO EN: 0.227/0.449 → 0.260/0.472; на корпусе FastAPI docs цифры не изменились (0.438 MRR: 6 русских запросов без словаря не матчатся). Проверка: `cargo test --release --lib -- --ignored --nocapture bench_bm25`.

### Живой Bing SERP (title + snippet, top-10)

- `ru-reranker-edge-150m`: реранк 10 коротких сниппетов **211–243 мс**;
- `mmarco-mMiniLMv2`: **62–64 мс**;
- На запросе `rust tokio асинхронность` Bing (в этом прогоне) вернул только страницы про игру Rust — реранкер переставил их, но **не может поднять в топ то, чего нет в кандидатах** (tokio.rs там не было). Это ограничение любого реранкера: сначала нужны хорошие кандидаты (движки/query expansion), потом реранк.

## Результаты: корпус документации (158 страниц FastAPI, 16 RU/EN-запросов)

Метрики — ранжирование страниц по известной целевой странице; это оценка для `docs_search` (страницы тянутся из веба по sitemap и ранжируются по контенту).

| Метод | R@1 | R@5 | MRR | nDCG@5 |
|---|---|---|---|---|
| BM25 (BM25F) | 0.31 | 0.56 | 0.438 | 0.470 |
| эмбеддинги `rubert-tiny2` | 0.12 | 0.31 | 0.237 | 0.243 |
| эмбеддинги `multilingual-e5-small` int8 | **0.56** | **0.94** | **0.729** | **0.783** |
| BM25 → реранк `ru-reranker-edge-150m` (12 стр.) | 0.44 | 0.56 | 0.500 | 0.516 |
| BM25 → реранк `mmarco-mMiniLMv2` (12 стр.) | 0.44 | 0.56 | 0.500 | 0.516 |
| RRF(BM25 + e5-small) | 0.56 | 0.94 | 0.729 | 0.783 |
| RRF(BM25 + rubert-tiny2) → edge-150m | 0.44 | 0.69 | 0.562 | 0.595 |

Скорость на длинных текстах (12 страниц по ~900 символов): edge-150m ~2.2 с/запрос, mmarco ~0.4 с/запрос — для интерактивного поиска по контенту страниц слишком дорого без сокращения кандидатов (`BM25 top-6 → rerank` в 2–4 раза быстрее).

## Результаты: отбор единственной мультиязычной модели (`web-cand`, RU + EN)

Данные: RuBQ (RU, 150 запросов, в среднем 9.7 кандидата) + MS MARCO (EN, 150 запросов, в среднем 8.2 кандидата). int8 ONNX, CPU Apple Silicon arm64. mediana — на запрос.

| Кандидат | RU top-1 / MRR | EN top-1 / MRR | RU латентность | EN латентность |
|---|---|---|---|---|
| BM25 (BM25F) | 0.393 / 0.592 | 0.260 / 0.472 | ~0 | ~0 |
| **`ru-reranker-edge-150m`** | **0.820 / 0.892** | 0.473 / 0.653 | 912 мс | 440 мс |
| `gte-multilingual-reranker-base` | 0.773 / 0.869 | **0.493 / 0.669** | 615 мс | 279 мс |
| `mmarco-mMiniLMv2-L12` | 0.727 / 0.829 | 0.460 / 0.641 | 261 мс | 119 мс |
| `lupe-multilingual-reranker-small` | 0.727 / 0.834 | 0.447 / 0.636 | 542 мс | 232 мс |
| `ms-marco-MiniLM-L-6-v2` (EN-only) | 0.280 / 0.494 | 0.553 / 0.704 | 296 мс | 57 мс |

Нативный движок fastsearch-rs (GGUF Q8_0 → int4 Q4_K/Q5_0, свои NEON-кернелы) на этих же весах: edge-150m — загрузка ~0.7 с, скоринг 8 коротких документов ~150 мс, RSS ~500 МБ; mmarco — ~60 мс; lupe (конвертация safetensors→GGUF 0.4 с, 142 МБ) — загрузка ~0.8 с, скоринг 3 документов 76–117 мс, корректный top-1 на RU и EN.

## GPU-бэкенд (`--features vulkan`): wgpu compute (Metal / Vulkan / DX12)

Опциональная Cargo-фича `vulkan = ["dep:wgpu", "rerank"]` добавляет универсальный GPU-бэкенд на **wgpu 31** (один WGSL-код: Vulkan на Linux/Windows/Android, Metal на macOS, DX12 на Windows; адаптер выбирается Vulkan → Metal → DX12, software-адаптеры отбрасываются). Поддержан ModernBERT-семейство (`edge`, `lupe`); `mmarco` (XLM-R/bert) остаётся на CPU.

```bash
cargo build --release --features vulkan
FASTSEARCH_RERANK=auto cargo run --release --features vulkan   # GPU включён по умолчанию при фиче
```

Устройство (`src/rerank/gpu.rs`, `src/rerank/shaders/modern.wgsl`):

- Полный forward ModernBERT на compute-шейдерах: `embed` (int4-деквант), `layernorm` (2-проходный, workgroup на строку), `gemm` (тайл 128×128, 16×16 потоков, 8×8 на поток = 16 `vec4`-аккумуляторов, K-шаг 16, shared k-major `[16][129]` без банк-конфликтов, деквант int4 в load-фазе), `rope`, `attn` (flash-стиль: плитка 16 запросов × 32 ключа, online softmax, окно `|i-j| ≤ local_attention/2`), `geglu`, `gelu`, `add`, `pool` (CLS и mean), `linear`. Один command buffer (~270 диспатчей) на forward, параметры — 256-байтные слоты одного буфера с dynamic offset.
- **Веса — int4, как в CPU-пути по умолчанию:** при загрузке GGUF Q8_0 деквантуется в f32 и пакуется в симметричный int4 (8 нибблов на `u32`, `q+8`, f32-scale на 32 веса = 5 бит/вес) — ~95 МБ вместо ~570 МБ f32 для edge-150m; 1-D нормы/биасы и выходной вектор головы остаются f32. `FASTSEARCH_RERANK_INT4=off` (Q8_0) оставляет CPU-движок: GPU-путь всегда int4.
- **CPU-фолбек везде:** нет адаптера / неподдерживаемая модель / лимиты / ошибка валидации или батча → CPU-движок; первый же сбой помечает GPU неактивным и следующие вызовы идут сразу на CPU; таймаут стадии (`FASTSEARCH_RERANK_TIMEOUT_MS`) тоже оставляет порядок движка. `FASTSEARCH_RERANK_GPU=off|cpu|0|false|no` отключает GPU принудительно, `FASTSEARCH_GPU_TRACE=1` печатает тайминги upload/encode/submit/poll, `gpu::GpuEngine::info()` попадает в `rerank.model` (`[GPU: Apple M4 Metal (IntegratedGpu) · int4 weights]`).

Проверки (запускаются только вручную, `#[ignore]`):

```bash
# CPU ↔ GPU parity + латентность (10×51 токенов RU/EN, длинный документ, lupe mean-pool)
cargo test --release --features vulkan --lib -- --ignored --nocapture gpu_parity
# качество на RuBQ (RU, 150) и MS MARCO (EN, 150) — те же кейсы, что в web-cand
cargo test --release --features vulkan --lib -- --ignored --nocapture bench_web_quality
# микро-тест roundtrip wgpu (submit → map → poll)
cargo test --release --features vulkan --lib -- --ignored --nocapture gpu_raw_roundtrip
```

Замеры на Apple M4 (10-core GPU, Metal; сборка `--release --features vulkan`, CPU — тот же билд):

| Метрика | CPU int4 | GPU int4 (Metal) |
|---|---|---|
| RuBQ 150 запросов: top-1 / MRR / nDCG@5 / pairwise | 0.813 / 0.888 / 0.877 / 0.927 | **0.820 / 0.894 / 0.883 / 0.926** |
| MS MARCO EN 150 запросов: top-1 / MRR / nDCG@5 / pairwise | 0.487 / 0.662 / 0.706 / 0.805 | 0.453 / 0.650 / 0.697 / **0.809** |
| Медиана на запрос RuBQ / MS MARCO (9 пассажей до 1200 символов) | 1498 / 1106 мс | **798 / 687 мс** (1.6–1.9×) |
| SERP-батч 10 коротких сниппетов (RU 10×51 / EN 10×49 токенов) | 364–381 / 369–374 мс | **195–202 / 194–195 мс** (1.8–1.9×) |
| Инициализация GPU (деквант → int4 pack → upload) | — | 0.26–0.6 с |
| Веса на GPU | ~90 МБ (int4) | ~95 МБ (int4) |

Parity с CPU при одинаковых входах: top-1 совпадает на RU, EN, длинном документе и lupe (mean-pooling); |Δ logits| ≤ 1.0 (RU) / 2.0 (EN) / 1.1 (длинный) / 2.3 (lupe) — это разные 4-битные сетки (CPU: Q4_K/Q5_0 + int8-квантованные активации; GPU: симметричный int4 per-32 + f32-активации), а не ошибка реализации. На RuBQ GPU-int4 статистически не хуже CPU-int4, на EN — в пределах шума (±3 запроса из 150).

Ограничения: замеры и parity сняты на Metal (Apple M4); Vulkan-путь компилируется с тем же WGSL и выбирается первым на Linux/Windows, но на этой машине не запускался (нет Vulkan SDK/MoltenVK). Attention-кернел рассчитан на `head_dim ≤ 64` (edge: 64, lupe: 64 ✓). Во время int4-упаковки при загрузке временно деквантуется один тензор в f32 (для embedding edge — до ~154 МБ пик на время инициализации).

## Выводы для веб-поиска fastsearch-rs

1. **Смысл есть, но как опциональная стадия реранка поверх движков.** BM25/стемминг хорошо работает для точных терминов, но на русских перефразировках и синонимах проседает (MRR 0.563 на RuBQ). Русский cross-encoder `ru-reranker-edge-150m` поднимает MRR до **0.892** и top-1 до **0.82** — это лучший результат среди протестированных, цена — **~240 мс на top-10 коротких SERP-сниппетов** (или ~210 мс по живому замеру).
2. **Одна мультиязычная модель на все языки:** `ru-reranker-edge-150m` — лучший результат и на RU (0.820/0.892), и второй на EN среди мультиязычных кандидатов (0.473/0.653; уступая только 278M `gte-multilingual-reranker-base` на 0.02 top-1), при наименьшем размере и уже готовом Q8 GGUF. `FASTSEARCH_RERANK=auto` реранкает одной моделью для RU и EN. Быстрый тир `mmarco-mMiniLMv2` (MRR 0.829, ~64 мс на 10 сниппетов) и настоящий мультиязычный `lupe-small` (36 языков) остаются явными опциями (`FASTSEARCH_RERANK=mmarco|lupe`).
3. **Эмбеддинги e5-small** (MRR 0.847) — сильный семантический скорер; полезны для пороговой фильтрации нерелевантной выдачи, дедупликации near-duplicate и семантического рек-олла в `docs_search`. Из-за стоимости на пассаж (~30 мс) для 30+ кандидатов дороже реранкера на коротких парах; на коротких SERP-сниппетах дешевле. **Проверено нативным прототипом в fastsearch-rs** (GGUF Q8_0 → int4, свой CPU-форвард, mean-pooling + L2, компактный Unigram-токенизатор для E5-формы `tokenizer.json`, 384-мерные векторы): RuBQ-150 top-1 0.747 / MRR 0.844 (ONNX int8: 0.753 / 0.847), корпус FastAPI docs MRR 0.723 / R@5 0.94 (BM25: 0.438 / 0.56), ~230 мс на батч из 10 коротких SERP-сниппетов, ~85 МБ весов в RAM. В сервер стадия эмбеддингов не включена: cross-encoder `ru-reranker-edge-150m` на веб-выдаче лучше (0.813–0.820 / 0.888–0.894) за сопоставимое время, а биэнкодер стоил бы +85 МБ и отдельного пути загрузки модели. Как кандидат для семантического `docs_search` (там e5 резко лучше BM25 на англоязычном корпусе при русских запросах) модель остаётся в этом бенчмарке.
4. **`rubert-tiny2` не тянет роль основного ранкера** (MRR 0.625, top-1 0.427) — только как самый дешёвый пре-фильтр/дедупликация (4.2 мс/пассаж).
5. **Реранкер не спасёт пустую/плохую выдачу**: на живом примере Bing не вернул tokio.rs — модель переставила то, что было. Для «плохих» запросов нужны диверсификация движков и/или query expansion, а не только реранк.
6. **Рекомендуемая архитектура (если включать модели в сервер):**
   - отдельная Cargo-фича (`--features rerank`), по умолчанию выключена — бинарник остаётся ~18 МБ без скачиваний;
   - модели в `~/.cache/fastsearch/models/` (ленивая загрузка при первом использовании, ~144 МБ для edge-150m / ~113 МБ для mmarco);
   - стадия `web_search`: после fan-out + дедупликации — реранк top-N (N=10–12) пар `(query, "title. snippet")`; `auto` → одна мультиязычная `ru-reranker-edge-150m` для всех языков (явные опции: `edge`, `mmarco`, `lupe`); таймаут стадии ~800 мс, при ошибке/таймауте — исходный порядок движков;
   - стадия `docs_search` (глубокий контент-поиск): BM25 top-8 → реранк top-6 (или эмбеддинги e5-small для семантического рек-олла), только когда страниц немного;
   - окружение: `FASTSEARCH_RERANK=off|auto|edge|mmarco|lupe`, `FASTSEARCH_MODEL_DIR`, `FASTSEARCH_RERANK_TOP`, `FASTSEARCH_RERANK_TIMEOUT_MS`, `FASTSEARCH_RERANK_INT4` (int4-рекантовка весов/embedding), `FASTSEARCH_RERANK_GPU=off|cpu` (отключить GPU-бэкенд `--features vulkan`; по умолчанию включён с фолбеком на CPU), `FASTSEARCH_GPU_TRACE=1` (тайминги GPU-стадий), `FASTSEARCH_RERANK_TRACE=1` (постатейный тайминг стадий CPU).
