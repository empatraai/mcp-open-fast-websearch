<p align="center">
  <img src="docs/assets/banner.png" alt="mcp-open-fast-websearch — открытый веб-поиск без API-ключей для AI-агентов" width="100%">
</p>

<p align="center">
  <a href="https://github.com/empatraai/mcp-open-fast-websearch/releases"><img src="https://img.shields.io/github/v/release/empatraai/mcp-open-fast-websearch?color=38bdf8" alt="Последний релиз"></a>
  <a href="https://github.com/empatraai/mcp-open-fast-websearch/actions/workflows/ci.yml"><img src="https://github.com/empatraai/mcp-open-fast-websearch/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="Лицензия MIT"></a>
  <a href="https://www.rust-lang.org"><img src="https://img.shields.io/badge/Rust-1.93%2B-orange.svg" alt="Rust 1.93+"></a>
  <a href="https://modelcontextprotocol.io"><img src="https://img.shields.io/badge/MCP-2026--07--28-6f42c1.svg" alt="MCP 2026-07-28"></a>
  <a href="#идея"><img src="https://img.shields.io/badge/API%20keys-none-10b981.svg" alt="Без API-ключей"></a>
  <a href="https://github.com/empatraai/mcp-open-fast-websearch/stargazers"><img src="https://img.shields.io/github/stars/empatraai/mcp-open-fast-websearch?style=social" alt="GitHub stars"></a>
</p>

<h3 align="center">Открытый веб-поиск без API-ключей для AI-агентов — быстрый автономный MCP-сервер на Rust.</h3>

<p align="center">
  <a href="README.md">English</a> · <b>Русский</b> · <a href="docs/CLIENTS.md">Подключение Claude Code / Codex / Cursor / …</a> · <a href="https://github.com/empatraai/mcp-open-fast-websearch/releases">Релизы</a> · <a href="https://github.com/empatraai/mcp-open-fast-websearch/issues">Issues</a>
</p>

`mcp-open-fast-websearch` — это [Model Context Protocol](https://modelcontextprotocol.io) сервер, который даёт любому MCP-совместимому AI-клиенту (Claude Code, OpenAI Codex, Claude Desktop, Cursor, Cline, Continue, вашему агенту) веб-поиск в реальном времени, рекурсивный поиск по документации, arXiv, Hugging Face, Wikipedia, новости, публичный Telegram, Wayback Machine и устойчивое чтение страниц. Работает локально одним бинарником, **без API-ключей и платных сервисов**, с опциональным **нативным локальным реранкером** (CPU или GPU) и **JS-рендерингом в headless Chrome**.

- 🔑 **Без API-ключей и платных сервисов** — только бесплатные движки (Bing, Brave, DuckDuckGo HTML, свой SearXNG, opt-in Mwmbl) и открытые API (Wikipedia, arXiv, Hugging Face, RSS, Wayback).
- 🛡 **Отказоустойчивость** — hedged fan-out, RRF-слияние, circuit-breaker и rate-gate по каждому движку, умные ретраи с `Retry-After`.
- 🧭 **Рекурсивный поиск по документации** — находит официальный сайт доков, определяет платформу (MkDocs, Sphinx, mdBook, WordPress, MediaWiki) и ищет внутри её индекса или через `llms-full.txt` / `llms.txt` / sitemap / краул.
- 🧠 **Опциональный локальный реранкер** (`ru-reranker-edge-150m`, int4, ~95 МБ, CPU или GPU через wgpu) и 🌐 **JS-рендеринг** (headless Chrome через CDP).
- ⚡ **Один статический Rust-бинарник**: транспорт **stdio** и **Streamable HTTP**, MCP SDK [`rmcp`](https://crates.io/crates/rmcp) 3.x (спецификация **2026-07-28**), структурированный вывод (`outputSchema`), аннотации инструментов и кэш с TTL.

## Быстрый старт

```bash
# macOS / Linux — установка последней full-сборки (реранкер + GPU + JS-рендер) в ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh

# Windows x64 (PowerShell) — тот же установщик последнего релиза
# irm https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.ps1 | iex

# Claude Code
claude mcp add --scope user websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# OpenAI Codex CLI
codex mcp add websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio
```

Обе однострочные команды используют **постоянные URL** и всегда ставят самый свежий релиз — для обновления просто повторите ту же команду, а команды подключения клиентов не меняются от версии к версии. Не нужно вставлять ключи, поднимать Docker, Node или Python. Прямые постоянные ссылки для всех платформ (macOS arm64/Intel, Linux x86_64/arm64, Windows x64; базовая и full-сборки) — в разделе [Установка](#установка). Настройка Claude Desktop, Cursor, Windsurf, Cline, Gemini CLI, OpenCode и HTTP-транспорта — в [`docs/CLIENTS.md`](docs/CLIENTS.md).

## Идея

AI-агенты ищут в вебе постоянно, но хорошие поисковые API — платные и с ключами, а бесплатные открытые альтернативы закрывают задачу лишь частично: обёртка над одним движком, самостоятельно развёрнутый метапоиск или LLM-движок ответов, которому нужна своя модель. Мы хотели получить **один локальный бинарник, который MCP-клиент вызывает для реальной поисковой работы** — и больше ничего запускать не нужно:

1. **Искать как человек, но параллельно.** Опрашивать несколько бесплатных движков сразу, забирать тех, кто успел ответить (hedged fan-out), сливать их ранжирования через reciprocal rank fusion, дедуплицировать и переходить на другого провайдера, если первый упёрся в лимит, капчу или недоступен.
2. **Искать внутри документации, а не просто «находить сайт».** Для вопросов по фреймворкам, библиотекам и API лучший источник — официальный сайт документации. Сервер находит этот сайт, определяет движок документации и спрашивает его нативный индекс — или `llms-full.txt` / `llms.txt` / sitemap / ограниченный краул, — вместо одной случайной страницы из общей выдачи.
3. **Понимать актуальность.** Даты извлекаются из сниппетов и URL, распознаются относительные русские/английские обороты, а для «свежих» запросов автоматически включаются фильтры свежести и сортировка по дате.
4. **Опциональный локальный интеллект.** Небольшой int4 cross-encoder переранжирует топ выдачи без внешнего сервиса (CPU, или GPU через wgpu, CPU-фолбек всегда); опциональный headless Chrome рендерит JS-only страницы, которые статическое извлечение не видит.
5. **Оставаться чистыми и вежливыми.** Без API-ключей и платных тарифов, MIT-код, robots.txt соблюдается, rate-gate по каждому движку, без обхода капч и paywall.

![Как проходит запрос через mcp-open-fast-websearch: web_search, docs_search и остальные инструменты](docs/assets/pipeline.png)

## Инструменты

| Инструмент | Что делает | Источники (все бесплатные) |
|---|---|---|
| `web_search` | Параллельный веб-поиск с дедупликацией, извлечением дат и авто-фильтром свежести для «свежих» запросов; **hedged failover** между движками; `thorough: true` — дождаться всех движков и слить всё RRF; опциональный `rerank: bool` (переранжирование локальным cross-encoder'ом, `--features rerank`) | Bing SERP (HTML) → **Brave Search** (SERP + параллельное разрешение `/go/v1`-ссылок) → SearXNG (свой инстанс + публичный fallback) → DuckDuckGo HTML (`primp`) → Mwmbl (opt-in, `FASTSEARCH_MWMBL=1`) |
| `news` | Новости, newest-first, с датами | Google News RSS → fallback Bing News RSS |
| `wiki` | Энциклопедический поиск | Wikipedia / MediaWiki API (любой язык) |
| `docs_search` | **Рекурсивный поиск по документации**: находит официальный сайт доков, определяет платформу и ищет внутри; опциональный `rerank: bool` (локальный cross-encoder, `--features rerank`) | реестр доков → discovery (через общий hedged fan-out); MkDocs/Sphinx/mdBook/WordPress/MediaWiki; `llms-full.txt`, `llms.txt`, sitemap (вкл. sitemap index и `robots.txt Sitemap:`), RSS/Atom; fetch страниц + BM25; ограниченный краул; JS-shell страницы дополнительно рендерятся headless Chrome (опц., `--features browser`); `site:`-поиск движками |
| `hf_search` | Модели/датасеты/спейсы Hugging Face + статьи arXiv | HF API (`huggingface.co` → `hf-mirror.com`), arXiv API |
| `arxiv` | Полноценный поиск препринтов arXiv: поля, категории, даты, сортировка | официальный Atom API `https://export.arxiv.org/api/query` |
| `telegram_search` | Поиск по публичному Telegram: каналы, группы, боты, telegra.ph и посты/сообщения (`kind`: all\|channels\|groups\|messages\|bots\|telegraph); пагинация `offset` | **Lyzem** (HTML, без ключа) → fallback **TgramSearch** для каналов (каталог со статистикой подписчиков) |
| `wayback` | Снимки страницы в Internet Archive (closest + список) | `archive.org/wayback/available`, CDX API |
| `read_page` | Чтение страницы: чистый текст/markdown, robots.txt, fallback-цепочка; `render: bool` (с `--features browser`) — принудительно включить/выключить JS-рендер для запроса, поле `via` = `direct\|browser\|wayback\|jina` | напрямую → опционально headless Chrome (`--features browser`) → Wayback → Jina Reader (`r.jina.ai`) |

## Отказоустойчивость движков (hedged fan-out)

Приоритет движков: **Bing → Brave → SearXNG (если задан) → DuckDuckGo → Mwmbl (только при `FASTSEARCH_MWMBL=1`)**. Все движки запускаются конкурентно, но ожидаются строго по приоритету:

- Bing стартует сразу; остальные — через **500 мс** («hedged request»): если Bing успел заполнить окно `count + offset`, более медленные движки **отменяются до похода в сеть** (или на лету) — типичный `web_search` отвечает со скоростью Bing (~0.5–1 с) и не шлёт лишних запросов.
- Если Bing недоступен, отдал ошибку/капчу, пустую выдачу или меньше результатов, чем нужно, — ожидается Brave (ему дан запас +3 с к `FASTSEARCH_ENGINE_TIMEOUT`: SERP ~2–4 с + разрешение ссылок), затем SearXNG и DDG. Результаты движков сливаются **RRF-слиянием** (reciprocal rank fusion, K=60) с дедупликацией по нормализованному URL: URL, подтверждённый двумя движками, поднимается выше; лучшие результаты следующего движка встают по рангу, а не дописываются в конец; при дубле заполняются недостающие поля (сниппет, дата, source, stats). Когда Bing сразу даёт полное окно, слияние вырождается в его порядок.
- Любая ошибка/таймаут движка → `engines_failed[name]` и переход к следующему; circuit-breaker срабатывает после двух ошибок подряд (базовый cooldown 15 с, растёт ×2 до ×4 при повторных сбоях, затем half-open проба; успех сбрасывает счётчик); при полной пустоте — публичные инстансы SearXNG.
- **Умные ретраи** (`run_engine` в `server.rs`, политика в `http.rs`): `429` — пауза по `Retry-After` (если сервер его прислал и он ≤ `FASTSEARCH_RETRY_AFTER_MAX_MS`), иначе экспоненциальный backoff с jitter; `5xx` и сетевые/таймаут-ошибки (connection reset, timeout, error sending request) — экспоненциальный backoff с jitter; `403`/капча/DDG `202 anomaly`/parse-ошибки не ретраятся. Пустая выдача поискового движка считается soft-block и ретраится один раз с короткой паузой. Все паузы и повторные попытки укладываются в общий таймаут движка (`FASTSEARCH_ENGINE_TIMEOUT`, у Brave +3 с); исчерпание попыток → в ошибке `(after N retries)`. `FASTSEARCH_RETRY_TRACE=1` логирует ретраи в stderr.
- Discovery домена документации (`discover_docs_domain`) тоже идёт через этот же hedged fan-out: недоступность Bing больше не отключает поиск официального сайта.
- `FASTSEARCH_DISABLE_ENGINES=bing` (или `brave,ddg`, …) — диагностика/проверка failover-цепочки.

**Brave Search** (`src/engines/brave.rs`): серверный HTML (`div[data-type="web"]`, 20 карточек на страницу, `tf=pd|pw|pm|py`, `offset=` — номер страницы), дата из `<span class="t-secondary">` («15 декабря 2024 г.», «1 неделю назад») парсится в `published`. Ссылки замаскированы `/go/v1/<token>`; с `Referer` страницы поиска cloak отвечает `302 Location: <target>` за ~0.7–1.6 с — топ-результаты разрешаются параллельно (HTTP/2, 8 одновременно, 2.5 с на токен и 2.8 с на всю пачку, клиент без follow-redirect). Неразрешившиеся токены не подменяются выдуманным URL из семантического `<cite>`-breadcrumb (site › раздел › заголовок страницы): такая карточка отбрасывается; переведённые результаты отдают оригинал через `a.show-original`.

## Рекурсивный поиск по документации (`docs_search`)

Задача — не просто найти сайт доков, а **искать внутри него**. Алгоритм:

1. **Резолв сайта.** Явный `site` → реестр (~290 канонических проектов, ~470 алиасов, включая русские написания; поиск по токенам + границам слов без look-around regex) → discovery через поисковые движки (эвристики: `docs.*`, токены запроса в домене и т.п.).
2. **Детект платформы и нативный индекс** (параллельные пробы, каждая с таймаутом):
   - **MkDocs / Material** — `/search/search_index.json` (полный текст всех страниц) → BM25.
   - **Sphinx / ReadTheDocs** — `/searchindex.js` (`Search.setIndex({...})`): постings по стеммированным термам (значение — число или массив), IDF-взвешивание + скоринг заголовков и `docnames` (Sphinx-индекс не содержит слов из заголовков вроде `argparse`/`subcommands`).
   - **mdBook** — хэш `searchindex-<hash>.js` со главной страницы, elasticlunr-trie (`title`/`body` с бустами), `doc_urls` + `documentStore`.
   - **MediaWiki** — `/api.php` или `/w/api.php` (`list=search`, `srprop=snippet`).
   - **WordPress** — `/wp-json/wp/v2/search` (`subtype`, ссылки).
3. **Глубокий поиск по сайту** (`src/docs_deep.rs`), если нативного индекса нет или он ничего не дал:
   - **`/llms-full.txt`** — вся документация одним markdown-файлом: режем на секции по заголовкам, ищем BM25 прямо по тексту (для больших файлов — до 10 МБ). Путь страницы из заголовка (`# Title (/docs/path)`, формат Prisma) и ссылка из тела секции дают URL результата; подразделы `##`/`###` наследуют URL родительской секции, anchor-суффиксы `[#...]` снимаются.
   - **`/llms.txt`** — курированный markdown-индекс ссылок (title + description).
   - **Sitemap-корпус**: `robots.txt` (`Sitemap:`) опрашивается первым, затем его sitemap-кандидаты и стандартные `/sitemap.xml`, `/sitemap_index.xml`, `/wp-sitemap.xml`, `/sitemap-index.xml` качаются **одной параллельной волной** (до 10, с дедупликацией URL). Sitemap index раскрывается на уровень детей (до 6, тоже параллельно), `loc` + `lastmod`, до 5000 URL. Если sitemap нет вовсе — best-effort **Wayback CDX** (до 300 URL, таймаут 5 с).
   - **RSS/Atom** (`/feed`, `/rss.xml`, `/feed.xml`, `/atom.xml`, `/index.xml`): заголовки, ссылки, описания, даты.
   - **Двухступенчатый поиск по контенту**: IDF-пре-ранжирование URL (редкие термы запроса важнее; стемы самого домена исключаются — иначе «fastapi» в каждом URL забивает «dependency») → загрузка топ-8 страниц параллельно → `readability` + `html2md` → **BM25 по тексту страниц** с бустом заголовка → сниппеты вокруг совпадений.
   - **Ограниченный рекурсивный краул** (BFS, глубина 2): ссылки с главной → скоринг по anchor-тексту и URL (стемминг RU/EN) → загрузка топ-страниц → внутренние ссылки → второй уровень → BM25 по контенту.
   - **JS-рендер JS-only страниц** (только сборка `--features browser`): если извлечённый текст страницы подозрительно короткий (< 250 симв.) или HTML похож на JS-shell (`#root`/`#__next`/`ng-version` и т.п.), страница дополнительно рендерится в headless Chrome и уже отрендеренный DOM идёт в BM25 (и даёт ссылки для краула). Число таких рендеров на запрос ограничено `FASTSEARCH_BROWSER_MAX_RENDERS` (по умолчанию 2), рендер не запускается, если до дедлайна `docs_deep` осталось < 2 с; ошибка/таймаут рендера не ломает цепочку.
4. **Fallback**: `site:<domain> <query>` через движки → неограниченный поиск движками.

Все этапы ограничены по времени/объёму/параллельности (страницы и дети sitemap — до 8 одновременных запросов; пик памяти ограничен ~8 × 10 МБ тел). Весь `docs_deep` дополнительно ограничен **общим мягким бюджетом** `FASTSEARCH_DOCS_BUDGET_MS` (по умолчанию 12 с): каждый fetch урезается остатком бюджета, а новые стадии не стартуют после его исчерпания — накопленные результаты всё равно ранжируются и возвращаются. Ошибка любого этапа не роняет цепочку.

## Поиск по Telegram (`telegram_search`)

Отдельный инструмент с «ядром» из двух бесплатных публичных поисковиков по Telegram (без API-ключей и без аккаунта Telegram):

- **Lyzem** (`https://lyzem.com`) — основное ядро: `f=all|channels|groups|bots|telegraph|messages`, пагинация `p`, `per-page=25`; HTML-выдача парсится напрямую (robots.txt ограничений не задаёт). Посты возвращаются ссылками `t.me/<channel>/<id>`, канал извлекается в `source: @channel`.
- **TgramSearch** (`https://tgramsearch.com`) — fallback для `kind=channels|all`: каталог русскоязычных каналов с числом подписчиков, описанием и категориями; `robots.txt` разрешает `/search`.
- Официальный Bot API не умеет искать по публичным каналам/сообщениям, а веб-превью `t.me/s/<channel>` покрывает только один канал и недоступен в части сетей — поэтому используются публичные поисковики. Rate-gate 1 req/s на каждый источник; недоступность/пустая выдача Lyzem → переход на TgramSearch; `FASTSEARCH_DISABLE_ENGINES=lyzem,tgramsearch` отключает источник для диагностики.

## Качество ранжирования без моделей

Изменения, работающие во всех сборках (без `--features rerank` и без скачивания моделей):

- **BM25F** (`src/rank.rs`): кроме тела и заголовка (×3) индексируется **путь URL** (×1.5, хост игнорируется — он одинаков у всего сайта); стемы запроса длиннее 3 символов матчат стемы документа **по префиксу** с весом 0.6 (`config` ↔ `configuration`, русские словоформы); **фразовый бонус** за соседние в порядке запроса пары термов в теле (+0.8) и в заголовке (×1.5); бонус за покрытие всех термов запроса. На RuBQ (150 запросов): top-1 **0.340 → 0.393**, MRR **0.563 → 0.592**, nDCG@5 0.598 → 0.611; на корпусе FastAPI docs (158 стр., 16 RU/EN-запросов) — без изменений (0.438 MRR: 6 русских запросов без словаря не матчатся в принципе).
- **`rank_sitemap`** (`docs_platforms.rs`): стемы + префиксы вместо точного совпадения токенов, фразовый бонус за соседние термы в пути (`dependency-injection`), лёгкий штраф за глубину (каноническая страница раздела выше вложенной).
- **Даты и свежесть** (`dates.rs`): год в запросе включает фильтр свежести только если это текущий, следующий или предыдущий год (`курс доллара 2026` → month, `события 2019 года` → без фильтра); явные маркеры (`сегодня`, `последние`, `актуальный`, `latest`…) по-прежнему приоритетнее.
- **Слияние движков**: RRF + заполнение недостающих полей дублей (см. раздел выше).

## Опциональный реранкер (per-request)

В сборке `--features rerank` инструменты `web_search` и `docs_search` принимают необязательный параметр **`rerank: bool`**:

- `true` — включить стадию для этого запроса (даже если `FASTSEARCH_RERANK` не задан; `auto`-модель `ru-reranker-edge-150m`, если env не назвал другую); в `web_search` явный `rerank: true` также переключает порядок по умолчанию на `relevance`, даже если сработал фильтр свежести (сам фильтр остаётся на кандидатах; явный `sort: "date"` важнее);
- `false` — отключить стадию для этого запроса (даже если `FASTSEARCH_RERANK=auto`);
- не указан — политика из `FASTSEARCH_RERANK` (`off` по умолчанию).

Флаг входит в ключ кэша (`r0`/`r1`), поэтому выдача с реранком и без него не смешивается. При ошибке/таймауте сохраняется исходный порядок движка; если модель занята другим запросом, запрос ждёт до `FASTSEARCH_RERANK_WAIT_MS` (250 мс, `0` — сразу пропустить стадию), затем сохраняет порядок движка. Число оценённых результатов и время возвращаются в поле `rerank`.

## JS-рендеринг (`--features browser`)

Опциональная сборка (`browser = ["dep:chromiumoxide"]`): страницы, которые без JavaScript пусты (SPA на React/Vue/Next/Angular и т.п.), рендерятся в **headless Chrome/Chromium** через Chrome DevTools Protocol. Крейт [`chromiumoxide`](https://crates.io/crates/chromiumoxide) 0.9 (tokio, MIT/Apache-2.0) — самый зрелый async CDP-клиент на Rust; используется системный браузер, без Node, WebDriver и встроенного Chromium.

- **Статический путь (без браузера)**: `read_page` извлекает основной текст через `readability` + `html2md`; если результат пуст/короток — fallback на JSON-LD (`application/ld+json`: `articleBody`/`description`/`text`) и `<meta name="description">`/`og:description`.
- **Когда включается браузер** (в `read_page`): только для HTML-ответов, если разрешено robots.txt и сборка содержит `--features browser`:
  - `FASTSEARCH_BROWSER=auto` (по умолчанию) — только когда статический текст короче 250 симв. (страница пустая или JS-shell);
  - `FASTSEARCH_BROWSER=on` — рендерить всегда (полезно для SPA, отдающих «заглушку»);
  - `FASTSEARCH_BROWSER=off` — жёстко выключить (браузер не запускается);
  - параметр инструмента `render`: `true` — форсировать рендер для этого запроса, `false` — запретить, не указан — следовать `FASTSEARCH_BROWSER`.
  - После рендера контент извлекается из гидратированного DOM, в ответе `via: "browser"`.
- **Цепочка отказоустойчивости** `read_page`: direct → (browser, если `auto`/`on`/`render: true`) → Wayback Machine → Jina Reader → пустой ответ. Ошибка/таймаут браузера не роняет запрос: возвращается статический результат или срабатывают дальнейшие fallback'и. `FASTSEARCH_BROWSER_TRACE=1` логирует тайминги рендера (total/waited/picked/размеры) и причину сбоя в stderr.
- **Скорость и захват контента** (замеры: Chrome 159, Apple M4):
  - **Page pool**: вкладки переиспользуются (`goto` по существующей вкладке ~7–16 мс против 30–58 мс на `new_page` + `close`); «отравленная» вкладка (например, упавший рендерер) закрывается, и запрос один раз повторяется на свежей вкладке без перезапуска Chrome.
  - **Адаптивное ожидание вместо фиксированного `sleep(400)`**: один in-page async-скрипт ждёт, пока видимый текст появится и перестанет меняться (~100 мс тишины; максимум `FASTSEARCH_BROWSER_WAIT_MS`, по умолчанию 1000 мс; пустой `#root/#app/#__next` продолжает ждаться). Готовая страница рендерится за ~110–130 мс (было ~450–500 мс), а медленная SPA-гидрация (650 мс в тесте) теперь успевает захватиться. `ERR_ABORTED` и разрушение JS-контекста при клиентском редиректе обрабатываются повтором ожидания/извлечения.
  - **Блокировка лишних ресурсов**: шрифты, аудио/видео и известные трекеры/аналитика/реклама блокируются через `Network.setBlockedURLs` (плюс `--disable-remote-fonts`; картинки уже отключены `imagesEnabled=false`). `FASTSEARCH_BROWSER_BLOCK=off` выключает блокировку, `FASTSEARCH_BROWSER_BLOCK_EXTRA` добавляет URLPatterns.
  - **Извлечение нужного в самой странице**: тот же единственный `evaluate` выбирает лучший контейнер (`main`, `[role=main]`, `article`, `.theme-doc-markdown`, `.markdown-body`, `.md-content`, `.rst-content`, `#mw-content-text`, `.vp-doc`, `[data-pagefind-body]` и др. — по наибольшему видимому тексту), вырезает `script/style/nav/aside/footer/form/svg/canvas/iframe/[aria-hidden]/.sidebar/.toc/...` и возвращает его HTML, `document.title` и `innerText`. Это уменьшает HTML для `readability` и даёт rescue-fallback: если readability извлёк мало (< 400 симв.) при существенном `innerText`, используется видимый текст.
  - **Браузер**: запускается лениво (первый рендер ~1.4 с вместе с запуском Chrome ~0.8–1.0 с), затем переиспользуется; `FASTSEARCH_BROWSER_PREWARM=1` прогревает Chrome и одну вкладку в фоне при старте сервера.
- **Устройство**: браузер запускается **лениво** при первом рендере и переиспользуется между запросами (один процесс, `OnceLock` + `Mutex`); вкладки ограничены семафором и пулом страниц (не более `FASTSEARCH_BROWSER_TABS`, по умолчанию 1, 1–4); отключены изображения/звук/фоновые сети. При ошибке или таймауте рендера браузер сбрасывается (процесс убивается) и при следующем запросе запускается заново; если обработчик CDP-соединения завершился (Chrome упал), это обнаруживается при следующем рендере, и браузер перезапускается. Каждый запуск получает собственный временный `--user-data-dir` (`fastsearch-chrome-<pid>-<n>`), который удаляется при сбросе. Поиск браузера: `FASTSEARCH_CHROME_PATH` / `CHROME`, иначе авто-детект chromiumoxide (PATH и стандартные пути macOS/Windows/Linux).
- **В `docs_search`** (`docs_deep`) рендер срабатывает автоматически для JS-shell страниц (см. раздел выше), с лимитом `FASTSEARCH_BROWSER_MAX_RENDERS` (по умолчанию 2 на запрос) и только пока до дедлайна `FASTSEARCH_DOCS_BUDGET_MS` остаётся ≥ 2 с.
- **Почему не другой крейт**: `headless_chrome` — блокирующий API (нужен `spawn_blocking`); `fantoccini`/`thirtyfour` требуют chromedriver/geckodriver; `wry`/WebKit требует GUI main-thread; `rquickjs`/`boa_engine` — JS-движки без DOM/layout, реальные SPA не рендерят; Servo/Blitz не готовы для произвольных сайтов.
- **Без фичи** `browser` бинарник не тянет зависимость и не запускает Chrome; поле `render` в схеме остаётся, но рендер всегда отключён.

## arXiv

`arxiv` — официальный публичный Atom API (`export.arxiv.org`, ~3 с между запросами, rate-gate):

- Поля: `all | title | author | abstract | category` (`ti:` / `au:` / `abs:` / `cat:`); можно передать готовое выражение arXiv с `:` — оно уйдёт как есть.
- Фильтры: `category` (например `cs.CL`, `cs.LG`, `stat.ML`), `from_date` / `to_date` (`YYYY-MM-DD` → `submittedDate:[YYYYMMDDHHMM TO YYYYMMDDHHMM]`).
- Сортировка: `relevance | date`; `count` 1–100.
- Возвращает: `arxiv_id`, `title`, `authors`, `published`, `updated`, `primary_category`, `categories`, `abs_url`, `pdf_url`, `comment`, `journal_ref`, `doi`, `summary`, `search_query`, `total_results`.

## Как результаты выглядят в чате

Каждый инструмент возвращает **два представления одного и того же ответа**:

- **`structuredContent`** — типизированный JSON-документ по `outputSchema`
  инструмента (программные вызыватели, PTC-режим, валидация схем);
- **один `text`-блок** — компактный Markdown: именно его читает модель и
  показывает чат-интерфейс пользователю.

Реальный вызов `web_search` (`count: 3`) в транскрипте выглядит так:

```markdown
**web_search** «rust async runtime» — 3 results · 2.5 s
lang: en · engines: brave

1. [The Async Ecosystem - Asynchronous Programming in Rust](https://rust-lang.github.io/async-book/08_ecosystem/00_chapter.html) — rust-lang.github.io · brave
   Popular Async Runtimes: Tokio: A popular async ecosystem with HTTP, gRPC, and tracing frameworks. async-std: A crate that provides asynchronous counterparts to standard library components.

2. [The State of Async Rust: Runtimes | corrode Rust Consulting](https://corrode.dev/blog/async/) — corrode.dev · 2026-07-30 · brave
   But to label Tokio merely as a runtime would be an understatement. Tokio stands as Rust’s canonical async runtime.

3. [Tokio - An asynchronous Rust runtime](https://tokio.rs/) — tokio.rs · brave
   Tokio is a runtime for writing reliable asynchronous applications with Rust. It provides async I/O, networking, scheduling, timers, and more.

Engines failed: bing: empty SERP (no result cards; possible soft block)
```

Почему именно такой макет:

- **нумерованные результаты** — модель может сослаться на «результат 2», а
  пользователь быстро сканирует список;
- **заголовок — это ссылка** (`[title](url)`); пробелы и скобки в URL
  кодируются, поэтому википедийные ссылки вида `(disambiguation)` не ломаются;
- **одна строка метаданных на результат**: `домен · источник · дата · движок ·
  статистика` (пустые поля просто опускаются);
- **сниппет** схлопывается в одну строку и обрезается до 240 символов;
- **шапка** содержит число результатов, время, язык, свежесть/сортировку,
  сработавшие движки, модель и время реранка, а также `cached` при ответе из
  TTL-кэша;
- **частичные сбои** идут в конце блока (`Engines failed: …` / `Sources failed: …`),
  чтобы модель видела, что ответ неполный и кто именно отказал;
- `read_page` отдаёт `# Заголовок`, затем `url · via: direct · text/html · N chars`,
  затем сам чистый текст;
- `arxiv` показывает `[PDF]` рядом со ссылкой на абстракт, авторов, дату,
  категории и аннотацию; `hf_search` сжимает статистику
  (`16.7M downloads · 1.1k likes`); `wayback` форматирует метки времени
  (`2026-12-18 02:04:54`) и сортирует новые снимки первыми.

Для тех же результатов Markdown-блок примерно на треть меньше JSON — больше
контекстного окна остаётся на полезную работу. Копия в `structuredContent`
всегда остаётся полным типизированным документом. Переменная
`FASTSEARCH_OUTPUT=json` возвращает в текстовый блок сырой JSON (для старых
клиентов, которые парсят текст).

## Сравнение с keyless open-source веб-поисками

Только та же категория: открытые проекты, которые ищут в вебе **без API-ключей** (без платных поисковых API и обязательных ключей). Звёзды и лицензии — на 18.12.2026. Все они хороши по-своему; таблица о *форме* — что нужно запускать и что получает MCP-клиент.

| Проект | ★ | Стек / лицензия | Что это | На чём работает |
|---|---|---|---|---|
| [SearXNG](https://github.com/searxng/searxng) | 40.6k | Python, AGPL-3.0 | Метапоиск: веб-UI + JSON API поверх 70+ движков | Свой инстанс (Docker/Python) или публичный |
| [Vane / Perplexica](https://github.com/ItzCrazyKns/Vane) | 38.6k | TypeScript, MIT | AI-движок ответов и ресёрча поверх SearXNG + LLM | Docker + SearXNG + LLM (локальная Ollama или ключ) |
| [Whoogle](https://github.com/benbusby/whoogle-search) (archived) | 11.5k | Python, MIT | Прокси-UI для выдачи Google | Свой инстанс |
| [Wigolo](https://github.com/KnockOutEZ/wigolo) | 5.7k | TypeScript | Keyless MCP для поиска, fetch, краула и ресёрча кодинг-агентами: 18 адаптеров, rank fusion, опциональный on-device реранкер | Node/Docker |
| [AnySearch MCP](https://github.com/anysearch-ai/anysearch-mcp-server) | 2.06k | Node, Apache-2.0 | Унифицированный keyless-поиск как MCP (анонимный тир с лимитами по IP; ключ опционален) | npx / Node |
| [Open-WebSearch](https://github.com/Aas-ee/open-webSearch) | 1.95k | TypeScript, Apache-2.0 | Keyless мультидвижковый MCP/CLI/демон (Bing, DuckDuckGo, Brave, Exa, Sogou) + Playwright-браузер | Node/npx или Docker |
| [Mwmbl](https://github.com/mwmbl/mwmbl) | 1.9k | Python, AGPL-3.0 | Открытая поисковая система со своим краулом и индексом | Свой инстанс или публичный |
| [duckduckgo-mcp-server](https://github.com/nickclyde/duckduckgo-mcp-server) | 1.6k | Python, MIT | MCP-сервер только по DuckDuckGo | Python/uvx |
| [mcp-searxng](https://github.com/ihor-sokoliuk/mcp-searxng) | 1.4k | TypeScript, MIT | MCP-обёртка над вашим SearXNG | Запущенный SearXNG + Node |
| [crw](https://github.com/fastcrw/crw) | 1.4k | Rust, AGPL-3.0 | Scraper/краулер/поисковый API с MCP-сервером (self-hosted; облачный тир — с ключом) | Свой бинарник или облако |
| [web-search-mcp](https://github.com/mrkrsl/web-search-mcp) | 1.2k | TypeScript, MIT | Локальный keyless-поиск как MCP: Bing → Brave → DuckDuckGo через браузер | Node + Chromium/Firefox |
| [kindly-web-search-mcp-server](https://github.com/Shelpuk-AI-Technology-Consulting/kindly-web-search-mcp-server) | 408 | Python, MIT | Поиск + извлечение контента как MCP (сначала SearXNG; ключи Serper/Tavily опциональны) | Python/Docker |
| [free-search-mcp](https://github.com/sweetcornna/free-search-mcp) | 208 | Rust, MIT | Один бинарник, keyless MCP: `search`, `exec`, `ask` + scholarly/arXiv-инструменты | Rust-бинарник |
| [mcpsurfr](https://github.com/nkapila6/mcpsurfr) | 153 | Python, MIT | Поисковый MCP с локальным реранкингом на вашей машине | Python/Docker |
| [one-search-mcp](https://github.com/yokingma/one-search-mcp) | 149 | TypeScript, MIT | Мультипровайдерный поиск/скрейпинг как MCP (DuckDuckGo, Bing, SearXNG; Tavily опционален) | Node/Docker |

### Ближайшие keyless MCP-серверы рядом

| | `mcp-open-fast-websearch` | Open-WebSearch | Wigolo | free-search-mcp | duckduckgo-mcp-server | mcp-searxng |
|---|---|---|---|---|---|---|
| Один бинарник, без Node/Docker/Python | ✅ Rust (~19 МБ) | — Node/npx | — Node/Docker | ✅ Rust | — Python/uvx | — Node + SearXNG |
| Мультидвижок + failover / слияние рангов | ✅ 5 движков | ✅ | ✅ 18 адаптеров | ✅ 3 движка | — только DuckDuckGo | ✅ через SearXNG |
| Рекурсивный поиск по докам (платформы, `llms.txt`, sitemap, краул) | ✅ | — | — обычный краул | — | — | — |
| arXiv + Hugging Face + Telegram + Wayback + `read_page` | ✅ | — | — | arXiv/scholar | — | — |
| Локальный нейрореранкер | ✅ int4, CPU/GPU | — | ✅ on-device модель | — | — | — |
| JS-рендеринг в headless-браузере | ✅ системный Chrome, пул вкладок | ✅ Playwright | ✅ | ✅ Playwright-fallback | — | — |
| RU/EN-first | ✅ | — | — | — | — | — |

`✅` / `—` — то, что проект заявляет в своём репозитории на 18.12.2026 (— = не заявлено; смотрите их документацию).

**Что отличает этот сервер**

- **Один MIT-бинарник, больше ничего ставить не нужно.** Без Node, Docker, Python и инстанса SearXNG — скачал, прописал в MCP-клиент, работает. `free-search-mcp` — второй однобинарный Rust-MCP в этом списке; наш — MIT и с 9 инструментами.
- **Девять инструментов на одной поверхности.** Веб-поиск, рекурсивный поиск по докам, arXiv, Hugging Face, Telegram, Wikipedia, новости, Wayback и устойчивый `read_page` — ни один другой keyless-проект из списка не совмещает docs-deep, arXiv/HF и чтение страниц с цепочкой fallback'ов.
- **Docs-native поиск.** Определение платформы (MkDocs, Sphinx, mdBook, WordPress, MediaWiki), нативные индексы, `llms-full.txt` / `llms.txt`, sitemap + `robots.txt`, ограниченный краул, опциональный JS-рендер JS-only страниц.
- **Отказоустойчивость встроена.** Hedged fan-out (Bing → Brave → SearXNG → DDG → Mwmbl), RRF, circuit breaker по движкам, rate-gate, ретраи с учётом `Retry-After`, опциональный `thorough`-режим.
- **Опциональный локальный интеллект на Rust.** int4 cross-encoder (`ru-reranker-edge-150m`, ~95 МБ) на CPU или GPU через wgpu с обязательным CPU-фолбеком; BM25F-ранжирование вообще без модели.
- **RU/EN-first.** Русский и английский стемминг, даты, свежесть, локали и источники.

**Где другие могут подойти лучше**

- Веб-UI с 70+ движками в своём инстансе → **SearXNG**.
- Синтезированные ответы / глубокий ресёрч с LLM → **Vane / Perplexica**, **Wigolo**.
- Собственный веб-индекс → **Mwmbl**.
- Крошечный MCP под один движок → **duckduckgo-mcp-server**, **mcp-searxng**.
- Python-стек с локальным реранком → **mcpsurfr**; общий scrape/crawl API → **crw**.
- И честно: у нас нет собственного индекса и LLM-синтеза ответов, проект молодой (сообщество меньше, чем у SearXNG), а прямого head-to-head замера задержек против проектов выше нет — им нужны разные стеки и настройки. Сравнение опирается на репозитории на 18.12.2026 и на набор тестов ниже.

### Тесты и бенчмарки

Замеры на Apple M4 (24 ГБ), Chrome 159, Rust 1.100, 18.12.2026; сетевые задержки зависят от дня и вашего местоположения.

**Набор тестов**

| Набор | Что покрывает | Результат |
|---|---|---|
| Юнит-тесты | парсеры (Bing/Brave/DDG/Telegram/arXiv/RSS/JSON-LD), даты, реестр доков, BM25F, платформы документации, RRF, ретраи, rate-gate, режимы браузера, математика/квантование реранкера | 71 (default) · 72 (`browser`) · 91 (`rerank`) · 94 (`vulkan`) · **95** (`rerank,vulkan,browser`) passed; 0 failed |
| Офлайн MCP E2E | запуск настоящего бинарника: initialize, 9 инструментов со схемами/аннотациями, ошибки валидации | 3/3 passed, ~0.4 с |
| Live-набор (сеть) | 17 вызовов по всем 9 инструментам: arXiv, docs×5 (FastAPI sitemap, Sphinx, llms.txt, llms-full, Docusaurus), HF, news, read_page, Telegram×2, Wayback, web_search (RU, failover на Brave, Mwmbl, thorough), wiki | **17/17 passed**, ~37–44 с (отдельные таймауты апстримов возможны — набор живой) |
| Chrome live-тесты (`--features browser`) | контент из JS, гидрация 650 мс + обрезка boilerplate, клиентский редирект | 3/3 passed, ~4 с |

**Задержки (одиночные запросы, типичный прогон)**

| Сценарий | Замер |
|---|---|
| `web_search` RU (Bing SERP) | ~1.0–1.1 с |
| `web_search` failover (Bing отключён → Brave) | ~2.2 с |
| `web_search` `thorough: true` (все движки + RRF) | ~1.9–3.5 с |
| `web_search` Mwmbl (opt-in) | ~0.95 с |
| `docs_search` FastAPI (158 URL из sitemap, 8 страниц, BM25) | ~2.7–3.1 с |
| `docs_search` Docusaurus (1361 URL из sitemap) | ~3.8 с |
| `docs_search` Prisma `llms-full.txt` (7354 секции) | ~8.5 с |
| `telegram_search` (Lyzem, fallback TgramSearch) | ~1.0–1.7 с |
| `read_page` JS-рендер: готовая страница / SPA (гидрация 150 мс) / DOM 625 КБ | 116 / 273 / 191 мс после прогрева (первый рендер с запуском Chrome ~1.4 с) |
| BM25F-ранжирование (корпус доков, на запрос) | 7.7 мс |

**Качество ранжирования** (`tools/modelbench`, наборы по 150 запросов)

| Метод | RuBQ top-1 / MRR | MS MARCO EN top-1 / MRR | 10 SERP-сниппетов |
|---|---|---|---|
| BM25F (всегда) | 0.393 / 0.592 | 0.260 / 0.472 | — |
| + `ru-reranker-edge-150m` int4 CPU | 0.813 / 0.888 | 0.487 / 0.662 | 364–381 мс |
| + `ru-reranker-edge-150m` int4 GPU (Metal) | **0.820 / 0.894** | 0.453 / 0.650 | **195–202 мс** |

Методика: RuBQ (`ai-forever/rubq-reranking`) и MS MARCO (150 англ. запросов) — пары positive/negative пассажей; SERP-батч — топ-10 коротких сниппетов живого `web_search`. Детали и команды воспроизведения: [`tools/modelbench/README.md`](tools/modelbench/README.md).

## Установка

### Готовые бинарники — постоянные ссылки на последний релиз

В каждом релизе публикуются архивы двух видов:

- **постоянные архивы без версии в имени** — ссылки ниже никогда не меняются: каждый новый релиз публикует файлы с теми же именами, поэтому закладка, скрипт или инструкция продолжают работать без правки версии;
- **версионированные архивы** (`mcp-open-fast-websearch-v<версия>-<target>[-full].tar.gz`/`.zip`) остаются в каждом GitHub Release для закрепления конкретной версии.

| Платформа | Базовый бинарник (~19 МБ, 9 инструментов) | Full-сборка (+ локальный реранкер, GPU, JS-рендер) |
|---|---|---|
| macOS Apple Silicon | [mcp-open-fast-websearch-aarch64-apple-darwin.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-apple-darwin.tar.gz) | [mcp-open-fast-websearch-aarch64-apple-darwin-full.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-apple-darwin-full.tar.gz) |
| macOS Intel | [mcp-open-fast-websearch-x86_64-apple-darwin.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-apple-darwin.tar.gz) | [mcp-open-fast-websearch-x86_64-apple-darwin-full.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-apple-darwin-full.tar.gz) |
| Linux x86_64 | [mcp-open-fast-websearch-x86_64-unknown-linux-gnu.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-unknown-linux-gnu.tar.gz) | [mcp-open-fast-websearch-x86_64-unknown-linux-gnu-full.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-unknown-linux-gnu-full.tar.gz) |
| Linux arm64 | [mcp-open-fast-websearch-aarch64-unknown-linux-gnu.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-unknown-linux-gnu.tar.gz) | [mcp-open-fast-websearch-aarch64-unknown-linux-gnu-full.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-unknown-linux-gnu-full.tar.gz) |
| Windows x64 | [mcp-open-fast-websearch-x86_64-pc-windows-msvc.zip](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-pc-windows-msvc.zip) | [mcp-open-fast-websearch-x86_64-pc-windows-msvc-full.zip](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-pc-windows-msvc-full.zip) |

Контрольные суммы текущего релиза: [SHA256SUMS.txt](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/SHA256SUMS.txt).
Внутри архива — бинарник `mcp-open-fast-websearch`, `README.md`, `README.ru.md` и `LICENSE`. Пример прямой загрузки:

```bash
curl -fL -o fastsearch.tar.gz \
  https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-apple-darwin-full.tar.gz
```

**Установка одной строкой — macOS / Linux** (full-сборка в `~/.local/bin`, с проверкой SHA-256):

```bash
curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh
```

**Установка одной строкой — Windows x64** (PowerShell; распаковка в `%USERPROFILE%\.local\bin`, проверка SHA-256, добавление каталога в пользовательский `PATH`):

```powershell
irm https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.ps1 | iex
```

Параметры (переменные окружения, оба установщика):

- `VARIANT=default` — базовый бинарник; `VARIANT=full` — full-сборка (по умолчанию)
- `INSTALL_DIR=/usr/local/bin` — каталог установки (по умолчанию `~/.local/bin`)
- `VERSION=v1.0.2` — закрепить конкретный релиз вместо `latest`

Установщики идемпотентны и обновляют бинарник на месте: **повторный запуск той же одной строки обновляет до последнего релиза**; проверить версию — `mcp-open-fast-websearch --version`. Режим `latest` скачивает с `/releases/latest/download/…` (имена без версии, без запросов к GitHub API и лимитов).

## Сборка и запуск

```bash
cargo build --release
# бинарник: target/release/mcp-open-fast-websearch (~19 МБ, lto/strip)

# опциональные фичи (можно комбинировать):
cargo build --release --features rerank          # + локальный CPU-реранкер (candle/mistralrs-quant, int4)
cargo build --release --features vulkan          # + GPU-бэкенд реранкера (wgpu: Metal/Vulkan/DX12; CPU-фолбек всегда)
cargo build --release --features browser         # + JS-рендеринг через системный Chrome/Chromium (chromiumoxide/CDP)
cargo build --release --features "rerank,vulkan,browser"   # full-вариант
```

Для `browser` нужен установленный Chrome/Chromium (или путь в `FASTSEARCH_CHROME_PATH`) и сетевой доступ к нему локально (CDP по loopback). Без фичи `browser` ничего дополнительного не требуется.

```bash
# stdio (по умолчанию)
./target/release/mcp-open-fast-websearch

# Streamable HTTP
./target/release/mcp-open-fast-websearch --transport streamable-http --host 127.0.0.1 --port 8383
# endpoint: http://127.0.0.1:8383/mcp
```

## Подключение MCP-клиентов

Сервер работает с любым MCP-совместимым клиентом. Полные готовые инструкции для **Claude Code**, **OpenAI Codex CLI**, **Claude Desktop**, **Cursor**, **Windsurf**, **Cline**, **Gemini CLI** и **OpenCode** — в [`docs/CLIENTS.md`](docs/CLIENTS.md).

### Claude Code

```bash
# установить последний релиз и подключить для всех проектов — одной командой:
curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh && \
  claude mcp add --scope user websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# уже установлено? просто подключить:
claude mcp add --scope user websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# с опциональными реранкером и JS-рендерингом по умолчанию:
claude mcp add --scope user --env FASTSEARCH_RERANK=auto --env FASTSEARCH_BROWSER=auto \
  websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# или для запущенного Streamable HTTP-сервера:
claude mcp add --transport http --scope user websearch http://127.0.0.1:8383/mcp
```

`--scope project` запишет `.mcp.json` в репозиторий; без `--scope` используется локальный scope. Проверка: `claude mcp list` или `/mcp` внутри Claude Code. На Windows замените `"$HOME/.local/bin/mcp-open-fast-websearch"` на `"$env:USERPROFILE\.local\bin\mcp-open-fast-websearch.exe"` (PowerShell) или полный путь к `.exe` в cmd.

### OpenAI Codex CLI

```bash
# установить последний релиз и подключить — одной командой:
curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh && \
  codex mcp add websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# уже установлено? просто подключить:
codex mcp add websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# с опциональными фичами:
codex mcp add websearch --env FASTSEARCH_RERANK=auto --env FASTSEARCH_BROWSER=auto \
  -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

codex mcp list
```

Или вручную в `~/.codex/config.toml` (замените `/Users/<you>` на свой домашний каталог; на Windows — `C:\\Users\\<you>\\.local\\bin\\mcp-open-fast-websearch.exe`):

```toml
[mcp_servers.websearch]
command = "/Users/<you>/.local/bin/mcp-open-fast-websearch"
args = ["--transport", "stdio"]
env = { FASTSEARCH_RERANK = "auto", FASTSEARCH_BROWSER = "auto" }
```

### Универсальный JSON (Claude Desktop, Cursor, Windsurf, Cline, ...)

```json
{
  "mcpServers": {
    "websearch": {
      "command": "/Users/<you>/.local/bin/mcp-open-fast-websearch",
      "args": ["--transport", "stdio"],
      "env": {
        "FASTSEARCH_RERANK": "auto",
        "FASTSEARCH_BROWSER": "auto"
      }
    }
  }
}
```

Для Windows: `"command": "C:\\Users\\<you>\\.local\\bin\\mcp-open-fast-websearch.exe"`. Пути к конфигам каждого клиента и подключение по HTTP — в [`docs/CLIENTS.md`](docs/CLIENTS.md).

### Streamable HTTP

```bash
mcp-open-fast-websearch --transport streamable-http --host 127.0.0.1 --port 8383
# MCP endpoint: http://127.0.0.1:8383/mcp
```

`FASTSEARCH_RERANK=auto` включает локальный реранкер для всех вызовов `web_search`/`docs_search` (full-сборка; модель скачивается один раз при первом использовании). `FASTSEARCH_BROWSER=auto` разрешает `read_page` использовать headless Chrome только для JS-only страниц (full-сборка с установленным Chrome); `FASTSEARCH_BROWSER_PREWARM=1` прогревает Chrome при старте сервера.

### Переменные окружения

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `FASTSEARCH_TRANSPORT` | `stdio` | `stdio` \| `streamable-http` |
| `FASTSEARCH_HOST` / `FASTSEARCH_PORT` | `127.0.0.1` / `8383` | адрес HTTP-транспорта |
| `FASTSEARCH_SEARXNG_URL` | — | свой SearXNG (JSON API); публичные инстансы — только последний рубеж |
| `FASTSEARCH_HF_HOSTS` | `huggingface.co,hf-mirror.com` | хосты HF API (перебор по очереди) |
| `FASTSEARCH_CACHE_TTL` | `900` | TTL кэша, сек |
| `FASTSEARCH_CACHE_DIR` | `~/.cache/fastsearch` | каталог дискового кэша |
| `FASTSEARCH_ENGINE_TIMEOUT` | `6.0` | таймаут движка, сек (Brave получает +3 с на разрешение ссылок); ретраи укладываются в этот бюджет |
| `FASTSEARCH_RETRY_ATTEMPTS` | `2` | число повторных попыток после 429/5xx/сетевой ошибки (0–4; 0 отключает ретраи) |
| `FASTSEARCH_RETRY_BASE_MS` | `350` | базовая пауза экспоненциального backoff, мс (jitter ±50%) |
| `FASTSEARCH_RETRY_MAX_MS` | `3000` | максимальная пауза backoff, мс |
| `FASTSEARCH_RETRY_AFTER_MAX_MS` | `5000` | максимальный `Retry-After`, который готовы выждать; больше — не ретраим |
| `FASTSEARCH_RETRY_TRACE` | — | `1` — логировать ретраи и паузы в stderr |
| `FASTSEARCH_DOCS_BUDGET_MS` | `12000` | мягкий бюджет всего `docs_deep` (sitemap + страницы + краул); `off`/`0` — без дедлайна |
| `FASTSEARCH_DISABLE_ENGINES` | — | список движков через запятую, которые не опрашивать (например `bing` — проверить failover на Brave; `lyzem,tgramsearch` — проверить fallback Telegram) |
| `FASTSEARCH_MWMBL` | — | `1 \| on \| true \| auto` — включить opt-in движок Mwmbl (независимый индекс; результаты CC BY-NC-SA 4.0, анонимно 1000 req/мес, 1 req/s) |
| `FASTSEARCH_MWMBL_KEY` | — | бесплатный ключ Mwmbl (2000 req/мес, 5 req/s) |
| `FASTSEARCH_IGNORE_ROBOTS` | — | `1` — не проверять robots.txt в `read_page` |
| `FASTSEARCH_RERANK` | `off` | `--features rerank`: `off \| auto \| edge \| mmarco \| lupe` — глобальная политика реранка; `auto` = `ru-reranker-edge-150m` для RU и EN |
| `FASTSEARCH_RERANK_TOP` | `12` | сколько верхних результатов оценивает реранкер (2–30) |
| `FASTSEARCH_RERANK_TIMEOUT_MS` | `800` | таймаут стадии; при превышении порядок движка сохраняется |
| `FASTSEARCH_RERANK_WAIT_MS` | `250` | сколько ждать занятую модель другого запроса (0 = сразу пропустить стадию) |
| `FASTSEARCH_RERANK_PREWARM` | вкл., если `FASTSEARCH_RERANK` не `off` | загружает модель реранкера (и GPU-бэкенд) при старте сервера, чтобы первый поиск не платил за холодную загрузку (~1.5–2 с на M4); `0 \| off \| false \| no` — отключить |
| `FASTSEARCH_RERANK_INT4` | `all` | `all \| weights \| off` — int4-реквантование Q8_0 весов при загрузке (CPU: Q4_K/Q5_0; GPU всегда int4) |
| `FASTSEARCH_RERANK_GPU` | вкл. | `--features vulkan`: `off \| cpu` отключает GPU-бэкенд (CPU-фолбек всегда) |
| `FASTSEARCH_MODEL_DIR` | `~/.cache/fastsearch/models` | каталог моделей реранкера |
| `FASTSEARCH_BROWSER` | `auto` | `--features browser`: `off \| auto \| on` — политика JS-рендера (`auto` — только JS-shell/пустые/короткие страницы; `on` — всегда; `off` — жёстко выключить) |
| `FASTSEARCH_BROWSER_TIMEOUT_MS` | `15000` | таймаут одного рендера страницы (2000–60000); при превышении браузер сбрасывается, запрос идёт по обычной цепочке |
| `FASTSEARCH_BROWSER_WAIT_MS` | `1000` | максимальное ожидание после `load`, пока видимый текст не появится и не стабилизируется (~100 мс тишины; остановка раньше); `0` — без ожидания; ≤ 5000 |
| `FASTSEARCH_BROWSER_BLOCK` | — | `off \| 0 \| false \| no` — отключить блокировку шрифтов/медиа/трекеров (по умолчанию включена) |
| `FASTSEARCH_BROWSER_BLOCK_EXTRA` | — | дополнительные URLPatterns для `Network.setBlockedURLs` через запятую (например `*://ads.example.com/*`) |
| `FASTSEARCH_BROWSER_PREWARM` | — | `1 \| on \| true \| yes` — запустить Chrome и одну вкладку в фоне при старте сервера |
| `FASTSEARCH_BROWSER_MAX_RENDERS` | `2` | сколько JS-shell страниц `docs_deep` может рендерить за запрос (0–20; 0 — выключить рендер в docs) |
| `FASTSEARCH_BROWSER_TABS` | `1` | число одновременных вкладок браузера (1–4) |
| `FASTSEARCH_BROWSER_NO_SANDBOX` | — | `1 \| on \| true \| yes` — запускать Chrome с `--no-sandbox` (для root/контейнеров) |
| `FASTSEARCH_BROWSER_TRACE` | — | `1` — логировать ошибки рендера в stderr |
| `FASTSEARCH_CHROME_PATH` / `CHROME` | авто-детект | путь к исполняемому файлу Chrome/Chromium (если файл существует) |
| `FASTSEARCH_OUTPUT` | `markdown` | формат текстового блока `content`: `markdown` (компактный вывод для чата) \| `json` (сырой JSON-документ; `structuredContent` всегда JSON) |

## Архитектура

```
src/
  main.rs            точка входа: CLI, stdio / Streamable HTTP (axum)
  server.rs          rmcp-сервер: 9 инструментов, output-схемы, annotations, кэш
  lib.rs             экспорт модулей
  types.rs           SearchResult / EngineError / EngineResult
  lang.rs            профили локалей RU/EN (mkt, setlang, kl, hl/gl/ceid, wiki, Accept-Language)
  dates.rs           извлечение дат (ISO, RU/EN относительные и абсолютные, URL), freshness-детект, сортировка
  cache.rs           TTL-кэш: moka + диск
  http.rs            клиенты (reqwest, primp), rate-gate, circuit-breaker, политика ретраев (429/Retry-After/5xx), нормализация URL
  rank.rs            токенизация, стемминг RU/EN, BM25, сниппеты
  rerank.rs          нативный реранкер (--features rerank/vulkan): ModernBERT, int4, CPU/GPU (wgpu)
  browser.rs         опциональный JS-рендер (--features browser): chromiumoxide/CDP, lazy Chrome, page pool, умное ожидание, блокировка ресурсов, извлечение main-контейнера, reset
  docs_registry.rs   реестр официальных доков (287 записей / 474 алиаса)
  docs_platforms.rs  детект платформ доков + нативный поиск (mkdocs/sphinx/mdbook/mediawiki/wordpress)
  docs_deep.rs       глубокий поиск: llms.txt/llms-full.txt, sitemap/robots/feed, контент-BM25, краул, JS-shell рендер (опц.)
  extract.rs         read_page: robots.txt, readability + html2md, JSON-LD/meta fallback, direct → browser (опц.) → Wayback → Jina
  engines/
    bing.rs          Bing SERP (HTML), декодирование ck/a-редиректов, фильтры свежести
    brave.rs         Brave Search SERP + параллельное разрешение /go/v1-ссылок (Referer → 302)
    ddg.rs           DuckDuckGo HTML через primp (Chrome-отпечаток), 202 = anomaly
    searxng.rs       приватный инстанс + public fallback (retry на 429)
    wikipedia.rs     MediaWiki API
    google_news.rs   Google News RSS + Bing News RSS
    huggingface.rs   HF Hub API (models/datasets/spaces) с перебором хостов
    arxiv.rs         arXiv Atom API: build_query, parse_atom, search_papers
    telegram.rs      Telegram: Lyzem (каналы/группы/боты/посты/telegraph) + TgramSearch fallback
    wayback.rs       closest + CDX snapshots
```

## Тесты

```bash
cargo test --lib                                   # 71 юнит-тест (парсеры, даты, реестр, BM25F, платформы, RRF-слияние, robots, Brave, rate-gate, ретраи, Telegram, extract/JS-shell, extract_rendered)
cargo test --lib --features rerank                 # + реранкер: токенизатор, GEMM/квантование, флаги rerank (91; 7 ignored — parity/GPU/bench)
cargo test --lib --features vulkan                 # + GPU-бэкенд (wgpu: Metal/Vulkan/DX12) (94; 10 ignored)
cargo test --lib --features browser                # + browser-режимы и блокировка ресурсов (72; 4 ignored — 3 live-теста Chrome + bench)
cargo test --lib --features browser -- --ignored --test-threads=1   # live-тесты Chrome: JS-рендер, гидрация 650 мс + обрезка boilerplate, клиентский редирект
cargo test --test mcp_stdio offline_tools_list     # E2E: spawn бинарника, initialize, tools/list, схемы/аннотации

# live-тесты (сеть): по одному, иначе движки конкурируют за rate-gate
cargo test --test mcp_stdio -- --ignored --test-threads=1 --nocapture

# BM25 на кэшах modelbench (RuBQ 150 + корпус FastAPI docs 158 стр.)
cargo test --release --lib -- --ignored --nocapture bench_bm25
```

Live-покрытие: `arxiv`, `web_search` (RU), `web_search` failover (Bing отключён → Brave), `web_search` Mwmbl (opt-in) и `thorough`-режим, `news`, `wiki`, `docs_search` (FastAPI → sitemap+content; docs.python.org → sphinx; react.dev → llms.txt; prisma.io/docs → llms-full; docusaurus.io → sitemap+content), `telegram_search` (Lyzem каналы/сообщения; fallback TgramSearch при отключённом Lyzem), `hf_search`, `read_page`, `wayback`, `read_page` с JS-рендером (`--features browser`: локальный сервер с JS-вставкой → `via: "browser"` как в `auto`, так и при `render: true`), lib-тесты Chrome (`--features browser --lib -- --ignored`: JS-рендер, ожидание гидрации 650 мс + обрезка boilerplate, клиентский редирект).

## Исследование лёгких CPU-моделей (эмбеддинги/реранкеры)

В `tools/modelbench` — отдельный крейт-бенчмарк (fastembed 8 / ONNX Runtime, только CPU):

- **RuBQ reranking** (`ai-forever/rubq-reranking`, 1551 русскоязычный запрос, positive/negative пассажи ~350–460 символов): BM25 vs эмбеддинги (`rubert-tiny2`, `multilingual-e5-small` int8) vs cross-encoder реранкеры.
- **MS MARCO (EN)** — 150 английских запросов, тот же протокол (mode `web-cand`).
- **Латентность на SERP-масштабе** (10 коротких title+snippet) и живой пример реранка выдачи Bing.

Запуск:

```bash
cd tools/modelbench
cargo run --release -- prepare    # корпус + модели в ~/.cache/fastsearch-modelbench
cargo run --release -- run        # оценка на корпусе FastAPI docs (BM25/эмбеддинги/реранкеры/гибриды)
cargo run --release -- web        # RuBQ web-reranking + SERP-латентность + живой Bing
cargo run --release -- web-cand  # выбор единственной мультиязычной модели: RuBQ (RU) + MS MARCO (EN)
```

Итоговый отбор единственной мультиязычной модели (`web-cand`, int8 ONNX, 150 запросов на язык, CPU Apple Silicon):

| Кандидат | RU top-1 / MRR | EN top-1 / MRR | Латентность RU / EN |
|---|---|---|---|
| BM25 (базовый ранкер) | 0.340 / 0.563 | 0.227 / 0.449 | ~0 мс |
| **`ru-reranker-edge-150m`** (дистилляция multilingual bge-reranker-v2-m3) | **0.820 / 0.892** | 0.473 / 0.653 | 912 / 440 мс |
| `gte-multilingual-reranker-base` (XLM-R, 278M) | 0.773 / 0.869 | **0.493 / 0.669** | 615 / 279 мс |
| `mmarco-mMiniLMv2-L12` (XLM-R, 118M) | 0.727 / 0.829 | 0.460 / 0.641 | 261 / 119 мс |
| `lupe-multilingual-reranker-small` (ModernBERT, 141M, 36 языков) | 0.727 / 0.834 | 0.447 / 0.636 | 542 / 232 мс |
| `ms-marco-MiniLM-L-6-v2` (только EN) | 0.280 / 0.494 | 0.553 / 0.704 | 296 / 57 мс |

Вывод: **одна мультиязычная модель на все языки — `ru-reranker-edge-150m`**: лучший результат и на RU (0.820/0.892), и второй на EN среди мультиязычных (0.473/0.653, уступая только 278M `gte-multilingual` c разницей 0.02 top-1), при наименьшем размере (150M) и уже готовом Q8 GGUF в нативном движке. `FASTSEARCH_RERANK=auto` теперь реранкает **одной моделью для RU и EN** (раньше — RU → edge, EN → mmarco). Альтернативы остаются явными опциями: `mmarco` (быстрый тир, 60 мс/8 док.), `lupe` (настоящий мультиязычный на 36 языков; чекпойнт safetensors конвертируется в GGUF Q8_0 нативно при первом использовании — `src/rerank/safetensors.rs`), `edge` (явный выбор дефолта).

Реранкер не исправляет пустую/нерелевантную выдачу движка — нужны кандидаты. Подробности, живой Bing-пример и рекомендуемая схема интеграции (`--features rerank`, `FASTSEARCH_RERANK`) — в [`tools/modelbench/README.md`](tools/modelbench/README.md).

Опциональный GPU-бэкенд: `--features vulkan` (wgpu 31: Metal на macOS, Vulkan на Linux/Windows, DX12) — тот же ModernBERT-forward на WGSL compute-шейдерах, веса int4 (~95 МБ вместо ~570 МБ f32), CPU всегда остаётся фолбеком (любая ошибка инициализации/батча/таймаут → CPU-движок; `FASTSEARCH_RERANK_GPU=off|cpu` отключает). На Apple M4 (Metal) RuBQ-150: top-1 0.820 / MRR 0.894 против 0.813 / 0.888 на CPU-int4, медиана 798 против 1498 мс; SERP-батч 10 сниппетов — 195–202 против 364–381 мс. Детали, parity-тесты и оговорки — в [`tools/modelbench/README.md`](tools/modelbench/README.md).

**Нативные эмбеддинги — прототип, в сервер не включены.** В ходе работы был реализован и измерен нативный CPU-биэнкодер `multilingual-e5-small` (GGUF Q8_0 → int4, mean-pooling, L2-нормализация, компактный токенизатор): RuBQ (150) top-1 0.747 / MRR 0.844 против 0.753 / 0.847 у ONNX int8 и 0.820 / 0.894 у реранкера; корпус FastAPI docs MRR 0.723 против 0.438 у BM25; ~230 мс на батч из 10 коротких SERP-сниппетов и ~85 МБ весов + кэш эмбеддингов. От отдельной стадии эмбеддингов в сервере отказались: для веб-поиска cross-encoder `ru-reranker-edge-150m` даёт лучшее качество за сопоставимое время (200–360 мс на 10 сниппетов), а биэнкодер добавлял бы ещё один путь загрузки моделей и памяти без выигрыша. Модель остаётся в `tools/modelbench` (включая опыт на корпусе документации).

## Лицензии и источники

- Код: **MIT** (см. `LICENSE`).
- Данные, которые отдают инструменты, принадлежат их источникам: Wikipedia (CC BY-SA), arXiv (метаданные — CC0, тексты — лицензии авторов), Hugging Face (лицензии моделей/датасетов), Internet Archive; результаты поисковых движков — как в обычном браузере, без обхода paywall/капч и с rate-gate.
- Rust-крейты: `rmcp` (MIT/Apache-2.0), `reqwest` (MIT/Apache-2.0), `primp` (MIT/Apache-2.0), `scraper` (ISC), `readability` (MIT), `html2md` (MIT), `rss` (MIT/Apache-2.0), `quick-xml` (MIT/Apache-2.0), `moka` (MIT/Apache-2.0), `axum` (MIT), `chromiumoxide` (MIT/Apache-2.0, только с `--features browser`), `fastembed` (Apache-2.0) — только в `tools/modelbench`.
- В `tools/modelbench` скачиваемые модели: `ru-reranker-edge-150m` (Apache-2.0), `mmarco-mMiniLMv2` (производная от multilingual MS MARCO / MiniLM), `rubert-tiny2` (MIT), `multilingual-e5-small` (MIT), `lupe-multilingual-reranker-small` (Apache-2.0), `gte-multilingual-reranker-base` (MIT), `ms-marco-MiniLM-L-6-v2` (MIT).

## Известные ограничения

- DuckDuckGo HTML-эндпоинт сейчас отвечает `202` (anomaly-челлендж) даже на Chrome-отпечаток `primp` — движок оставлен последним рубежом и честно репортится в `engines_failed`; рабочий второй движок — **Brave Search** (SERP ~2–4 с, поэтому запускается с задержкой и отменяется, если Bing уже дал полную выдачу; ссылки разрешаются через `Referer` → `302`; неразрешившиеся карточки отбрасываются, семантические breadcrumb-URL не фабрикуются).
- Публичные SearXNG-инстансы часто отвечают `429` — используются только как последний fallback при пустой выдаче.
- arXiv просит ~3 с между запросами — rate-gate это соблюдает.
- Wayback CDX иногда отвечает «Temporarily Offline»/медленно — таймауты ограничены, ошибка не фатальна.
- Google SERP — JS-only и не парсится; вместо него Bing/Brave/SearXNG/DDG.
- Brave требует `Referer` со страницы поиска, иначе cloak-эндпоинт отдаёт interstitial вместо `302` — движок всегда передаёт URL выполненного поиска; при пейджинге (`offset=`) ссылки второй страницы разрешаются с `Referer` этой же страницы.
- JS-рендеринг (`--features browser`) требует установленный системный Chrome/Chromium и локальный CDP; это самая тяжёлая стадия: первый рендер включает запуск Chrome (~0.8–1.0 с; при `FASTSEARCH_BROWSER_PREWARM=1` он прогревается заранее при старте сервера), последующие рендеры — ~0.1–0.3 с на страницу. В `auto` рендер включается только для JS-shell/пустых страниц, в `docs_deep` — не более `FASTSEARCH_BROWSER_MAX_RENDERS` страниц и не в последние 2 с дедлайна. Рендер не обходит paywall/капчи; если браузер недоступен или упал, запрос деградирует к статическому HTML → Wayback → Jina.
- Страницы, полностью закрытые Cloudflare/капчей или требующие логина, не читаются ни статически, ни через headless Chrome; `read_page` в этом случае возвращает пустой контент с `via: "none"`.

## Поддержать проект

Если сервер сэкономил вам счёт за API или пару вкладок браузера:

- ⭐ **Поставьте звезду репозиторию** — звёзды помогают другим разработчикам агентов находить keyless-поиск.
- 🐛 **Сообщайте о поломках** — HTML поисковиков часто меняется; issue с названием движка и упавшим запросом бесценен.
- 🔧 **Контрибьютьте** — новые keyless-движки, платформы документации и бенчмарки приветствуются; см. [CONTRIBUTING.md](CONTRIBUTING.md). **AI-агентам:** начните с [`AGENTS.md`](AGENTS.md) — карта проекта, сборка/тесты, самостоятельное подключение к MCP-клиентам, правила изменений и релизный процесс.
- 📣 **Расскажите о своём сетапе** — ссылка на репозиторий в MCP-конфиге или короткий пост очень помогают.

[![Star mcp-open-fast-websearch](https://img.shields.io/badge/⭐%20Star-mcp--open--fast--websearch-38bdf8?style=for-the-badge)](https://github.com/empatraai/mcp-open-fast-websearch/stargazers)
