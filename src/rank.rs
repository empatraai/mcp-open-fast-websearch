//! Lightweight bilingual (RU/EN) text ranking: tokenization, light suffix
//! stemming, BM25 scoring with title boost, and query-centered snippets.
//!
//! Used by the deep in-site documentation search and by the client-side
//! platform indexes (MkDocs, sitemap ranking, crawl).

use std::collections::HashSet;

const K1: f64 = 1.2;
const B: f64 = 0.75;
/// A title token counts as much as this many body tokens.
pub const TITLE_BOOST: f64 = 3.0;
/// A URL-path token counts as much as this many body tokens.
pub const URL_BOOST: f64 = 1.5;
/// A prefix-matched stem (query stem of 4+ chars matched at the start of a
/// longer document stem) counts this fraction of an exact term hit.
const PREFIX_WEIGHT: f64 = 0.6;
/// Bonus per matched adjacent query-stem pair in the body ("dependency
/// injection", "внедрение зависимостей").
const PHRASE_BONUS: f64 = 0.8;
/// A phrase pair matched in the title is worth this many body pairs.
const TITLE_PHRASE_MULT: f64 = 1.5;
/// Bonus when every query term is present in the document.
const COVERAGE_BONUS: f64 = 1.5;

const EN_STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "how", "what", "why", "when", "where", "which", "from", "into",
    "using", "use", "vs", "an", "of", "to", "in", "on", "is", "are", "it", "this", "that", "be",
    "by", "or", "as", "at", "do", "does", "can", "my", "you", "your", "we", "our", "about",
];

const RU_STOPWORDS: &[&str] = &[
    "как",
    "что",
    "для",
    "это",
    "или",
    "при",
    "про",
    "чтобы",
    "где",
    "когда",
    "почему",
    "зачем",
    "какой",
    "какая",
    "какие",
    "через",
    "после",
    "перед",
    "между",
    "также",
    "если",
    "то",
    "на",
    "во",
    "со",
    "ко",
    "об",
    "от",
    "до",
    "по",
    "из",
    "за",
    "под",
    "над",
    "не",
    "ни",
    "но",
    "да",
    "же",
    "бы",
    "ли",
    "мы",
    "вы",
    "он",
    "она",
    "они",
    "его",
    "ее",
    "их",
    "этом",
    "этой",
    "этого",
];

const RU_ENDINGS: &[&str] = &[
    "ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими", "ов", "ев", "ей", "ах", "ях", "ом",
    "ем", "ой", "ый", "ий", "ая", "яя", "ое", "ее", "ые", "ие", "ую", "юю", "а", "я", "ы", "и",
    "е", "о", "у", "ю", "ь",
];

/// A document in the in-site corpus.
#[derive(Clone, Debug, Default)]
pub struct Doc {
    pub url: String,
    pub title: String,
    pub body: String,
    pub lastmod: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Ranked {
    pub index: usize,
    pub score: f64,
}

/// Lowercase alphanumeric tokens (Unicode-aware: works for Cyrillic).
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= 2)
        .map(|t| t.to_lowercase())
        .collect()
}

/// Light suffix stemmer: enough to match "dependencies"↔"dependency",
/// "installation"↔"install", "документация"↔"документации".
pub fn stem(token: &str) -> String {
    if token.is_ascii() {
        let mut t = token.to_string();
        if t.len() > 7 && t.ends_with("ation") {
            t.truncate(t.len() - 5);
        } else if t.len() > 5 && t.ends_with("ing") {
            t.truncate(t.len() - 3);
        } else if t.len() > 4 && t.ends_with("ies") {
            t.truncate(t.len() - 3);
            t.push('y');
        } else if t.len() > 4 && (t.ends_with("ed") || t.ends_with("es")) {
            t.truncate(t.len() - 2);
        } else if t.len() > 3 && t.ends_with('s') && !t.ends_with("ss") {
            t.truncate(t.len() - 1);
        }
        if t.len() > 4 && t.ends_with('e') {
            t.truncate(t.len() - 1);
        }
        return t;
    }
    for ending in RU_ENDINGS {
        if let Some(rest) = token.strip_suffix(ending) {
            if rest.chars().count() >= 3 {
                return rest.to_string();
            }
        }
    }
    token.to_string()
}

fn is_stopword(token: &str) -> bool {
    EN_STOPWORDS.contains(&token) || RU_STOPWORDS.contains(&token)
}

/// Query terms as stems: stopwords dropped, duplicates removed. If the query
/// consists only of stopwords, all its tokens are kept.
pub fn query_stems(query: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for token in tokenize(query) {
        if is_stopword(&token) {
            continue;
        }
        let s = stem(&token);
        if !out.contains(&s) {
            out.push(s);
        }
    }
    if out.is_empty() {
        for token in tokenize(query) {
            let s = stem(&token);
            if !out.contains(&s) {
                out.push(s);
            }
        }
    }
    out
}

/// Stems of a text as a set.
pub fn stem_set(text: &str) -> HashSet<String> {
    tokenize(text).iter().map(|t| stem(t)).collect()
}

/// Number of distinct query stems present in a precomputed stem set.
pub fn match_count(qstems: &[String], stems: &HashSet<String>) -> usize {
    qstems.iter().filter(|q| stems.contains(*q)).count()
}

/// Score a text (title/URL/anchor/description) against a query: distinct stem
/// hits, with prefix matching for query stems of length >= 4.
pub fn score_text(query: &str, text: &str) -> f64 {
    let qstems = query_stems(query);
    score_against(&qstems, &stem_set(text))
}

fn score_against(qstems: &[String], stems: &HashSet<String>) -> f64 {
    let mut hits = 0usize;
    for q in qstems {
        if stems.contains(q)
            || (q.chars().count() >= 4 && stems.iter().any(|t| t.starts_with(q.as_str())))
        {
            hits += 1;
        }
    }
    hits as f64
}

/// Tokens of a URL path (`/tutorial/dependency-injection/` → tutorial,
/// dependency, injection). The host is ignored: it repeats in every page of a
/// site and carries no discriminative signal.
fn url_tokens(url: &str) -> Vec<String> {
    if url.is_empty() {
        return Vec::new();
    }
    let Ok(parsed) = url::Url::parse(url) else {
        return Vec::new();
    };
    tokenize(parsed.path())
}

/// Accumulate BM25 term frequencies for one field (body/title/url):
/// `tf[j] += weight` for an exact stem hit, `weight * PREFIX_WEIGHT` for a
/// prefix hit. Returns `(token_count, matched_adjacent_query_pairs)` where the
/// bitmask has bit `j` set when tokens match query stems `j` and `j+1` in
/// order (up to 64 query stems — more than any real query).
fn accumulate_field<'a>(
    tokens: impl Iterator<Item = String> + 'a,
    weight: f64,
    qstems: &[String],
    qlens: &[usize],
    tf: &mut [f64],
) -> (f64, u64) {
    let mut count = 0.0;
    let mut prev_mask = 0u64;
    let mut pairs = 0u64;
    for tok in tokens {
        count += 1.0;
        let mut mask = 0u64;
        for (j, q) in qstems.iter().enumerate() {
            if tok == *q {
                tf[j] += weight;
                if j < 64 {
                    mask |= 1 << j;
                }
            } else if qlens[j] >= 4 && tok.starts_with(q.as_str()) {
                tf[j] += weight * PREFIX_WEIGHT;
                if j < 64 {
                    mask |= 1 << j;
                }
            }
        }
        // Pair (j, j+1) matched when the previous token matched q[j] and the
        // current one matches q[j+1].
        pairs |= prev_mask & (mask >> 1);
        prev_mask = mask;
    }
    (count, pairs)
}

/// BM25F-style ranking over documents: body, URL path (×[`URL_BOOST`]) and
/// title (×[`TITLE_BOOST`]). Query stems also match document stems by prefix
/// (4+ chars, weighted by [`PREFIX_WEIGHT`]) so inflections/derivations match;
/// adjacent query-term pairs get a phrase bonus, and covering all query terms
/// gets a coverage bonus. Documents with zero overlap are dropped. Stable:
/// equal scores keep input order.
pub fn bm25_rank(docs: &[Doc], query: &str, count: usize) -> Vec<Ranked> {
    let qstems = query_stems(query);
    if qstems.is_empty() || docs.is_empty() || count == 0 {
        return Vec::new();
    }
    let qlens: Vec<usize> = qstems.iter().map(|q| q.chars().count()).collect();
    let qlen = qstems.len();
    let n = docs.len() as f64;

    struct Prepared {
        tf: Vec<f64>,
        len: f64,
        body_pairs: u64,
        title_pairs: u64,
    }
    let mut prepared: Vec<Prepared> = Vec::with_capacity(docs.len());
    let mut total_len = 0.0;
    for doc in docs {
        let mut tf = vec![0.0f64; qlen];
        let (body_len, body_pairs) = accumulate_field(
            tokenize(&doc.body).into_iter().map(|t| stem(&t)),
            1.0,
            &qstems,
            &qlens,
            &mut tf,
        );
        let (title_len, title_pairs) = accumulate_field(
            tokenize(&doc.title).into_iter().map(|t| stem(&t)),
            TITLE_BOOST,
            &qstems,
            &qlens,
            &mut tf,
        );
        let (url_len, _) = accumulate_field(
            url_tokens(&doc.url).into_iter().map(|t| stem(&t)),
            URL_BOOST,
            &qstems,
            &qlens,
            &mut tf,
        );
        let len = body_len + title_len * TITLE_BOOST + url_len * URL_BOOST;
        total_len += len;
        prepared.push(Prepared {
            tf,
            len,
            body_pairs,
            title_pairs,
        });
    }
    let avgdl = if total_len > 0.0 { total_len / n } else { 1.0 };

    // Document frequency of each query term (exact or prefix hit).
    let mut df: Vec<f64> = vec![0.0; qlen];
    for p in &prepared {
        for (j, tf) in p.tf.iter().enumerate() {
            if *tf > 0.0 {
                df[j] += 1.0;
            }
        }
    }

    let mut scored: Vec<Ranked> = Vec::new();
    for (index, p) in prepared.iter().enumerate() {
        let mut score = 0.0;
        let mut matched_terms = 0usize;
        for (j, &tf) in p.tf.iter().enumerate() {
            if tf <= 0.0 {
                continue;
            }
            matched_terms += 1;
            let dfi = df[j].max(1.0);
            let idf = (1.0 + (n - dfi + 0.5) / (dfi + 0.5)).ln();
            let norm = tf * (K1 + 1.0) / (tf + K1 * (1.0 - B + B * p.len / avgdl));
            score += idf * norm;
        }
        if matched_terms == 0 {
            continue;
        }
        // Reward covering all query terms and matching query terms in order.
        if matched_terms == qlen {
            score += COVERAGE_BONUS;
        }
        let body_pairs = p.body_pairs.count_ones() as f64;
        let title_pairs = p.title_pairs.count_ones() as f64;
        score += PHRASE_BONUS * body_pairs + PHRASE_BONUS * TITLE_PHRASE_MULT * title_pairs;
        scored.push(Ranked { index, score });
    }
    scored.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    scored.truncate(count);
    scored
}

/// Best window of `width` chars around the most query-token hits.
pub fn snippet_for(body: &str, query: &str, width: usize) -> String {
    let compact = body.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.is_empty() {
        return String::new();
    }
    let low = compact.to_lowercase();
    let tokens: Vec<String> = tokenize(query)
        .into_iter()
        .filter(|t| t.chars().count() >= 2)
        .collect();
    let char_total = compact.chars().count();
    if char_total <= width {
        return compact;
    }
    let mut starts: Vec<usize> = vec![0];
    for token in &tokens {
        for (pos, _) in low.match_indices(token.as_str()) {
            let prefix_chars = low[..pos].chars().count();
            starts.push(prefix_chars.saturating_sub(width / 3));
        }
        if starts.len() > 240 {
            break;
        }
    }
    let mut best_start = 0usize;
    let mut best_hits = 0usize;
    for start in starts.into_iter().take(240) {
        let window: String = low.chars().skip(start).take(width).collect();
        let hits = tokens
            .iter()
            .filter(|t| window.contains(t.as_str()))
            .count();
        if hits > best_hits {
            best_hits = hits;
            best_start = start;
        }
    }
    let excerpt: String = compact.chars().skip(best_start).take(width).collect();
    let trimmed = excerpt.trim();
    if best_start > 0 {
        format!("…{trimmed}")
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stems_english_inflections() {
        assert_eq!(stem("dependencies"), stem("dependency"));
        assert_eq!(stem("installation"), stem("install"));
        assert_eq!(stem("configuring"), stem("configure"));
        assert_eq!(stem("indexes"), stem("index"));
    }

    #[test]
    fn stems_russian_inflections() {
        assert_eq!(stem("документация"), stem("документации"));
        assert_eq!(stem("настройка"), stem("настройки"));
        assert_eq!(stem("поиска"), stem("поиск"));
    }

    #[test]
    fn query_stems_drops_stopwords() {
        let stems = query_stems("how to configure the dependency injection");
        assert!(stems.contains(&"configur".to_string()));
        assert!(stems.contains(&"depend".to_string()) || stems.contains(&"dependency".to_string()));
        assert!(!stems.contains(&"the".to_string()));
        assert!(!stems.contains(&"to".to_string()));
        // stopword-only query still yields tokens
        assert!(!query_stems("how to").is_empty());
    }

    #[test]
    fn bm25_prefers_title_and_full_coverage() {
        let docs = vec![
            Doc {
                url: "https://example.dev/a".into(),
                title: "Installation".into(),
                body: "How to install the package quickly.".into(),
                lastmod: None,
            },
            Doc {
                url: "https://example.dev/b".into(),
                title: "Dependency injection".into(),
                body: "Dependency injection lets you declare dependencies with Depends.".into(),
                lastmod: None,
            },
            Doc {
                url: "https://example.dev/c".into(),
                title: "Changelog".into(),
                body: "Release notes and history.".into(),
                lastmod: None,
            },
        ];
        let ranked = bm25_rank(&docs, "dependency injection", 3);
        assert_eq!(ranked.len(), 1);
        assert_eq!(docs[ranked[0].index].url, "https://example.dev/b");
        assert!(ranked[0].score > 0.0);
    }

    #[test]
    fn snippet_is_centered_on_match() {
        let body = format!(
            "{} dependency injection {}",
            "lorem ipsum ".repeat(40),
            "dolor sit amet ".repeat(10)
        );
        let snip = snippet_for(&body, "dependency injection", 120);
        assert!(snip.contains("dependency"));
        assert!(snip.chars().count() <= 125);
    }

    #[test]
    fn score_text_handles_prefix_matching() {
        assert!(score_text("authentication middleware", "Configure auth middleware") > 0.0);
        assert_eq!(score_text("zzzqqq", "unrelated text"), 0.0);
    }

    fn doc(url: &str, title: &str, body: &str) -> Doc {
        Doc {
            url: url.into(),
            title: title.into(),
            body: body.into(),
            lastmod: None,
        }
    }

    #[test]
    fn bm25_indexes_url_path_tokens() {
        // A page whose only overlap with the query is its URL path must not be
        // dropped, and must outrank a same-header page with unrelated text.
        let docs = vec![
            doc(
                "https://example.dev/tutorial/dependency-injection/",
                "Tutorial",
                "Nothing about wiring here.",
            ),
            doc(
                "https://example.dev/blog/changelog/",
                "Tutorial",
                "Nothing about wiring here either.",
            ),
        ];
        let ranked = bm25_rank(&docs, "dependency injection", 5);
        assert!(!ranked.is_empty(), "URL-only match must be ranked");
        assert_eq!(ranked[0].index, 0);
        assert!(ranked[0].score > 0.0);
        // Host names are not indexed (they are identical across the site).
        let host_only = vec![
            doc(
                "https://dependency-injection.example.org/about",
                "About",
                "Nothing relevant.",
            ),
            doc("https://example.org/about", "About", "Nothing relevant."),
        ];
        assert!(bm25_rank(&host_only, "dependency injection", 5).is_empty());
    }

    #[test]
    fn bm25_rewards_query_phrase_order() {
        let docs = vec![
            doc("", "Notes", "Injection is not dependency."),
            doc("", "Notes", "Dependency injection is a pattern."),
        ];
        let ranked = bm25_rank(&docs, "dependency injection", 5);
        assert_eq!(ranked.len(), 2);
        assert_eq!(
            ranked[0].index, 1,
            "adjacent query terms must beat scattered ones"
        );
        // A matching phrase in the title is worth even more.
        let docs = vec![
            doc("", "General notes", "Dependency injection is a pattern."),
            doc(
                "",
                "Dependency injection guide",
                "A pattern for wiring objects.",
            ),
        ];
        let ranked = bm25_rank(&docs, "dependency injection", 5);
        assert_eq!(ranked[0].index, 1);
    }

    #[test]
    fn bm25_matches_prefix_stems_with_lower_weight() {
        // "config" (query stem, 6 chars) must match "configuration" (prefix)
        // as well as the exact "config".
        let docs = vec![
            doc("", "Plugins", "Plugin configuration options and defaults."),
            doc("", "Reference", "The config object holds the values."),
        ];
        let ranked = bm25_rank(&docs, "config", 5);
        assert_eq!(ranked.len(), 2, "prefix stem match must score");
        assert_eq!(
            ranked[0].index, 1,
            "exact stem hit must outrank a prefix hit"
        );
        // Short stems (< 4 chars) do not prefix-match.
        let docs = vec![doc("", "Reference", "A configuration example.")];
        assert!(bm25_rank(&docs, "cfg", 5).is_empty());
    }

    #[test]
    fn bm25_matches_russian_inflected_forms() {
        let docs = vec![
            doc("", "Прочее", "Про установку сервера и настройку сети."),
            doc("", "Прочее", "Кратко про установку сервера."),
        ];
        let ranked = bm25_rank(&docs, "настройка сервера", 5);
        assert_eq!(
            ranked[0].index, 0,
            "all query terms covered by inflected forms"
        );
    }

    /// BM25 quality check against the modelbench caches (ignored):
    /// * FastAPI docs corpus (158 pages, 16 RU/EN queries) — R@1 / R@5 / MRR / nDCG@5;
    /// * RuBQ reranking (first `FASTSEARCH_BENCH_N`, default 150) — top-1 / MRR / nDCG@5 / pairwise;
    /// * MS MARCO EN (same count) — the same web metrics.
    #[test]
    #[ignore]
    fn bench_bm25() {
        use std::time::Instant;

        #[derive(serde::Deserialize)]
        struct CorpusDoc {
            url: String,
            title: String,
            body: String,
        }
        #[derive(serde::Deserialize)]
        struct RubqRow {
            query: String,
            positive: Vec<String>,
            negative: Vec<String>,
        }
        #[derive(serde::Deserialize)]
        struct EnCase {
            query: String,
            candidates: Vec<String>,
            labels: Vec<u8>,
        }
        const QUERIES: &[(&str, &str)] = &[
            ("dependency injection", "/tutorial/dependencies"),
            ("background tasks", "/tutorial/background-tasks"),
            ("CORS middleware", "/tutorial/cors"),
            ("SQL databases", "/tutorial/sql-databases"),
            ("WebSockets", "/advanced/websockets"),
            ("settings and environment variables", "/advanced/settings"),
            ("внедрение зависимостей", "/tutorial/dependencies"),
            ("фоновые задачи", "/tutorial/background-tasks"),
            ("загрузка файлов", "/tutorial/request-files"),
            ("обработка ошибок", "/tutorial/handling-errors"),
            ("тестирование приложения", "/tutorial/testing"),
            ("авторизация OAuth2 и JWT", "/tutorial/security/oauth2-jwt"),
            ("переменные окружения и настройки", "/advanced/settings"),
            ("вебсокеты", "/advanced/websockets"),
            (
                "зависимости с yield",
                "/tutorial/dependencies/dependencies-with-yield",
            ),
            ("CORS", "/tutorial/cors"),
        ];
        /// (top-1, MRR, nDCG@5, pairwise accuracy) for a ranking with binary labels.
        fn web_metrics(order: &[usize], labels: &[u8]) -> (f64, f64, f64, f64) {
            let first = order.iter().position(|&i| labels[i] == 1);
            let top1 = if first == Some(0) { 1.0 } else { 0.0 };
            let mrr = first.map(|p| 1.0 / (p as f64 + 1.0)).unwrap_or(0.0);
            let n_pos = labels.iter().filter(|&&l| l == 1).count();
            let k = order.len().min(5);
            let dcg: f64 = (0..k)
                .filter(|&r| labels[order[r]] == 1)
                .map(|r| 1.0 / ((r as f64 + 1.0) + 1.0).log2())
                .sum();
            let idcg: f64 = (0..n_pos.min(5))
                .map(|r| 1.0 / ((r as f64 + 1.0) + 1.0).log2())
                .sum();
            let ndcg = if idcg > 0.0 { dcg / idcg } else { 0.0 };
            let (mut good, mut total) = (0.0, 0.0);
            for i in 0..order.len() {
                for j in 0..order.len() {
                    if labels[order[i]] == 1 && labels[order[j]] == 0 {
                        total += 1.0;
                        if i < j {
                            good += 1.0;
                        }
                    }
                }
            }
            (
                top1,
                mrr,
                ndcg,
                if total > 0.0 { good / total } else { 0.0 },
            )
        }
        /// BM25 order with unmatched candidates appended in input order.
        fn bm25_order(docs: &[Doc], query: &str) -> Vec<usize> {
            let mut order: Vec<usize> = bm25_rank(docs, query, docs.len())
                .into_iter()
                .map(|r| r.index)
                .collect();
            for i in 0..docs.len() {
                if !order.contains(&i) {
                    order.push(i);
                }
            }
            order
        }

        let dir = std::env::var_os("FASTSEARCH_BENCH_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
                    .join(".cache/fastsearch-modelbench")
            });

        if let Ok(bytes) = std::fs::read(dir.join("corpus.json")) {
            if let Ok(docs) = serde_json::from_slice::<Vec<CorpusDoc>>(&bytes) {
                let rdocs: Vec<Doc> = docs
                    .iter()
                    .map(|d| Doc {
                        url: d.url.clone(),
                        title: d.title.clone(),
                        body: d.body.clone(),
                        lastmod: None,
                    })
                    .collect();
                let (mut r1, mut r5, mut mrr, mut ndcg5) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                let mut ms = 0.0f64;
                let verbose = std::env::var("FASTSEARCH_BENCH_VERBOSE")
                    .map(|v| v == "1")
                    .unwrap_or(false);
                for (q, target) in QUERIES {
                    let t = Instant::now();
                    let ranked = bm25_rank(&rdocs, q, rdocs.len());
                    ms += t.elapsed().as_secs_f64() * 1000.0;
                    let target = target.trim_end_matches('/');
                    let pos = ranked
                        .iter()
                        .position(|r| docs[r.index].url.trim_end_matches('/').ends_with(target));
                    if verbose {
                        println!(
                            "  {q:?} -> rank {:?} (top1: {})",
                            pos.map(|p| p + 1),
                            ranked
                                .first()
                                .map(|r| docs[r.index].url.as_str())
                                .unwrap_or("-")
                        );
                    }
                    if let Some(p) = pos {
                        let rank = p + 1;
                        if rank == 1 {
                            r1 += 1.0;
                        }
                        if rank <= 5 {
                            r5 += 1.0;
                            ndcg5 += 1.0 / (rank as f64 + 1.0).log2();
                        }
                        mrr += 1.0 / rank as f64;
                    }
                }
                let n = QUERIES.len() as f64;
                println!(
                    "docs corpus ({} pages) BM25: R@1 {:.2}  R@5 {:.2}  MRR {:.3}  nDCG@5 {:.3}  avg {:.1} ms/query",
                    docs.len(),
                    r1 / n,
                    r5 / n,
                    mrr / n,
                    ndcg5 / n,
                    ms / n
                );
            }
        }

        let n: usize = std::env::var("FASTSEARCH_BENCH_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(150);
        if let Some(rows) = std::fs::read(dir.join("rubq-reranking.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Vec<RubqRow>>(&b).ok())
        {
            let (mut top1, mut mrr, mut ndcg, mut pair, mut total) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
            for row in rows.iter().take(n) {
                let mut docs: Vec<Doc> = Vec::new();
                let mut labels: Vec<u8> = Vec::new();
                for p in &row.positive {
                    docs.push(doc("", "", &p.chars().take(1200).collect::<String>()));
                    labels.push(1);
                }
                for neg in row.negative.iter().take(8) {
                    docs.push(doc("", "", &neg.chars().take(1200).collect::<String>()));
                    labels.push(0);
                }
                let order = bm25_order(&docs, &row.query);
                let (a, b, c, d) = web_metrics(&order, &labels);
                top1 += a;
                mrr += b;
                ndcg += c;
                pair += d;
                total += 1;
            }
            let t = total.max(1) as f64;
            println!(
                "RuBQ BM25 ({} queries): top-1 {:.3}  MRR {:.3}  nDCG@5 {:.3}  pairwise {:.3}",
                total,
                top1 / t,
                mrr / t,
                ndcg / t,
                pair / t
            );
        }

        if let Some(cases) = std::fs::read(dir.join("msmarco-cases.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Vec<EnCase>>(&b).ok())
        {
            let (mut top1, mut mrr, mut ndcg, mut pair, mut total) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
            for case in cases.iter().take(n) {
                let docs: Vec<Doc> = case
                    .candidates
                    .iter()
                    .map(|d| doc("", "", &d.chars().take(1200).collect::<String>()))
                    .collect();
                let order = bm25_order(&docs, &case.query);
                let (a, b, c, d) = web_metrics(&order, &case.labels);
                top1 += a;
                mrr += b;
                ndcg += c;
                pair += d;
                total += 1;
            }
            let t = total.max(1) as f64;
            println!(
                "MS MARCO BM25 ({} queries): top-1 {:.3}  MRR {:.3}  nDCG@5 {:.3}  pairwise {:.3}",
                total,
                top1 / t,
                mrr / t,
                ndcg / t,
                pair / t
            );
        }
    }
}
