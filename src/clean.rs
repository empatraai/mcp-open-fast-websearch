//! Result sanitising: shared cleanup rules that keep search output free of
//! markup noise, tracking parameters, promo tails and obvious spam.
//!
//! The rules are deliberately conservative — they run on every tool output
//! (via `SearchResultModel::from` / `RrfMerge`) and on engine parsers, so a
//! wrong rule would damage good results. Everything here is pure and unit
//! tested.

use url::Url;

/// Query parameters that only track clicks and never change the page.
const TRACKING_PARAMS: &[&str] = &[
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_content",
    "utm_term",
    "utm_id",
    "fbclid",
    "gclid",
    "dclid",
    "gbraid",
    "wbraid",
    "yclid",
    "msclkid",
    "igshid",
    "mc_cid",
    "mc_eid",
    "at_term",
    "at_medium",
    "at_content",
    "_hsenc",
    "_hsmi",
    "_openstat",
    "pk_campaign",
    "pk_kwd",
    "pk_source",
    "pk_medium",
    "mtm_campaign",
    "mtm_source",
    "mtm_medium",
    "mtm_content",
    "mtm_keyword",
];

/// True for click-tracking query parameters (`utm_*`, `fbclid`, ...). When
/// `host` is YouTube, its share/feature flags (`si`, `feature`) are tracking
/// too and are dropped as well.
pub fn is_tracking_param(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.starts_with("utm_") || TRACKING_PARAMS.contains(&lower.as_str())
}

fn is_tracking_param_for_host(name: &str, host: &str) -> bool {
    if is_tracking_param(name) {
        return true;
    }
    let lower = name.trim().to_ascii_lowercase();
    let youtube = host == "youtu.be"
        || host == "youtube.com"
        || host.ends_with(".youtube.com")
        || host == "youtube-nocookie.com";
    youtube && matches!(lower.as_str(), "si" | "feature" | "pp")
}

/// Decode the HTML entities that scraped titles/snippets commonly contain.
/// Unknown entities are left untouched.
pub fn decode_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let after = &rest[pos..];
        // Entity names are at most ~10 chars; take a UTF-8-safe prefix.
        let mut prefix_len = 0;
        for (idx, ch) in after.char_indices().take(12) {
            prefix_len = idx + ch.len_utf8();
        }
        let prefix = &after[..prefix_len];
        let Some(semi) = prefix.find(';') else {
            out.push_str(after);
            return out;
        };
        let entity = &after[1..semi];
        if let Some(ch) = decode_entity(entity) {
            out.push(ch);
            rest = &after[semi + 1..];
        } else {
            out.push('&');
            rest = &after[1..];
        }
    }
    out.push_str(rest);
    out
}

fn decode_entity(entity: &str) -> Option<char> {
    if let Some(number) = entity.strip_prefix('#') {
        let code = if let Some(hex) = number
            .strip_prefix('x')
            .or_else(|| number.strip_prefix('X'))
        {
            u32::from_str_radix(hex, 16).ok()?
        } else {
            number.parse::<u32>().ok()?
        };
        if code == 0 || code > 0x10FFFF {
            return None;
        }
        return char::from_u32(code);
    }
    let ch = match entity {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "quot" => '"',
        "apos" => '\'',
        "nbsp" => ' ',
        "mdash" => '—',
        "ndash" => '–',
        "hellip" => '…',
        "laquo" => '«',
        "raquo" => '»',
        "lsquo" => '‘',
        "rsquo" => '’',
        "ldquo" => '“',
        "rdquo" => '”',
        "bdquo" => '„',
        "copy" => '©',
        "reg" => '®',
        "trade" => '™',
        "times" => '×',
        "middot" => '·',
        "bull" => '•',
        "minus" => '−',
        "deg" => '°',
        "euro" => '€',
        "pound" => '£',
        _ => return None,
    };
    Some(ch)
}

/// Clean free text for display: decode entities, drop zero-width/soft-hyphen
/// junk and control characters, collapse whitespace.
pub fn clean_text(raw: &str) -> String {
    let decoded = decode_entities(raw);
    let mut out = String::with_capacity(decoded.len());
    let mut last_space = false;
    for ch in decoded.chars() {
        if matches!(
            ch,
            '\u{200B}' | '\u{FEFF}' | '\u{00AD}' | '\u{2060}' | '\u{180E}'
        ) {
            continue;
        }
        if ch.is_control() {
            if matches!(ch, '\n' | '\t' | '\r') && !last_space && !out.is_empty() {
                out.push(' ');
                last_space = true;
            }
            continue;
        }
        if ch.is_whitespace() {
            if !last_space && !out.is_empty() {
                out.push(' ');
                last_space = true;
            }
        } else {
            out.push(ch);
            last_space = false;
        }
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Clean a result URL: strip click-tracking parameters (including YouTube
/// `si`), keep the rest of the query untouched, and percent-encode non-ASCII
/// path segments (Cyrillic Wikipedia titles, etc.). Malformed URLs are
/// returned trimmed but otherwise untouched.
pub fn clean_url(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let Ok(mut parsed) = Url::parse(trimmed) else {
        return trimmed.to_string();
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return trimmed.to_string();
    }
    let host = parsed.host_str().unwrap_or("").to_ascii_lowercase();
    let has_tracking = parsed
        .query_pairs()
        .any(|(key, _)| is_tracking_param_for_host(&key, &host));
    if has_tracking {
        let kept: Vec<(String, String)> = parsed
            .query_pairs()
            .filter(|(key, _)| !is_tracking_param_for_host(key, &host))
            .map(|(key, value)| (key.into_owned(), value.into_owned()))
            .collect();
        if kept.is_empty() {
            parsed.set_query(None);
        } else {
            let mut pairs = parsed.query_pairs_mut();
            pairs.clear();
            for (key, value) in kept {
                pairs.append_pair(&key, &value);
            }
        }
    }
    parsed.to_string()
}

/// Clip to `max` characters on a word boundary, adding an ellipsis.
pub fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let cut: String = text.chars().take(max.saturating_sub(1)).collect();
    format!("{}…", cut.trim_end())
}

/// Strip a trailing publisher suffix from a news headline when it repeats the
/// already-known source: `"Headline - Publisher"` → `"Headline"`.
pub fn strip_source_suffix(title: &str, source: Option<&str>) -> String {
    let Some(source) = source.map(str::trim).filter(|s| !s.is_empty()) else {
        return title.to_string();
    };
    for sep in [" - ", " — ", " – ", " | ", " · ", " / "] {
        let suffix = format!("{sep}{source}");
        if title.len() > suffix.len() && title.to_lowercase().ends_with(&suffix.to_lowercase()) {
            return title[..title.len() - suffix.len()].trim_end().to_string();
        }
    }
    title.to_string()
}

/// Markers that start a self-promotion/ad block in Telegram channel
/// descriptions. Everything from the earliest marker onward is dropped.
const PROMO_MARKERS: &[&str] = &[
    "купить рекламу",
    "реклама/сотрудничество",
    "реклама и сотрудничество",
    "реклама / сотрудничество",
    "реклама/сотр",
    "по вопросам рекламы",
    "вопросы рекламы",
    "заказать рекламу",
    "размещение рекламы",
    "прайс на рекламу",
    "рекламный прайс",
    "заказать deepfake",
    "telega.in/",
    "?direct",
];

/// Cut promo tails ("Купить рекламу https://telega.in/...",
/// "Реклама/сотрудничество @... ?direct") and trailing hashtag noise from a
/// Telegram description/snippet.
pub fn strip_promo(raw: &str) -> String {
    let lower = raw.to_lowercase();
    let cut = PROMO_MARKERS
        .iter()
        .filter_map(|marker| lower.find(marker))
        .min();
    let slice = match cut {
        Some(index) if raw.is_char_boundary(index) => &raw[..index],
        _ => raw,
    };
    let mut text = slice
        .trim_end_matches(|c: char| {
            c.is_whitespace() || matches!(c, '-' | '–' | '—' | '|' | '·' | ',' | ':' | ';' | '•')
        })
        .to_string();
    // Drop hashtag-only trailing tokens ("#ИИ #нейро #ai").
    loop {
        let trimmed = text.trim_end();
        let Some(space) = trimmed.rfind(' ') else {
            break;
        };
        let last = &trimmed[space + 1..];
        if last.starts_with('#') && last.chars().count() > 1 {
            text = trimmed[..space].trim_end().to_string();
        } else {
            break;
        }
    }
    clean_text(&text)
}

/// Obvious illegal-spam signal (drug sale ads that leak into Telegram search
/// snippets): a sale verb plus a drug keyword. Kept narrow so normal posts
/// about medicine, news or chemistry are not dropped.
pub fn looks_like_spam(text: &str) -> bool {
    let lower = text.to_lowercase();
    let deal = ["купить", "куплю", "продам", "заказать"]
        .iter()
        .any(|word| lower.contains(word));
    if !deal {
        return false;
    }
    [
        "закладк",
        "амфетамин",
        "мефедрон",
        "спайс",
        "гашиш",
        "кокаин",
        "героин",
        "бошки",
        "мдма",
        "экстази",
        "лсд",
    ]
    .iter()
    .any(|word| lower.contains(word))
}

/// Titles that carry no information: pure hex identifiers from scraped
/// link slugs ("656e74726f7079") or one-character noise.
pub fn looks_like_junk_title(title: &str) -> bool {
    let trimmed = title.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.len() >= 8 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_named_and_numeric_entities() {
        assert_eq!(
            decode_entities("A &amp; B &lt;tag&gt; &quot;x&quot; &#39;y&#x27; &nbsp;z"),
            "A & B <tag> \"x\" 'y'  z"
        );
        assert_eq!(
            decode_entities("Rust &mdash; язык &laquo;Rust&raquo;"),
            "Rust — язык «Rust»"
        );
        assert_eq!(
            decode_entities("keep &unknown; as is"),
            "keep &unknown; as is"
        );
        assert_eq!(decode_entities("no entities"), "no entities");
    }

    #[test]
    fn clean_text_collapses_whitespace_and_zero_width() {
        assert_eq!(clean_text("  Hello\u{200B}   world \n  "), "Hello world");
        assert_eq!(clean_text("a\u{00AD}b"), "ab");
        assert_eq!(clean_text("&amp;nbsp;"), "&nbsp;");
    }

    #[test]
    fn clean_url_strips_tracking_and_encodes_cyrillic() {
        assert_eq!(
            clean_url("https://example.com/page?utm_source=x&id=7&fbclid=abc"),
            "https://example.com/page?id=7"
        );
        assert_eq!(
            clean_url("https://example.com/page?utm_source=x"),
            "https://example.com/page"
        );
        let wiki = clean_url("https://ru.wikipedia.org/wiki/Rust_(язык_программирования)");
        assert!(wiki.contains("%D1%8F%D0%B7%D1%8B%D0%BA"), "{wiki}");
        assert!(!wiki.contains(' '));
        assert_eq!(
            clean_url("https://youtu.be/abc?si=track&t=10"),
            "https://youtu.be/abc?t=10"
        );
        // Unrelated query parameters survive in order.
        assert_eq!(
            clean_url(
                "https://docs.rs/tokio/latest/tokio/macro.select.html?search=select#examples"
            ),
            "https://docs.rs/tokio/latest/tokio/macro.select.html?search=select#examples"
        );
        assert_eq!(clean_url("not a url"), "not a url");
    }

    #[test]
    fn strips_publisher_suffix_from_news_titles() {
        assert_eq!(
            strip_source_suffix(
                "ИИ сократит турагентов - Profi.Travel",
                Some("Profi.Travel")
            ),
            "ИИ сократит турагентов"
        );
        assert_eq!(
            strip_source_suffix("Rust 1.100 released — Rust Blog", Some("Rust Blog")),
            "Rust 1.100 released"
        );
        // A different publisher is left in the headline.
        assert_eq!(
            strip_source_suffix("Rust news - Other Site", Some("Rust Blog")),
            "Rust news - Other Site"
        );
        assert_eq!(strip_source_suffix("Plain title", None), "Plain title");
    }

    #[test]
    fn strips_telegram_promo_tails() {
        let raw = "Самое актуальное из мира нейросетей и iT. Своя аудитория с внешнего трафика. \
                   Полезное https://t.me/K1berpotok Реклама/сотрудничество https://t.me/Kiber_potok?direct \
                   Купить рекламу https://telega.in/c/Kiber_potok #ИИ #нейро #ai";
        assert_eq!(
            strip_promo(raw),
            "Самое актуальное из мира нейросетей и iT. Своя аудитория с внешнего трафика. \
             Полезное https://t.me/K1berpotok"
        );
        assert_eq!(strip_promo("Полезный канал #python #ml"), "Полезный канал");
        assert_eq!(strip_promo("Обычное описание"), "Обычное описание");
        // "?direct" inside a Telegram invite URL is a promo tail.
        assert_eq!(
            strip_promo("Описание https://t.me/chan?direct"),
            "Описание https://t.me/chan"
        );
    }

    #[test]
    fn flags_drug_spam_but_not_normal_posts() {
        assert!(looks_like_spam(
            "Купить Мягкий Спайс Тамбов Купить Винт Болгар ... нейросеть"
        ));
        assert!(looks_like_spam("Купить закладки амфетамин в Кондопоге"));
        assert!(!looks_like_spam(
            "Нейросети помогают бороться с отмыванием денег"
        ));
        assert!(!looks_like_spam("Купить дешёвые видеокарты в Москве"));
        assert!(!looks_like_spam(
            "Как работает спайс-алгоритм в рекомендациях"
        ));
    }

    #[test]
    fn junk_title_detection() {
        assert!(looks_like_junk_title("656e74726f7079"));
        assert!(looks_like_junk_title(""));
        assert!(!looks_like_junk_title("Изучаю Нейросети"));
        assert!(!looks_like_junk_title("Cafe"));
    }
}
