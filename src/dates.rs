//! Date & freshness intelligence (ported from the Python implementation,
//! which itself adapted the NeuroAPI prospect-research date logic).

use std::collections::HashMap;
use std::sync::OnceLock;

use chrono::{Datelike, Duration, NaiveDate};
use regex::Regex;

use crate::types::SearchResult;

fn months() -> &'static HashMap<&'static str, u32> {
    static MONTHS: OnceLock<HashMap<&'static str, u32>> = OnceLock::new();
    MONTHS.get_or_init(|| {
        let mut map = HashMap::new();
        let names = [
            "jan january янв январь января",
            "feb february фев февр февраль февраля",
            "mar march мар март марта",
            "apr april апр апрель апреля",
            "may май мая",
            "jun june июн июнь июня",
            "jul july июл июль июля",
            "aug august авг август августа",
            "sep sept september сен сент сентябрь сентября",
            "oct october окт октябрь октября",
            "nov november ноя нояб ноябрь ноября",
            "dec december дек декабрь декабря",
        ];
        for (number, group) in names.iter().enumerate() {
            for name in group.split(' ') {
                map.insert(name, number as u32 + 1);
            }
        }
        map
    })
}

fn relative_units() -> &'static HashMap<&'static str, &'static str> {
    static UNITS: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    UNITS.get_or_init(|| {
        let mut map = HashMap::new();
        let groups = [
            ("day", "day days день дня дней дн"),
            ("week", "week weeks нед неделя неделю недели недель"),
            ("month", "month months мес месяц месяца месяцев"),
            ("year", "year years г год года лет"),
            // Hour/minute labels collapse to day granularity.
            ("hour", "hour hours час часа часов ч h hr hrs"),
            ("minute", "minute minutes мин минута минуты минут min mins"),
        ];
        for (unit, names) in groups {
            for name in names.split(' ') {
                map.insert(name, unit);
            }
        }
        map
    })
}

fn relative_days() -> &'static HashMap<&'static str, i64> {
    static DAYS: OnceLock<HashMap<&'static str, i64>> = OnceLock::new();
    DAYS.get_or_init(|| {
        let mut map = HashMap::new();
        map.insert("today", 0);
        map.insert("сегодня", 0);
        map.insert("yesterday", 1);
        map.insert("вчера", 1);
        map.insert("позавчера", 2);
        map
    })
}

fn day_month() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"([0-9]{1,2}) ([a-zа-яё]+)\.? ([0-9]{4})(?: г\.?)?").expect("regex")
    })
}

fn month_day() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"([a-z]+)\.? ([0-9]{1,2}),? ([0-9]{4})").expect("regex"))
}

fn numeric_date() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"([0-9]{1,2})[./]([0-9]{1,2})[./]([0-9]{4})(?: г\.?)?").expect("regex")
    })
}

fn iso_date() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(19|20)(\d{2})-(\d{2})-(\d{2})").expect("regex"))
}

fn relative_date() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"([0-9]{1,5}) ([a-zа-яё]+)\.? (?:ago|назад)").expect("regex"))
}

fn article_date() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:^|/)(?P<year>20\d{2})[-/](?P<month>\d{2})[-/](?P<day>\d{2})(?:/[^/]+|-\D[^/]*)/?$|(?:^|/)(?P<day2>\d{2})/(?P<month2>\d{2})/(?P<year2>20\d{2})/[^/]+/?$",
        )
        .expect("regex")
    })
}

fn non_article_section() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:^|/)(?:archive|archives|calendar|events|uploads|assets|static|img|images|wp-content)(?:/|$)")
            .expect("regex")
    })
}

fn non_article_file() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:/index\.(?:html?|php)|\.(?:gif|jpe?g|png|webp|svg|xml|pdf|zip|css|js))/?$",
        )
        .expect("regex")
    })
}

fn valid(value: Option<NaiveDate>, today: NaiveDate) -> Option<NaiveDate> {
    let value = value?;
    let min = NaiveDate::from_ymd_opt(1990, 1, 1)?;
    let max = today.checked_add_signed(Duration::days(2))?;
    if value < min || value > max {
        None
    } else {
        Some(value)
    }
}

fn safe_date(year: i32, month: u32, day: u32) -> Option<NaiveDate> {
    NaiveDate::from_ymd_opt(year, month, day)
}

fn last_day_of_month(year: i32, month: u32) -> u32 {
    let next = if month == 12 {
        NaiveDate::from_ymd_opt(year + 1, 1, 1)
    } else {
        NaiveDate::from_ymd_opt(year, month + 1, 1)
    };
    match next {
        Some(first) => {
            let prev = first.pred_opt().unwrap_or(first);
            prev.day()
        }
        None => 31,
    }
}

fn relative_from_text(text: &str, today: NaiveDate) -> Option<NaiveDate> {
    for token in text.split_whitespace() {
        let trimmed = token.trim_matches(|c: char| !c.is_alphanumeric());
        if let Some(offset) = relative_days().get(trimmed) {
            return valid(today.checked_add_signed(Duration::days(-offset)), today);
        }
    }
    let caps = relative_date().captures(text)?;
    let amount: i64 = caps[1].parse().ok()?;
    let unit_key = caps[2].to_ascii_lowercase();
    let unit = relative_units().get(unit_key.as_str())?;
    match *unit {
        "hour" | "minute" => {
            let divisor = if *unit == "hour" { 24 } else { 1440 };
            valid(
                today.checked_add_signed(Duration::days(-(amount / divisor))),
                today,
            )
        }
        "day" => valid(today.checked_add_signed(Duration::days(-amount)), today),
        "week" => valid(today.checked_add_signed(Duration::days(-amount * 7)), today),
        "month" | "year" => {
            let months_total = today.year() as i64 * 12 + today.month() as i64 - 1;
            let step: i64 = if *unit == "year" { 12 } else { 1 };
            let new_total = months_total - amount * step;
            if new_total < 12 {
                return None;
            }
            let year = (new_total / 12) as i32;
            let month = (new_total % 12) as u32 + 1;
            let day = today.day().min(last_day_of_month(year, month));
            valid(safe_date(year, month, day), today)
        }
        _ => None,
    }
}

/// Extract a plausible date from free text (snippet labels, RU/EN).
pub fn parse_date_from_text(text: &str, today: Option<NaiveDate>) -> Option<NaiveDate> {
    if text.is_empty() || text.len() > 400 {
        return None;
    }
    let today = today.unwrap_or_else(|| chrono::Local::now().date_naive());
    let normalized = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();

    // "23 нояб. 2023 г." / "15 мая 2024"
    if let Some(caps) = day_month().captures(&normalized) {
        let day: u32 = caps[1].parse().ok()?;
        let month = *months().get(caps[2].to_ascii_lowercase().as_str())?;
        let year: i32 = caps[3].parse().ok()?;
        if let Some(found) = valid(safe_date(year, month, day), today) {
            return Some(found);
        }
    }
    // "December 15, 2026"
    if let Some(caps) = month_day().captures(&normalized) {
        let month = *months().get(caps[1].to_ascii_lowercase().as_str())?;
        let day: u32 = caps[2].parse().ok()?;
        let year: i32 = caps[3].parse().ok()?;
        if let Some(found) = valid(safe_date(year, month, day), today) {
            return Some(found);
        }
    }
    // "15.12.2026"
    if let Some(caps) = numeric_date().captures(&normalized) {
        let day: u32 = caps[1].parse().ok()?;
        let month: u32 = caps[2].parse().ok()?;
        let year: i32 = caps[3].parse().ok()?;
        if let Some(found) = valid(safe_date(year, month, day), today) {
            return Some(found);
        }
    }
    // "2026-12-15..."
    if let Some(caps) = iso_date().captures(&normalized) {
        let year: i32 = format!("{}{}", &caps[1], &caps[2]).parse().ok()?;
        let month: u32 = caps[3].parse().ok()?;
        let day: u32 = caps[4].parse().ok()?;
        if let Some(found) = valid(safe_date(year, month, day), today) {
            return Some(found);
        }
    }
    relative_from_text(&normalized, today)
}

/// Parse feed dates: RFC 2822 (RSS pubDate), RFC 3339 (Atom), plus a few
/// common textual variants ("GMT"/"UTC" zones, bare dates).
pub fn parse_pubdate(value: &str) -> Option<NaiveDate> {
    use chrono::DateTime;
    let trimmed = value.trim();
    if let Ok(dt) = DateTime::parse_from_rfc2822(trimmed) {
        return Some(dt.date_naive());
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.date_naive());
    }
    // RFC 2822 with named zones ("GMT", "UTC") which chrono rejects above.
    for fmt in [
        "%a, %d %b %Y %H:%M:%S %Z",
        "%a, %d %b %Y %H:%M %Z",
        "%d %b %Y %H:%M:%S %Z",
        "%Y-%m-%d %H:%M:%S",
    ] {
        if let Ok(dt) = chrono::NaiveDateTime::parse_from_str(trimmed, fmt) {
            return Some(dt.date());
        }
    }
    for fmt in ["%Y-%m-%d", "%Y/%m/%d", "%d.%m.%Y"] {
        if let Ok(date) = NaiveDate::parse_from_str(trimmed, fmt) {
            return Some(date);
        }
    }
    parse_date_from_text(trimmed, None)
}

/// Extract an article date embedded in a URL path.
pub fn url_date(url: &str) -> Option<NaiveDate> {
    let parsed = url::Url::parse(url).ok()?;
    let path = parsed.path();
    if non_article_section().is_match(path) || non_article_file().is_match(path) {
        return None;
    }
    let caps = article_date().captures(path)?;
    let iso = if let (Some(y), Some(m), Some(d)) =
        (caps.name("year"), caps.name("month"), caps.name("day"))
    {
        format!("{}-{}-{}", y.as_str(), m.as_str(), d.as_str())
    } else if let (Some(y), Some(m), Some(d)) =
        (caps.name("year2"), caps.name("month2"), caps.name("day2"))
    {
        format!("{}-{}-{}", y.as_str(), m.as_str(), d.as_str())
    } else {
        return None;
    };
    NaiveDate::parse_from_str(&iso, "%Y-%m-%d").ok()
}

/// Recommended freshness level for a query, or None when not time-sensitive.
///
/// Explicit markers win (`сегодня` → day, `последние`/`latest` → week,
/// `актуальный`/`current` → month). A bare year only signals freshness when
/// it is the current, next or previous year: "курс доллара 2026" is a fresh
/// query, while "события 2019 года" is historical and must not force a date
/// filter.
pub fn time_sensitive(query: &str) -> Option<&'static str> {
    static MARKERS: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    let markers = MARKERS.get_or_init(|| {
        vec![
            (
                Regex::new(r"(?i)\b(сегодня|за\s+сутки|за\s+день|сегодняшн\w+|today|past\s+24\s+hours|last\s+24\s+hours)\b").expect("regex"),
                "day",
            ),
            (
                Regex::new(r"(?i)\b(последни\w+|недавн\w+|свежи\w+|latest|recent|this\s+week|за\s+неделю|newest)\b").expect("regex"),
                "week",
            ),
            (
                Regex::new(r"(?i)\b(актуальн\w+|актуально\w+|свеж\w+|this\s+month|за\s+месяц|этот\s+год|current|up\s+to\s+date)\b").expect("regex"),
                "month",
            ),
        ]
    });
    if let Some(level) = markers
        .iter()
        .find(|(re, _)| re.is_match(query))
        .map(|(_, level)| *level)
    {
        return Some(level);
    }
    static YEAR: OnceLock<Regex> = OnceLock::new();
    let year_re = YEAR.get_or_init(|| Regex::new(r"\b(20\d{2})\b").expect("regex"));
    let current = chrono::Local::now().year();
    let fresh_year = year_re
        .captures_iter(query)
        .filter_map(|caps| caps.get(1)?.as_str().parse::<i32>().ok())
        .any(|year| year >= current - 1);
    fresh_year.then_some("month")
}

/// Fill `published` (ISO date) from RSS dates, URL or snippet text.
pub fn enrich_published(result: &mut SearchResult) {
    if let Some(existing) = result.published.as_deref() {
        if let Some(parsed) = parse_pubdate(existing) {
            result.published = Some(parsed.format("%Y-%m-%d").to_string());
            return;
        }
        if let Some(found) = parse_date_from_text(existing, None) {
            result.published = Some(found.format("%Y-%m-%d").to_string());
            return;
        }
        return;
    }
    let found = url_date(&result.url).or_else(|| parse_date_from_text(&result.snippet, None));
    if let Some(found) = found {
        result.published = Some(found.format("%Y-%m-%d").to_string());
    }
}

/// Stable newest-first ordering; undated results keep their relative order at the end.
pub fn sort_by_freshness(results: &mut [SearchResult]) {
    let key = |r: &SearchResult| -> Option<NaiveDate> {
        r.published
            .as_deref()
            .and_then(|v| NaiveDate::parse_from_str(v, "%Y-%m-%d").ok())
    };
    // Stable sort: dated entries first (newest first), undated keep order.
    results.sort_by(|a, b| match (key(a), key(b)) {
        (Some(x), Some(y)) => y.cmp(&x),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => std::cmp::Ordering::Equal,
    });
}
#[cfg(test)]
mod tests {
    use super::*;

    fn d(y: i32, m: u32, day: u32) -> NaiveDate {
        NaiveDate::from_ymd_opt(y, m, day).expect("valid date")
    }

    #[test]
    fn parses_feed_dates() {
        assert_eq!(
            parse_pubdate("Tue, 01 Dec 2026 10:00:00 +0000"),
            Some(d(2026, 12, 1))
        );
        assert_eq!(
            parse_pubdate("Tue, 01 Dec 2026 10:00:00 GMT"),
            Some(d(2026, 12, 1))
        );
        assert_eq!(parse_pubdate("2026-12-02T08:00:00Z"), Some(d(2026, 12, 2)));
        assert_eq!(parse_pubdate("2026-12-03"), Some(d(2026, 12, 3)));
    }

    #[test]
    fn extracts_dates_from_urls() {
        assert_eq!(
            url_date("https://blog.example.com/2026/12/15/my-post/"),
            Some(d(2026, 12, 15))
        );
        assert_eq!(
            url_date("https://news.example.com/2026-12-10-story.html"),
            Some(d(2026, 12, 10))
        );
        assert_eq!(
            url_date("https://example.com/15/12/2026/article"),
            Some(d(2026, 12, 15))
        );
        assert_eq!(url_date("https://example.com/about/"), None);
        assert_eq!(
            url_date("https://example.com/static/2026/12/15/logo.png"),
            None
        );
    }

    #[test]
    fn parses_russian_and_english_text_dates() {
        let today = Some(d(2026, 12, 17));
        assert_eq!(
            parse_date_from_text("15 декабря 2026", today),
            Some(d(2026, 12, 15))
        );
        assert_eq!(
            parse_date_from_text("December 15, 2026", today),
            Some(d(2026, 12, 15))
        );
        assert_eq!(
            parse_date_from_text("2 дня назад", today),
            Some(d(2026, 12, 15))
        );
        assert_eq!(
            parse_date_from_text("опубликовано 2026-12-10", today),
            Some(d(2026, 12, 10))
        );
        assert_eq!(
            parse_date_from_text("сегодня", today),
            Some(d(2026, 12, 17))
        );
    }

    #[test]
    fn detects_time_sensitive_queries() {
        assert_eq!(time_sensitive("новости за сегодня"), Some("day"));
        assert_eq!(time_sensitive("latest rust release"), Some("week"));
        // Year mentions are relative to the current year.
        let year = chrono::Local::now().year();
        assert_eq!(
            time_sensitive(&format!("курс доллара {year}")),
            Some("month")
        );
        assert_eq!(
            time_sensitive(&format!("планы на {} год", year + 1)),
            Some("month")
        );
        assert_eq!(time_sensitive("события 2019 года"), None);
        assert_eq!(time_sensitive("лучшие фильмы 2020"), None);
        // Explicit markers still win over an old year.
        assert_eq!(
            time_sensitive("актуальная документация 2019"),
            Some("month")
        );
        assert_eq!(time_sensitive("как сварить борщ"), None);
    }

    #[test]
    fn enriches_and_sorts_by_freshness() {
        let mut results = vec![
            SearchResult::new("old", "https://example.com/2026/01/05/old-post", "bing"),
            SearchResult::new("new", "https://example.com/2026/12/10/new-post", "bing"),
            SearchResult::new("undated", "https://example.com/about", "bing"),
        ];
        for r in &mut results {
            enrich_published(r);
        }
        assert_eq!(results[0].published.as_deref(), Some("2026-01-05"));
        assert_eq!(results[1].published.as_deref(), Some("2026-12-10"));
        sort_by_freshness(&mut results);
        let order: Vec<&str> = results.iter().map(|r| r.title.as_str()).collect();
        assert_eq!(order, vec!["new", "old", "undated"]);
    }
}
