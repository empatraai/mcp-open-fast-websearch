//! Language detection and per-engine locale profiles (RU/EN first).

#[derive(Clone, Copy, Debug)]
pub struct Profile {
    pub bing_mkt: &'static str,
    pub bing_setlang: &'static str,
    pub ddg_kl: &'static str,
    pub news_hl: &'static str,
    pub news_gl: &'static str,
    pub news_ceid: &'static str,
    pub wiki: &'static str,
    pub searx_lang: &'static str,
    pub accept_language: &'static str,
}

const PROFILE_RU: Profile = Profile {
    bing_mkt: "ru-RU",
    bing_setlang: "ru",
    ddg_kl: "ru-ru",
    news_hl: "ru",
    news_gl: "RU",
    news_ceid: "RU:ru",
    wiki: "ru",
    searx_lang: "ru-RU",
    accept_language: "ru-RU,ru;q=0.9,en-US;q=0.7,en;q=0.6",
};

const PROFILE_EN: Profile = Profile {
    bing_mkt: "en-US",
    bing_setlang: "en",
    ddg_kl: "en-us",
    news_hl: "en",
    news_gl: "US",
    news_ceid: "US:en-US",
    wiki: "en",
    searx_lang: "en-US",
    accept_language: "en-US,en;q=0.9,ru;q=0.6",
};

pub fn profile_for(lang: &str) -> &'static Profile {
    if lang == "ru" {
        &PROFILE_RU
    } else {
        &PROFILE_EN
    }
}

/// Cheap script-based detection: Cyrillic share of letters decides RU vs EN.
pub fn detect_lang(query: &str) -> &'static str {
    let mut cyr = 0usize;
    let mut lat = 0usize;
    for ch in query.chars() {
        if matches!(ch, '\u{0400}'..='\u{04FF}') {
            cyr += 1;
        } else if ch.is_ascii_alphabetic() {
            lat += 1;
        }
    }
    let total = cyr + lat;
    if total == 0 {
        return "en";
    }
    if cyr * 4 > total {
        "ru"
    } else {
        "en"
    }
}

/// Map user-supplied lang codes (ru, ru-RU, rus, en, en-US, ...) to ru|en|"".
pub fn normalize_lang(lang: Option<&str>) -> &'static str {
    match lang {
        None => "",
        Some(raw) => {
            let low = raw.trim().to_ascii_lowercase();
            if low.starts_with("ru") {
                "ru"
            } else if low.starts_with("en") {
                "en"
            } else {
                ""
            }
        }
    }
}

pub fn resolve_lang(query: &str, lang: Option<&str>) -> &'static str {
    let explicit = normalize_lang(lang);
    if !explicit.is_empty() {
        return explicit;
    }
    detect_lang(query)
}
