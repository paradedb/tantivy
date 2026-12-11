use std::borrow::Cow;
use std::hash::Hasher;
use std::mem;

use frostem::Algorithm;
use rustc_hash::FxHasher;
use serde::{Deserialize, Serialize};

use super::{Token, TokenFilter, TokenStream, Tokenizer};

/// The stemming backend for a language: frostem (Snowball) for the languages it
/// covers, tantivy-stemmers for the rest (currently Polish, which Snowball lacks).
#[derive(Copy, Clone)]
enum StemmerImpl {
    Frostem(frostem::Stemmer),
    Tantivy(fn(&str) -> Cow<str>),
}

impl StemmerImpl {
    fn stem<'a>(&self, text: &'a str) -> Cow<'a, str> {
        match self {
            StemmerImpl::Frostem(stemmer) => stemmer.stem(text),
            StemmerImpl::Tantivy(stem) => stem(text),
        }
    }
}

/// Available stemmer languages.
#[derive(Debug, Serialize, Deserialize, Eq, PartialEq, Copy, Clone, Hash)]
#[allow(missing_docs)]
pub enum Language {
    Arabic,
    Czech,
    Danish,
    Dutch,
    English,
    Finnish,
    French,
    German,
    Greek,
    Hungarian,
    Italian,
    Norwegian,
    Polish,
    Portuguese,
    Romanian,
    Russian,
    Spanish,
    Swedish,
    Tamil,
    Turkish,
}

impl Language {
    fn stemmer(self) -> StemmerImpl {
        use self::Language::*;
        match self {
            Arabic => StemmerImpl::Frostem(Algorithm::Arabic.into()),
            Czech => StemmerImpl::Tantivy(tantivy_stemmers::algorithms::czech_dolamic_aggressive),
            Danish => StemmerImpl::Frostem(Algorithm::Danish.into()),
            // Snowball 3.0 replaced the Dutch algorithm with one that produces different
            // stems (e.g. "lokaal" no longer stems to "lokal"). Existing indexes carry
            // old-algorithm stems, so stay on the legacy variant to keep them matching.
            Dutch => StemmerImpl::Frostem(Algorithm::DutchPorter.into()),
            English => StemmerImpl::Frostem(Algorithm::English.into()),
            Finnish => StemmerImpl::Frostem(Algorithm::Finnish.into()),
            French => StemmerImpl::Frostem(Algorithm::French.into()),
            German => StemmerImpl::Frostem(Algorithm::German.into()),
            Greek => StemmerImpl::Frostem(Algorithm::Greek.into()),
            Hungarian => StemmerImpl::Frostem(Algorithm::Hungarian.into()),
            Italian => StemmerImpl::Frostem(Algorithm::Italian.into()),
            Norwegian => StemmerImpl::Frostem(Algorithm::Norwegian.into()),
            Polish => StemmerImpl::Tantivy(tantivy_stemmers::algorithms::polish_yarovoy),
            Portuguese => StemmerImpl::Frostem(Algorithm::Portuguese.into()),
            Romanian => StemmerImpl::Frostem(Algorithm::Romanian.into()),
            Russian => StemmerImpl::Frostem(Algorithm::Russian.into()),
            Spanish => StemmerImpl::Frostem(Algorithm::Spanish.into()),
            Swedish => StemmerImpl::Frostem(Algorithm::Swedish.into()),
            Tamil => StemmerImpl::Frostem(Algorithm::Tamil.into()),
            Turkish => StemmerImpl::Frostem(Algorithm::Turkish.into()),
        }
    }
}

/// `Stemmer` token filter. Several languages are supported, see [`Language`] for the available
/// languages.
/// Tokens are expected to be lowercased beforehand.
#[derive(Clone)]
pub struct Stemmer {
    stemmer: StemmerImpl,
}

impl Stemmer {
    /// Creates a new `Stemmer` [`TokenFilter`] for a given language algorithm.
    pub fn new(language: Language) -> Stemmer {
        Stemmer {
            stemmer: language.stemmer(),
        }
    }
}

impl Default for Stemmer {
    /// Creates a new `Stemmer` [`TokenFilter`] for [`Language::English`].
    fn default() -> Self {
        Stemmer::new(Language::English)
    }
}

impl TokenFilter for Stemmer {
    type Tokenizer<T: Tokenizer> = StemmerFilter<T>;

    fn transform<T: Tokenizer>(self, tokenizer: T) -> StemmerFilter<T> {
        StemmerFilter {
            stemmer: self.stemmer,
            inner: tokenizer,
            buffer: String::new(),
            cache: StemCache::new(),
        }
    }
}

const MAX_INLINE_BYTES: usize = 30;
const NUM_SETS: usize = 4096;
const CACHE_WARMUP_TOKENS: u8 = 64;

const VICTIM_WAY_BIT: u8 = 0x80;
const KEY_LEN_MASK: u8 = !VICTIM_WAY_BIT;

const _: () = assert!(MAX_INLINE_BYTES <= KEY_LEN_MASK as usize);

#[derive(Copy, Clone)]
#[repr(transparent)]
struct StemEncoding(u8);

impl StemEncoding {
    const EMPTY: Self = Self(0);
    const UNCHANGED: u8 = 0xFF;
    const PREFIX_FLAG: u8 = 0x80;

    fn encode<'a>(key: &[u8], stem: &'a str) -> Option<(Self, &'a [u8])> {
        let stem = stem.as_bytes();
        if stem == key {
            Some((Self(Self::UNCHANGED), &[]))
        } else if stem.len() < key.len() && key.starts_with(stem) {
            Some((Self(Self::PREFIX_FLAG | stem.len() as u8), &[]))
        } else if key.len() + stem.len() <= MAX_INLINE_BYTES {
            Some((Self(stem.len() as u8), stem))
        } else {
            None
        }
    }

    fn decode(self, data: &[u8], key_len: usize) -> CachedStem<'_> {
        match self.0 {
            Self::UNCHANGED => CachedStem::Unchanged,
            encoded if encoded & Self::PREFIX_FLAG != 0 => {
                CachedStem::Prefix(usize::from(encoded & !Self::PREFIX_FLAG))
            }
            len => {
                let stem = &data[key_len..key_len + usize::from(len)];
                CachedStem::Replaced(
                    std::str::from_utf8(stem).expect("cached stem bytes are valid UTF-8"),
                )
            }
        }
    }
}

#[derive(Copy, Clone)]
#[repr(C, align(32))]
struct Slot {
    key_len: u8,
    stem_encoding: StemEncoding,
    data: [u8; MAX_INLINE_BYTES],
}

const _: () = assert!(mem::size_of::<Slot>() == 32);

impl Slot {
    fn key_len(&self) -> usize {
        usize::from(self.key_len & KEY_LEN_MASK)
    }

    fn holds(&self, key: &[u8]) -> bool {
        self.key_len() == key.len() && self.data[..key.len()] == *key
    }
}

#[derive(Copy, Clone)]
#[repr(C, align(64))]
struct CacheSet {
    ways: [Slot; 2],
}

const _: () = assert!(mem::size_of::<CacheSet>() == 64);

const EMPTY_SET: CacheSet = CacheSet {
    ways: [Slot {
        key_len: 0,
        stem_encoding: StemEncoding::EMPTY,
        data: [0; MAX_INLINE_BYTES],
    }; 2],
};

enum CachedStem<'a> {
    Unchanged,
    Prefix(usize),
    Replaced(&'a str),
}

impl CacheSet {
    fn victim(&self) -> usize {
        usize::from((self.ways[0].key_len & VICTIM_WAY_BIT) != 0)
    }

    fn set_victim(&mut self, way: usize) {
        let key_len = &mut self.ways[0].key_len;
        *key_len = (*key_len & KEY_LEN_MASK) | if way != 0 { VICTIM_WAY_BIT } else { 0 };
    }

    fn get(&mut self, key: &[u8]) -> Option<CachedStem<'_>> {
        let way = self.ways.iter().position(|slot| slot.holds(key))?;
        self.set_victim(way ^ 1);
        let slot = &self.ways[way];
        Some(slot.stem_encoding.decode(&slot.data, key.len()))
    }

    fn try_insert(&mut self, key: &[u8], stem: &str) {
        let Some((stem_encoding, val)) = StemEncoding::encode(key, stem) else {
            return;
        };
        let way = self.victim();
        let slot = &mut self.ways[way];
        slot.key_len = key.len() as u8;
        slot.stem_encoding = stem_encoding;
        slot.data[..key.len()].copy_from_slice(key);
        slot.data[key.len()..key.len() + val.len()].copy_from_slice(val);
        self.set_victim(way ^ 1);
    }
}

fn find_set<'c>(sets: &'c mut [CacheSet], key: &str) -> Option<&'c mut CacheSet> {
    if key.is_empty() || key.len() > MAX_INLINE_BYTES {
        return None;
    }
    let mut hasher = FxHasher::default();
    hasher.write(key.as_bytes());
    Some(&mut sets[hasher.finish() as usize & (NUM_SETS - 1)])
}

struct StemCache {
    sets: Option<Box<[CacheSet]>>,
    warmup_remaining: u8,
}

impl StemCache {
    fn new() -> Self {
        StemCache {
            sets: None,
            warmup_remaining: CACHE_WARMUP_TOKENS,
        }
    }

    #[cold]
    fn warm_up(&mut self) {
        self.warmup_remaining -= 1;
        if self.warmup_remaining == 0 {
            self.sets = Some(vec![EMPTY_SET; NUM_SETS].into_boxed_slice());
        }
    }
}

pub struct StemmerFilter<T> {
    stemmer: StemmerImpl,
    inner: T,
    buffer: String,
    cache: StemCache,
}

impl<T: Clone> Clone for StemmerFilter<T> {
    fn clone(&self) -> Self {
        StemmerFilter {
            stemmer: self.stemmer,
            inner: self.inner.clone(),
            buffer: String::new(),
            cache: StemCache::new(),
        }
    }
}

impl<T: Tokenizer> Tokenizer for StemmerFilter<T> {
    type TokenStream<'a> = StemmerTokenStream<'a, T::TokenStream<'a>>;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        StemmerTokenStream {
            tail: self.inner.token_stream(text),
            stemmer: self.stemmer,
            buffer: &mut self.buffer,
            cache: &mut self.cache,
        }
    }
}

pub struct StemmerTokenStream<'a, T> {
    tail: T,
    stemmer: StemmerImpl,
    buffer: &'a mut String,
    cache: &'a mut StemCache,
}

impl<T: TokenStream> TokenStream for StemmerTokenStream<'_, T> {
    fn advance(&mut self) -> bool {
        if !self.tail.advance() {
            return false;
        }
        let token = self.tail.token_mut();
        let mut set = match self.cache.sets.as_deref_mut() {
            Some(sets) => find_set(sets, &token.text),
            None => {
                self.cache.warm_up();
                None
            }
        };
        if let Some(set) = set.as_deref_mut() {
            match set.get(token.text.as_bytes()) {
                Some(CachedStem::Unchanged) => return true,
                Some(CachedStem::Prefix(len)) => {
                    token.text.truncate(len);
                    return true;
                }
                Some(CachedStem::Replaced(stem)) => {
                    token.text.clear();
                    token.text.push_str(stem);
                    return true;
                }
                None => {}
            }
        }
        let stemmed = self.stemmer.stem(&token.text);
        if let Some(set) = set {
            set.try_insert(token.text.as_bytes(), &stemmed);
        }
        match stemmed {
            Cow::Owned(stemmed) => token.text = stemmed,
            Cow::Borrowed(stemmed) if stemmed.as_ptr() == token.text.as_ptr() => {
                let new_len = stemmed.len();
                token.text.truncate(new_len);
            }
            Cow::Borrowed(stemmed) => {
                self.buffer.clear();
                self.buffer.push_str(stemmed);
                mem::swap(&mut token.text, self.buffer);
            }
        }
        true
    }

    fn token(&self) -> &Token {
        self.tail.token()
    }

    fn token_mut(&mut self) -> &mut Token {
        self.tail.token_mut()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use tokenizer_api::Token;

    use super::*;
    use crate::tokenizer::tests::assert_token;
    use crate::tokenizer::{
        LowerCaser, RawTokenizer, SimpleTokenizer, TextAnalyzer, TokenizerManager,
    };

    const CORPUS: &[(Language, &[&str])] = &[
        (
            Language::English,
            &[
                "dogs",
                "running",
                "the",
                "happy",
                "happily",
                "generalizations",
                "relational",
                "a",
                "",
                "counterrevolutionary",
                "pneumonoultramicroscopicsilicovolcanoconiosis",
            ],
        ),
        (
            Language::Greek,
            &[
                "καλημέρα",
                "χαρούμενε",
                "φορολογούμενε",
                "σπίτι",
                "σπιτια",
                "και",
                "",
            ],
        ),
        (
            Language::Polish,
            &[
                "najlepszy",
                "największych",
                "najprawdopodobniejszych",
                "kotami",
                "dom",
                "książkami",
                "",
            ],
        ),
        (
            Language::Czech,
            &["hradu", "nejlepší", "hrad", "městech", ""],
        ),
        (
            Language::Dutch,
            &["lichamelijk", "lokaal", "fietsen", "de", ""],
        ),
        (
            Language::Russian,
            &[
                "красивая",
                "ёлка",
                "и",
                "достопримечательностями",
                "книги",
                "",
            ],
        ),
        (Language::Arabic, &["الكتاب", "والمكتبات", "كتب", "في", ""]),
    ];

    fn uncached_stems(stemmer: &Stemmer, words: &[&str]) -> Vec<String> {
        words
            .iter()
            .map(|word| stemmer.stemmer.stem(word).into_owned())
            .collect()
    }

    fn stem_each(filter: &mut StemmerFilter<RawTokenizer>, words: &[&str]) -> Vec<String> {
        words
            .iter()
            .map(|word| {
                let mut stream = filter.token_stream(word);
                assert!(stream.advance());
                let stem = stream.token().text.clone();
                assert!(!stream.advance());
                stem
            })
            .collect()
    }

    fn stem_text(filter: &mut StemmerFilter<SimpleTokenizer>, text: &str) -> Vec<String> {
        let mut stems = Vec::new();
        filter
            .token_stream(text)
            .process(&mut |token: &Token| stems.push(token.text.clone()));
        stems
    }

    fn warm_tokens<'a>(words: &[&'a str]) -> Vec<&'a str> {
        const FILL_AND_HIT_PASSES: usize = 3;
        words
            .iter()
            .copied()
            .cycle()
            .take(usize::from(CACHE_WARMUP_TOKENS) + FILL_AND_HIT_PASSES * words.len())
            .collect()
    }

    #[test]
    fn cached_stems_match_uncached_stems() {
        for &(language, words) in CORPUS {
            let tokens = warm_tokens(words);
            let stemmer = Stemmer::new(language);
            let expected = uncached_stems(&stemmer, &tokens);
            let mut filter = stemmer.transform(RawTokenizer::default());
            assert_eq!(stem_each(&mut filter, &tokens), expected, "{language:?}");
        }
    }

    #[test]
    fn corpus_reaches_every_cache_case() {
        let mut cases = HashSet::new();
        for &(language, words) in CORPUS {
            for (word, stem) in words
                .iter()
                .zip(uncached_stems(&Stemmer::new(language), words))
            {
                cases.insert(if word.is_empty() {
                    "empty"
                } else if word.len() > MAX_INLINE_BYTES {
                    "longer than a slot"
                } else if stem == *word {
                    "unchanged"
                } else if word.starts_with(&stem) {
                    "prefix"
                } else if word.len() + stem.len() <= MAX_INLINE_BYTES {
                    "modified"
                } else {
                    "modified, too long to store"
                });
            }
        }
        assert_eq!(cases.len(), 6, "{cases:?}");
    }

    fn drop_last_char(text: &str) -> Cow<'_, str> {
        let mut chars = text.chars();
        chars.next_back();
        Cow::Borrowed(chars.as_str())
    }

    fn constant_stem(_: &str) -> Cow<'_, str> {
        Cow::Borrowed("stem")
    }

    #[test]
    fn borrowed_stems_match_uncached_stems() {
        let tokens = warm_tokens(&[
            "dogs",
            "σπίτι",
            "a",
            "",
            "pneumonoultramicroscopicsilicovolcanoconiosis",
        ]);
        let backends: [fn(&str) -> Cow<str>; 2] = [drop_last_char, constant_stem];
        for backend in backends {
            let stemmer = Stemmer {
                stemmer: StemmerImpl::Tantivy(backend),
            };
            let expected = uncached_stems(&stemmer, &tokens);
            let mut filter = stemmer.transform(RawTokenizer::default());
            assert_eq!(stem_each(&mut filter, &tokens), expected);
        }
    }

    #[test]
    fn stems_stay_correct_past_cache_capacity() {
        const SUFFIXES: [&str; 6] = ["s", "ing", "ed", "ational", "iness", "y"];
        const HOT: [&str; 3] = ["running", "happily", "dogs"];
        let letters = || 'a'..='z';
        let mut words = Vec::new();
        for (i, (a, b, c)) in letters()
            .flat_map(|a| letters().flat_map(move |b| letters().map(move |c| (a, b, c))))
            .enumerate()
        {
            words.push(format!("{a}{b}{c}{}", SUFFIXES[i % SUFFIXES.len()]));
            if i % 8 == 0 {
                words.push(HOT[i % HOT.len()].to_string());
            }
        }
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        assert!(words.iter().collect::<HashSet<_>>().len() > 2 * NUM_SETS);

        let stemmer = Stemmer::new(Language::English);
        let expected = uncached_stems(&stemmer, &words);
        let text = words.join(" ");
        let mut filter = stemmer.transform(SimpleTokenizer::default());
        assert_eq!(stem_text(&mut filter, &text), expected);
        assert_eq!(stem_text(&mut filter, &text), expected);
    }

    #[test]
    fn clones_start_cold_and_short_streams_never_allocate_the_cache() {
        let warmup = usize::from(CACHE_WARMUP_TOKENS);
        let tokens: Vec<&str> = ["dogs", "running", "the"]
            .into_iter()
            .cycle()
            .take(warmup)
            .collect();
        let short = &tokens[..warmup - 1];
        let stemmer = Stemmer::new(Language::English);
        let expected = uncached_stems(&stemmer, short);
        let mut filter = stemmer.transform(RawTokenizer::default());

        assert_eq!(stem_each(&mut filter, short), expected);
        assert!(filter.cache.sets.is_none());
        stem_each(&mut filter, &tokens[warmup - 1..]);
        assert!(filter.cache.sets.is_some());

        let mut clone = filter.clone();
        assert!(clone.cache.sets.is_none());
        assert_eq!(stem_each(&mut clone, short), expected);
        assert!(clone.cache.sets.is_none());
    }

    #[test]
    fn long_stream_activates_cache_and_repeats_identical_stems() {
        let words: Vec<&str> = [
            "dogs",
            "running",
            "the",
            "happily",
            "generalizations",
            "relational",
        ]
        .into_iter()
        .cycle()
        .take(2 * usize::from(CACHE_WARMUP_TOKENS))
        .collect();
        let text = words.join(" ");
        let stemmer = Stemmer::new(Language::English);
        let expected = uncached_stems(&stemmer, &words);
        let mut filter = stemmer.transform(SimpleTokenizer::default());

        assert_eq!(stem_text(&mut filter, &text), expected);
        assert!(filter.cache.sets.is_some());
        assert_eq!(stem_text(&mut filter, &text), expected);
        assert_eq!(stem_text(&mut filter.clone(), &text), expected);
    }

    #[test]
    fn stemmer_filter_is_send_sync_clone() {
        fn assert_send_sync_clone<T: Send + Sync + Clone>() {}
        assert_send_sync_clone::<StemmerFilter<SimpleTokenizer>>();
    }

    #[test]
    fn test_en_stem() {
        let tokenizer_manager = TokenizerManager::default();
        let mut en_tokenizer = tokenizer_manager.get("en_stem").unwrap();
        let mut tokens: Vec<Token> = vec![];
        {
            let mut add_token = |token: &Token| {
                tokens.push(token.clone());
            };
            en_tokenizer
                .token_stream("Dogs are the bests!")
                .process(&mut add_token);
        }

        assert_eq!(tokens.len(), 4);
        assert_token(&tokens[0], 0, "dog", 0, 4);
        assert_token(&tokens[1], 1, "are", 5, 8);
        assert_token(&tokens[2], 2, "the", 9, 12);
        assert_token(&tokens[3], 3, "best", 13, 18);
    }

    #[test]
    fn test_non_en_stem() {
        let tokenizer_manager = TokenizerManager::default();
        tokenizer_manager.register(
            "el_stem",
            TextAnalyzer::builder(SimpleTokenizer::default())
                .filter(LowerCaser)
                .filter(Stemmer::new(Language::Greek))
                .build(),
        );
        let mut el_tokenizer = tokenizer_manager.get("el_stem").unwrap();
        let mut tokens: Vec<Token> = vec![];
        {
            let mut add_token = |token: &Token| {
                tokens.push(token.clone());
            };
            el_tokenizer
                .token_stream("Καλημέρα, χαρούμενε φορολογούμενε!")
                .process(&mut add_token);
        }

        assert_eq!(tokens.len(), 3);
        assert_token(&tokens[0], 0, "καλημερ", 0, 16);
        assert_token(&tokens[1], 1, "χαρουμεν", 18, 36);
        assert_token(&tokens[2], 2, "φορολογουμεν", 37, 63);
    }
}
