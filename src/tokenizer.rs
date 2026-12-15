use rust_stemmers::{Algorithm, Stemmer};
use std::{borrow::Cow, collections::HashMap, sync::LazyLock};
use unicode_segmentation::UnicodeSegmentation;

static STEMMER: LazyLock<Stemmer> = LazyLock::new(|| Stemmer::create(Algorithm::English));

pub fn tokenize(text: &str, no_stemming: bool) -> HashMap<String, u32> {
    let mut frequencies = HashMap::new();

    for word in text.unicode_words() {
        let lowercase = word.to_lowercase();

        let token = if !no_stemming && let Cow::Owned(stem) = STEMMER.stem(&lowercase) {
            stem
        } else {
            lowercase
        };

        *frequencies.entry(token).or_insert(0) += 1;
    }

    frequencies
}
