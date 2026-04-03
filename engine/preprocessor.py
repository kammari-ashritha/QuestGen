import re
import string
import spacy
from collections import Counter

# Load the spaCy model once at module level (efficient)
nlp = spacy.load("en_core_web_sm")


def clean_text(raw_text: str) -> str:
    """
    Step 1: Clean raw syllabus text.
    - Remove extra whitespace, newlines, special characters.
    - Preserve sentence structure for spaCy segmentation.
    """
    # Replace multiple newlines with a single space
    text = re.sub(r'\n+', ' ', raw_text)
    # Replace multiple spaces with a single space
    text = re.sub(r'\s+', ' ', text)
    # Remove non-ASCII characters
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    # Strip leading/trailing whitespace
    text = text.strip()
    return text


def build_syllabus_lexicon(text: str) -> set:
    """
    Phase 1 Core: Build the "Syllabus Vocabulary Filter."
    
    Algorithm:
    1. Process text through spaCy pipeline.
    2. Extract every token (word).
    3. Normalize: lowercase, remove punctuation.
    4. Return as a SET for O(1) lookup time.
    
    This set is the mathematical basis for the 0%-Hallucination guarantee.
    Any word NOT in this set will be BLOCKED from appearing in questions.
    """
    doc = nlp(text)
    
    lexicon = set()
    for token in doc:
        # Skip pure punctuation and whitespace tokens
        if token.is_punct or token.is_space:
            continue
        # Add lowercase version of the word
        lexicon.add(token.text.lower())
        # Also add the lemma (base form) for flexibility
        lexicon.add(token.lemma_.lower())
    
    # Add common question words that are always allowed
    # (These are structural words, not content — safe to include)
    safe_question_words = {
        "what", "which", "who", "when", "where", "how", "why",
        "is", "are", "was", "were", "did", "does", "do",
        "the", "a", "an", "of", "in", "on", "at", "to", "for",
        "that", "this", "these", "those", "with", "by", "from",
        "and", "or", "not", "following", "correct", "answer",
        "defines", "defined", "refers", "related", "according"
    }
    lexicon.update(safe_question_words)
    
    return lexicon


def extract_sentences(text: str) -> list:
    """
    Use spaCy's sentence segmentation to split syllabus into sentences.
    Returns a list of sentence strings.
    """
    doc = nlp(text)
    sentences = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 20]
    return sentences


def extract_entities(text: str) -> dict:
    """
    NER (Named Entity Recognition) — identifies "High-Value" targets.
    
    Returns a dict grouped by entity type:
    - DATE: Years, periods (e.g., "1947", "World War II era")
    - PERSON: People's names
    - ORG: Organizations
    - GPE: Geopolitical entities (countries, cities)
    - NORP: Nationalities, religions, groups
    """
    doc = nlp(text)
    
    entities = {
        "DATE": [],
        "PERSON": [],
        "ORG": [],
        "GPE": [],
        "NORP": [],
        "EVENT": [],
        "WORK_OF_ART": [],
        "LAW": [],
        "OTHER": []
    }
    
    for ent in doc.ents:
        label = ent.label_
        if label in entities:
            entities[label].append(ent.text)
        else:
            entities["OTHER"].append(f"{ent.text} ({label})")
    
    # Remove duplicates while preserving order
    for key in entities:
        entities[key] = list(dict.fromkeys(entities[key]))
    
    return entities


def extract_proper_nouns(text: str) -> list:
    """
    POS Tagging: Extract PROPN (Proper Nouns) for Literature mode.
    These are typically character names, place names, title words.
    """
    doc = nlp(text)
    proper_nouns = []
    
    for token in doc:
        if token.pos_ == "PROPN" and len(token.text) > 2:
            proper_nouns.append(token.text)
    
    # Remove duplicates
    proper_nouns = list(dict.fromkeys(proper_nouns))
    return proper_nouns


def get_token_frequency(text: str) -> dict:
    """
    Returns word frequency map for analytics dashboard.
    Filters out stopwords and punctuation.
    """
    doc = nlp(text)
    words = [
        token.lemma_.lower()
        for token in doc
        if not token.is_stop and not token.is_punct and len(token.text) > 2
    ]
    return dict(Counter(words).most_common(30))


def get_text_statistics(text: str, lexicon: set) -> dict:
    """
    Returns statistics about the processed syllabus for the analytics tab.
    """
    doc = nlp(text)
    sentences = list(doc.sents)
    entities = extract_entities(text)
    total_entities = sum(len(v) for v in entities.values())
    
    return {
        "total_tokens": len([t for t in doc if not t.is_punct]),
        "total_sentences": len(sentences),
        "lexicon_size": len(lexicon),
        "total_entities": total_entities,
        "entity_breakdown": {k: len(v) for k, v in entities.items() if v},
        "avg_sentence_length": round(
            sum(len(list(s)) for s in sentences) / max(len(sentences), 1), 1
        )
    }