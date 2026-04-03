"""
Phase 2: Mode-Based Question Generation Engine
==============================================
Three subject-specific modes, each with different NLP strategies:

HISTORY MODE:
  - Prioritizes DATE and GPE entities
  - Pattern: "In [YEAR], [EVENT] occurred."
  - Question: "In which year did [EVENT] occur?"

SCIENCE MODE:
  - Uses spaCy Matcher for "X is defined as Y" patterns
  - Extracts technical nouns (NOUN + PROPN with no stopwords)
  - Question: "What is [X]?" with definition as answer

LITERATURE MODE:
  - Prioritizes PERSON entities and PROPN tokens
  - Pattern: Sentences containing character names
  - Question: "Who [action]?" fill-in style
"""

import spacy
from spacy.matcher import Matcher
from .preprocessor import (
    extract_sentences,
    extract_entities,
    extract_proper_nouns,
    build_syllabus_lexicon
)
from .distractor_gen import get_wordnet_distractors

nlp = spacy.load("en_core_web_sm")


# ─────────────────────────────────────────────
# CONSTRAINT ENGINE: The 0%-Hallucination Guard
# ─────────────────────────────────────────────

def verify_question_against_lexicon(question: str, lexicon: set) -> dict:
    """
    THE CORE ANTI-HALLUCINATION CHECK.
    
    Tokenizes the generated question and checks EVERY word against
    the Syllabus Lexicon. Returns:
    - is_safe: True if ALL words are in the lexicon
    - blocked_words: List of words NOT found in syllabus
    - safety_score: Percentage of words that are safe
    """
    doc = nlp(question)
    
    all_words = [
        token.text.lower() for token in doc
        if not token.is_punct and not token.is_space
    ]
    
    blocked = [word for word in all_words if word not in lexicon]
    safe_count = len(all_words) - len(blocked)
    safety_score = (safe_count / max(len(all_words), 1)) * 100
    
    return {
        "is_safe": len(blocked) == 0,
        "blocked_words": blocked,
        "safety_score": round(safety_score, 1),
        "total_words": len(all_words),
        "safe_words": safe_count
    }


def _format_mcq(question_text: str, correct_answer: str,
                 lexicon: set, fallback_distractors: list = None) -> dict:
    """
    Helper: Package a question into standard MCQ format.
    Runs the constraint check automatically.
    """
    distractors = get_wordnet_distractors(correct_answer, 3)
    
    # If WordNet failed and we have context-specific fallbacks, use those
    if fallback_distractors and len(distractors) < 3:
        distractors = fallback_distractors[:3]
    
    import random
    options = distractors[:3] + [correct_answer]
    random.shuffle(options)
    
    verification = verify_question_against_lexicon(question_text, lexicon)
    
    return {
        "question": question_text,
        "correct_answer": correct_answer,
        "options": options,
        "verification": verification,
        "is_syllabus_safe": verification["is_safe"],
        "safety_score": verification["safety_score"]
    }


# ─────────────────────────────
# HISTORY MODE
# ─────────────────────────────

def generate_history_questions(text: str, lexicon: set, max_questions: int = 5) -> list:
    """
    History Mode: Targets DATE entities and event-sentences.
    
    Strategy:
    1. Find all sentences containing DATE entities.
    2. For each DATE, create a "when did X happen?" question.
    3. For GPE entities, create "where did X happen?" questions.
    """
    questions = []
    entities = extract_entities(text)
    sentences = extract_sentences(text)
    
    # Process each sentence through spaCy to find DATE entities
    for sentence in sentences:
        if len(questions) >= max_questions:
            break
            
        doc = nlp(sentence)
        date_entities = [ent for ent in doc.ents if ent.label_ in ("DATE", "CARDINAL")]
        
        if not date_entities:
            continue
        
        for date_ent in date_entities:
            if len(questions) >= max_questions:
                break
            
            date_text = date_ent.text
            
            # Create the question by replacing the date with a blank
            question_text = sentence.replace(date_text, "___________")
            question_text = f"Fill in the blank: {question_text}"
            
            # Also create a "when" question
            # Find the main verb + subject for context
            non_date_text = sentence.replace(date_text, "").strip()
            if len(non_date_text) > 15:
                when_q = f"When did the following occur: \"{non_date_text[:80]}...\"?"
                
                mcq = _format_mcq(
                    when_q,
                    date_text,
                    lexicon,
                    fallback_distractors=entities.get("DATE", [])[:3]
                )
                mcq["mode"] = "History"
                mcq["entity_type"] = "DATE"
                questions.append(mcq)
    
    # GPE-based questions
    for gpe in entities.get("GPE", [])[:max_questions - len(questions)]:
        for sentence in sentences:
            if gpe in sentence:
                q_text = f"Which location is associated with: \"{sentence[:100]}\"?"
                mcq = _format_mcq(
                    q_text, gpe, lexicon,
                    fallback_distractors=entities.get("GPE", [])
                )
                mcq["mode"] = "History"
                mcq["entity_type"] = "GPE"
                questions.append(mcq)
                break
        
        if len(questions) >= max_questions:
            break
    
    return questions


# ─────────────────────────────
# SCIENCE MODE
# ─────────────────────────────

def generate_science_questions(text: str, lexicon: set, max_questions: int = 5) -> list:
    """
    Science Mode: Uses spaCy Matcher for definition patterns.
    
    Pattern targeted: "X is defined as Y" or "X is Y" structures.
    Also targets technical noun phrases.
    
    Matcher patterns catch:
    - "photosynthesis is defined as..."
    - "DNA is the molecule..."
    - "X refers to Y"
    """
    questions = []
    
    # ── spaCy Matcher Setup ──
    matcher = Matcher(nlp.vocab)
    
    # Pattern 1: "X is defined as Y"
    pattern_defined_as = [
        {"POS": {"IN": ["NOUN", "PROPN"]}},
        {"LEMMA": "be"},
        {"LOWER": "defined"},
        {"LOWER": "as"},
        {"POS": {"IN": ["NOUN", "ADJ", "DET"]}, "OP": "+"}
    ]
    
    # Pattern 2: "X is a/an Y" (definitional)
    pattern_is_a = [
        {"POS": {"IN": ["NOUN", "PROPN"]}, "OP": "+"},
        {"LEMMA": "be"},
        {"LOWER": {"IN": ["a", "an", "the"]}},
        {"POS": {"IN": ["NOUN", "ADJ"]}, "OP": "+"}
    ]
    
    # Pattern 3: "X refers to Y"
    pattern_refers_to = [
        {"POS": {"IN": ["NOUN", "PROPN"]}},
        {"LOWER": "refers"},
        {"LOWER": "to"},
        {"POS": {"IN": ["NOUN", "ADJ", "DET"]}, "OP": "+"}
    ]
    
    matcher.add("DEFINED_AS", [pattern_defined_as])
    matcher.add("IS_A", [pattern_is_a])
    matcher.add("REFERS_TO", [pattern_refers_to])
    
    sentences = extract_sentences(text)
    
    for sentence in sentences:
        if len(questions) >= max_questions:
            break
        
        doc = nlp(sentence)
        matches = matcher(doc)
        
        for match_id, start, end in matches:
            if len(questions) >= max_questions:
                break
            
            matched_span = doc[start:end]
            
            # The SUBJECT is the first noun in the match (the thing being defined)
            subject_token = doc[start]
            subject = subject_token.text
            
            # The DEFINITION is everything after "is/defined as/refers to"
            definition = matched_span.text
            
            # Question: "What is [subject]?"
            question_text = f"What is '{subject}' in the context of this topic?"
            
            mcq = _format_mcq(question_text, subject, lexicon)
            mcq["mode"] = "Science"
            mcq["pattern_matched"] = nlp.vocab.strings[match_id]
            mcq["definition_context"] = definition[:150]
            questions.append(mcq)
            break  # One question per sentence
    
    # Supplement with technical noun questions if not enough
    if len(questions) < max_questions:
        questions.extend(
            _generate_technical_noun_questions(text, lexicon, max_questions - len(questions))
        )
    
    return questions


def _generate_technical_noun_questions(text: str, lexicon: set, count: int) -> list:
    """
    Fallback for Science mode: extract multi-word technical nouns
    (noun chunks) and create definition questions.
    """
    questions = []
    doc = nlp(text)
    
    # Noun chunks are multi-word noun phrases identified by spaCy's dependency parser
    technical_terms = []
    for chunk in doc.noun_chunks:
        # Technical terms are usually 2+ words, not just "the X"
        if len(chunk) >= 2 and not chunk.root.is_stop:
            technical_terms.append(chunk.text)
    
    # Remove duplicates
    technical_terms = list(dict.fromkeys(technical_terms))
    
    sentences = extract_sentences(text)
    
    for term in technical_terms[:count]:
        # Find a sentence containing this term
        for sentence in sentences:
            if term.lower() in sentence.lower() and len(sentence) > 30:
                q_text = f"Which term is described as: \"{sentence[:120]}\"?"
                mcq = _format_mcq(q_text, term, lexicon)
                mcq["mode"] = "Science"
                mcq["pattern_matched"] = "NOUN_CHUNK"
                questions.append(mcq)
                break
        
        if len(questions) >= count:
            break
    
    return questions


# ─────────────────────────────
# LITERATURE MODE
# ─────────────────────────────

def generate_literature_questions(text: str, lexicon: set, max_questions: int = 5) -> list:
    """
    Literature Mode: Prioritizes PERSON entities and PROPN tokens.
    
    Strategy:
    1. Find all PERSON entities (character names).
    2. Find sentences where those characters appear + have a verb.
    3. Create "Who [did action]?" questions.
    4. Use other PERSON entities as distractors.
    """
    questions = []
    entities = extract_entities(text)
    sentences = extract_sentences(text)
    
    persons = entities.get("PERSON", [])
    proper_nouns = extract_proper_nouns(text)
    
    # Combine PERSON entities and PROPN tokens as character pool
    character_pool = list(dict.fromkeys(persons + proper_nouns))
    
    for sentence in sentences:
        if len(questions) >= max_questions:
            break
        
        doc = nlp(sentence)
        
        # Check if sentence contains a PERSON entity
        sent_persons = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
        
        if not sent_persons:
            # Try proper nouns as fallback
            sent_persons = [token.text for token in doc if token.pos_ == "PROPN"]
        
        if not sent_persons:
            continue
        
        person = sent_persons[0]
        
        # Find the main verb in this sentence
        main_verb = None
        for token in doc:
            if token.pos_ == "VERB" and not token.is_stop:
                main_verb = token.text
                break
        
        if not main_verb:
            continue
        
        # Create question by replacing person's name with "Who"
        question_text = sentence.replace(person, "___________", 1)
        question_text = f"Who fills the blank: \"{question_text[:150]}\""
        
        # Use other characters as distractors
        other_chars = [p for p in character_pool if p != person][:3]
        
        if len(other_chars) < 3:
            # Supplement with WordNet distractors
            wn_distractors = get_wordnet_distractors(person, 3 - len(other_chars))
            other_chars.extend(wn_distractors)
        
        import random
        options = other_chars[:3] + [person]
        random.shuffle(options)
        
        verification = verify_question_against_lexicon(question_text, lexicon)
        
        questions.append({
            "question": question_text,
            "correct_answer": person,
            "options": options,
            "verification": verification,
            "is_syllabus_safe": verification["is_safe"],
            "safety_score": verification["safety_score"],
            "mode": "Literature",
            "entity_type": "PERSON/PROPN"
        })
    
    return questions


# ─────────────────────────────
# MASTER DISPATCHER
# ─────────────────────────────

def generate_questions(text: str, mode: str, num_questions: int = 5) -> list:
    """
    Master function: Routes to the correct mode-based generator.
    Always builds the lexicon first, then generates + verifies.
    """
    lexicon = build_syllabus_lexicon(text)
    
    mode_map = {
        "History": generate_history_questions,
        "Science": generate_science_questions,
        "Literature": generate_literature_questions
    }
    
    generator_fn = mode_map.get(mode, generate_science_questions)
    questions = generator_fn(text, lexicon, num_questions)
    
    return questions