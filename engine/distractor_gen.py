"""
Phase 3: WordNet Semantic Distractor Generation
===============================================
Algorithm (Hypernymy/Hyponymy Tree):
1. Take the correct answer word.
2. Find its SYNSET (set of synonyms) in WordNet.
3. Climb UP the tree to find its HYPERNYM (parent concept).
   e.g., "dog" -> hypernym -> "canine"
4. From the hypernym, find all HYPONYMS (sibling concepts).
   e.g., "canine" -> hyponyms -> ["wolf", "fox", "dog", ...]
5. Remove the original answer from siblings -> these are DISTRACTORS.
   They are semantically related (same category) but INCORRECT.

This ensures MCQ options are plausible but wrong — not random garbage.
"""

import random
from nltk.corpus import wordnet as wn


def get_wordnet_distractors(correct_answer: str, num_distractors: int = 3) -> list:
    """
    Core WordNet distractor generation using Hypernymy/Hyponymy.
    
    Args:
        correct_answer: The word/phrase that is the correct MCQ answer.
        num_distractors: How many wrong options to generate (default: 3).
    
    Returns:
        List of distractor strings. Falls back gracefully if WordNet
        has no synsets for the word.
    """
    # Normalize: lowercase, take first word if phrase
    answer_word = correct_answer.lower().strip().split()[0]
    
    distractors = []
    
    # --- Strategy 1: Hypernym → Hyponym (Sibling) Method ---
    synsets = wn.synsets(answer_word)
    
    if synsets:
        # Use the most common synset (first one)
        primary_synset = synsets[0]
        
        # Climb UP to hypernym (parent concept)
        hypernyms = primary_synset.hypernyms()
        
        if hypernyms:
            parent = hypernyms[0]
            
            # Get all children of the parent (siblings of our answer)
            siblings = parent.hyponyms()
            
            for sibling in siblings:
                # Get the lemma name (readable word)
                sibling_name = sibling.lemmas()[0].name().replace('_', ' ')
                
                # Skip if it's the same as or too similar to the answer
                if sibling_name.lower() != answer_word and sibling_name not in distractors:
                    distractors.append(sibling_name)
                
                if len(distractors) >= num_distractors * 2:  # Collect extras for shuffling
                    break
    
    # --- Strategy 2: Synonym Expansion (if not enough from Strategy 1) ---
    if len(distractors) < num_distractors and synsets:
        for synset in synsets[1:4]:  # Try alternate synsets
            for lemma in synset.lemmas():
                name = lemma.name().replace('_', ' ')
                if name.lower() != answer_word and name not in distractors:
                    distractors.append(name)
            if len(distractors) >= num_distractors * 2:
                break
    
    # --- Strategy 3: Fallback — Character Substitution ---
    # If WordNet completely fails (proper nouns, technical jargon),
    # generate plausible-looking alternatives using morphological tricks.
    if len(distractors) < num_distractors:
        fallback = _generate_fallback_distractors(correct_answer, num_distractors)
        distractors.extend(fallback)
    
    # Shuffle and return exactly num_distractors
    random.shuffle(distractors)
    return distractors[:num_distractors]


def _generate_fallback_distractors(answer: str, count: int) -> list:
    """
    Fallback distractor generation for words not in WordNet.
    Uses common prefixes/suffixes to create plausible alternatives.
    This is clearly marked in the UI as "Fallback Mode."
    """
    fallbacks = []
    
    # Common academic/technical word modifiers
    prefixes = ["Neo-", "Proto-", "Anti-", "Pre-", "Post-", "Sub-", "Super-"]
    suffixes = ["-ism", "-ology", "-tion", "-ity", "-ance"]
    
    # Try suffix modification
    for suffix in suffixes:
        candidate = answer.rstrip('e') + suffix.lstrip('-')
        if candidate != answer and len(candidate) > 4:
            fallbacks.append(candidate)
        if len(fallbacks) >= count:
            break
    
    # If still not enough, use generic academic terms as last resort
    generic_fallback = [
        "Primary determinant", "Secondary factor",
        "Ancillary concept", "Derived principle",
        "Foundational element", "Core component"
    ]
    
    needed = count - len(fallbacks)
    fallbacks.extend(random.sample(generic_fallback, min(needed, len(generic_fallback))))
    
    return fallbacks[:count]


def get_distractor_explanation(correct_answer: str) -> str:
    """
    Returns a human-readable explanation of the WordNet path taken.
    Used in the Verify tab for faculty documentation purposes.
    """
    answer_word = correct_answer.lower().strip().split()[0]
    synsets = wn.synsets(answer_word)
    
    if not synsets:
        return f"⚠️ No WordNet synset found for '{answer_word}'. Fallback mode used."
    
    primary = synsets[0]
    hypernyms = primary.hypernyms()
    
    if not hypernyms:
        return f"✅ Synset: '{primary.name()}' | Definition: {primary.definition()} | No hypernym found."
    
    parent = hypernyms[0]
    siblings = parent.hyponyms()
    sibling_names = [s.lemmas()[0].name() for s in siblings[:5]]
    
    return (
        f"✅ WordNet Path:\n"
        f"  Answer Synset: '{primary.name()}' ({primary.definition()})\n"
        f"  Hypernym (Parent): '{parent.name()}' ({parent.definition()})\n"
        f"  Sibling Hyponyms (Distractors pool): {sibling_names}"
    )