"""Conservative, explicit checks for generated instruction examples."""
import re
from difflib import SequenceMatcher
from functools import lru_cache

from common import normalize


NUMBER_WORDS = {
    'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
}


@lru_cache(maxsize=50000)
def normalized(text):
    return normalize(text)


def requested_list_count(instruction):
    match = re.search(
        r'\b(?:list|name|give|provide|identify)\s+(?:me\s+)?(?:exactly\s+)?'
        r'(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+'
        r'(?:[\w-]+\s+)?(?:examples|items|things|countries|reasons|ways|steps|names|benefits|drawbacks)\b',
        instruction.casefold())
    if not match:
        return None
    value = match.group(1)
    return NUMBER_WORDS.get(value, int(value) if value.isdigit() else None)


def answer_list_items(answer):
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    bullet_items = [line for line in lines if re.match(r'^(?:[-*•]|\d+[.)])\s+', line)]
    if bullet_items:
        return [re.sub(r'^(?:[-*•]|\d+[.)])\s+', '', line).strip() for line in bullet_items]
    if len(lines) == 1:
        line = lines[0].strip()
        clause = re.search(r'\b(?:including|namely|such as|for example)\s+(.+)$', line, flags=re.I)
        if clause:
            line = clause.group(1)
        parts = [part.strip().rstrip('.') for part in re.split(r',\s*', line) if part.strip()]
        if len(parts) >= 3:
            return parts
    return []


def validation_errors(item, known_prompts=(), near_duplicate_threshold=0.93):
    errors = []
    if set(item) != {'instruction', 'input', 'output'}:
        errors.append('schema_fields')
    invalid_types = [key for key in ('instruction', 'input', 'output')
                     if not isinstance(item.get(key), str)]
    if invalid_types:
        errors.extend(f'non_string_{key}' for key in invalid_types)
        return errors
    instruction_value = item.get('instruction')
    input_value = item.get('input')
    answer_value = item.get('output')
    instruction = instruction_value.strip() if isinstance(instruction_value, str) else ''
    context = input_value.strip() if isinstance(input_value, str) else ''
    answer = answer_value.strip() if isinstance(answer_value, str) else ''
    if not instruction:
        errors.append('empty_instruction')
    if not answer:
        errors.append('empty_output')
    if len(answer.split()) > 300:
        errors.append('output_over_300_words')
    if re.search(r'\b(?:a|an)\s+(?:a|an)\s+\w+', answer, flags=re.I):
        errors.append('repeated_indefinite_article')
    requested = requested_list_count(instruction)
    items = answer_list_items(answer)
    if requested is not None and items and requested != len(items):
        errors.append(f'list_count_{len(items)}_requested_{requested}')
    if items:
        normalized_items = [normalize(item) for item in items]
        if len(set(normalized_items)) < len(normalized_items):
            errors.append('duplicate_list_items')
    key = normalized(instruction + ' ' + context)
    if key:
        for known in known_prompts:
            candidate = normalized(str(known))
            if candidate == key:
                errors.append('duplicate_prompt')
                break
            if min(len(candidate), len(key)) >= 40 and abs(len(candidate) - len(key)) <= max(12, int(0.08 * max(len(candidate), len(key)))):
                matcher = SequenceMatcher(None, key, candidate, autojunk=False)
                if matcher.quick_ratio() >= near_duplicate_threshold and matcher.ratio() >= near_duplicate_threshold:
                    errors.append('near_duplicate_prompt')
                    break
    return errors
