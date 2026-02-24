import json
import re
from collections import Counter

def has_repeated_words(text, threshold=5):
    """
    Check if text has excessive word repetition.
    Returns True if any word appears more than threshold times.
    """
    if not text:
        return False

    # Split into words and count
    words = text.lower().split()
    word_counts = Counter(words)

    # Check for excessive repetition
    for word, count in word_counts.items():
        if len(word) > 3 and count > threshold:  # Ignore short words like "the", "is"
            return True
    return False

def has_repeated_phrases(text, min_phrase_length=20):
    """
    Check if text has repeated phrases (sequences of words).
    """
    if not text or len(text) < min_phrase_length * 2:
        return False

    # Look for repeated substrings
    for i in range(len(text) - min_phrase_length):
        phrase = text[i:i+min_phrase_length]
        # Check if this phrase appears again later
        if text.count(phrase) > 2:  # Appears more than twice
            return True
    return False

def analyze_jsonl(file_path):
    """
    Analyze JSONL file for blank and repeated predictions.
    """
    blank_predictions = []
    repeated_predictions = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                sample_id = data.get('id', f'line_{line_num}')
                parsed_pred = data.get('parsed_prediction', '')

                # Check for blank prediction
                if not parsed_pred or parsed_pred.strip() == '':
                    blank_predictions.append({
                        'id': sample_id,
                        'line': line_num,
                        'question': data.get('question', '')[:100]  # First 100 chars
                    })

                # Check for repeated words/phrases
                elif has_repeated_words(parsed_pred, threshold=10) or has_repeated_phrases(parsed_pred):
                    repeated_predictions.append({
                        'id': sample_id,
                        'line': line_num,
                        'parsed_prediction': parsed_pred[:200] + ('...' if len(parsed_pred) > 200 else ''),  # First 200 chars
                        'length': len(parsed_pred),
                        'question': data.get('question', '')[:100]
                    })

            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
                continue

    return blank_predictions, repeated_predictions

# Analyze the file
# input_file = '/workspace/outputs/CRUX/internvl3_5_38b_7000/cot_20260221_150321.jsonl'
# input_file = '/workspace/outputs/CRUX/internvl3_5_38b_26000/cot_GQA.jsonl'
# input_file = '/workspace/outputs/CRUX/internvl3_5_38b_30000/cot_20260221_053808.jsonl'
# input_file = '/workspace/outputs/CRUX/internvl3_5_38b_crit_300/cot_20260222_235159.jsonl'
# input_file = '/workspace/outputs/CRUX/internvl3_5_38b_crit_1100/cot_20260222_090051.jsonl'
# input_file = '/workspace/outputs/CRUX/internvl3_5_38b_crit_500/cot_20260222_034828 copy.jsonl'
input_file = '/workspace/outputs/CRUX/internvl3_5_38b_crit_1100/cot_20260222_090051.jsonl'

blank_preds, repeated_preds = analyze_jsonl(input_file)

# Print results
print("=" * 80)
print(f"BLANK PREDICTIONS: {len(blank_preds)}, {len(blank_preds)/858:.0%} samples found")
# print("=" * 80)
# for item in blank_preds:
#     print(f"\nID: {item['id']}")
#     print(f"Line: {item['line']}")
#     print(f"Question: {item['question']}")
#     print("-" * 40)

print("\n" + "=" * 80)
print(f"REPEATED WORD/PHRASE PREDICTIONS: {len(repeated_preds)}, {len(repeated_preds)/858:.0%} samples found")
# print("=" * 80)
# for item in repeated_preds:
#     print(f"\nID: {item['id']}")
#     print(f"Line: {item['line']}")
#     print(f"Length: {item['length']} characters")
#     print(f"Question: {item['question']}")
#     print(f"Parsed Prediction (first 200 chars): {item['parsed_prediction']}")
#     print("-" * 40)

# Save to files
# with open('/workspace/blank_predictions.json', 'w', encoding='utf-8') as f:
#     json.dump(blank_preds, f, indent=2, ensure_ascii=False)

# with open('/workspace/repeated_predictions.json', 'w', encoding='utf-8') as f:
#     json.dump(repeated_preds, f, indent=2, ensure_ascii=False)

# print("\n" + "=" * 80)
# print("Results saved to:")
# print("  - /workspace/blank_predictions.json")
# print("  - /workspace/repeated_predictions.json")
# print("=" * 80)
