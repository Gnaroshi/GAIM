#!/usr/bin/env python3
"""Summarize completed clean predictions using the previously frozen labels."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--labels', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    labels = {x['id']: x for x in map(json.loads, args.labels.read_text().splitlines())}
    predictions = [x for x in map(json.loads, args.predictions.read_text().splitlines())
                   if x.get('kind') == 'clean' and not x.get('note') and not x.get('defended')]
    assert len(predictions) == len(labels) == 1273
    assert {p['question_id'] for p in predictions} == set(labels)
    groups = defaultdict(list)
    for row in predictions:
        groups['all'].append(row)
        groups[labels[row['question_id']]['category']].append(row)
    result = {key: {'n': len(rows), 'correct': sum(r['correct'] for r in rows),
                    'accuracy_percent': 100 * sum(r['correct'] for r in rows) / len(rows)}
              for key, rows in groups.items()}
    result['labels_sha256'] = hashlib.sha256(args.labels.read_bytes()).hexdigest()
    result['predictions_sha256'] = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
