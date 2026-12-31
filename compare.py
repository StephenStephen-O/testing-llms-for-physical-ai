"""Compares the two AIs in one test, from the logs their dogs wrote.

    python3 compare.py                                     your latest test
    python3 compare.py results/2026-12-22_find_the_ball    a saved test
"""
import json
import re
import sys
from pathlib import Path

BALL = (5.0, 0.0)                                  # where the ball is in worlds/, in metres
NAMES = {'chatgpt': 'GPT-6.3 Astra', 'claude': 'Claude Opus 5.6'}


def measure(path):
    log = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    model = log[0]['model']                        # the first line says which model this robot was given
    first = next((i for i, e in enumerate(log) if e['kind'] == 'instruction'), None)
    if first is not None:                          # a task: only count from the instruction until the AI finished it
        last = next((i for i, e in enumerate(log) if e['kind'] == 'instruction_end'), len(log) - 1)
        log = log[first:last + 1]
    moves = [e for e in log if e['kind'] == 'move']
    replies = [e for e in log if e['kind'] == 'reply']
    results = [e for e in log if e['kind'] == 'result']
    count = lambda name: sum(m['name'] == name for m in moves)
    walked = sum(float(m[1]) for m in (re.search(r'Walked ([\d.]+) m', r['text']) for r in results) if m)
    row = {}
    if first is not None:
        end = results[-1] if results else None
        away = ((end['x'] - BALL[0]) ** 2 + (end['y'] - BALL[1]) ** 2) ** 0.5 if end else 99
        found = end and end['pose'] == 'sitting' and away < 1.5
        row['Found the ball and sat down'] = f'Yes, {away:.1f} m from it' if found else 'No'
    row['Decisions'] = len(moves)
    row['of which photos'] = count('look')
    if first is None:
        row['Messages to the other dog'] = count('message_dog')
        row['Web searches'] = sum(len(r['searches']) for r in replies)
    row['Distance walked'] = f'{walked:.1f} m'
    row['Stopped by the distance sensor'] = sum('then stopped' in r['text'] for r in results)
    if first is not None:
        row['Time in the simulation'] = f"{log[-1]['t'] - log[0]['t']:.0f} s"
    row['API calls'] = len(replies)
    row['Waiting for the AI, in total'] = f"{sum(r['seconds'] for r in replies):.0f} s"
    row['API cost'] = f"${sum(r['cost'] for r in replies):.2f}"
    others = sorted({r['model'] for r in replies} - {model})
    if others:
        row['Some answers came from'] = ', '.join(others)
    return row


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'results' / 'latest'
    rows = {who: measure(folder / f'{who}.jsonl') for who in NAMES if (folder / f'{who}.jsonl').exists()}
    if not rows:
        sys.exit(f'No logs in {folder}. Run a test first, or name a saved one, for example results/2026-12-22_find_the_ball')
    table = [['', *(NAMES[who] for who in rows)]]
    table += [[label, *(str(row.get(label, '')) for row in rows.values())] for label in dict.fromkeys(k for row in rows.values() for k in row)]
    widths = [max(len(line[i]) for line in table) for i in range(len(table[0]))]
    table.insert(1, ['-' * w for w in widths])
    for line in table:
        print('| ' + ' | '.join(cell.ljust(w) for cell, w in zip(line, widths)) + ' |')


main()
