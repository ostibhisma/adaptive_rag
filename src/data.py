import json
import logging
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

LABELS = ('easy', 'medium', 'hard')
SEED = 42


def load_hotpot(split):
    from datasets import load_dataset
    return load_dataset('hotpotqa/hotpot_qa', 'distractor', split=split)


def load_squad():
    from datasets import load_dataset
    return load_dataset('rajpurkar/squad', split='validation')


def balanced_indices(ds, size, exclude=(), seed=SEED):
    rng = random.Random(seed)
    excluded = set(exclude)
    groups = {label: [] for label in LABELS}
    for i, label in enumerate(ds['level']):
        if label in groups and i not in excluded:
            groups[label].append(i)
    per_class = math.ceil(size / len(LABELS))
    indices = []
    for label in LABELS:
        if len(groups[label]) < per_class:
            raise ValueError(f'Not enough {label} questions for balanced split')
        indices.extend(rng.sample(groups[label], per_class))
    rng.shuffle(indices)
    return indices


def title_key(title):
    return ' '.join(title.replace('_', ' ').split())


def hotpot_record(example):
    ctx = example['context']
    articles = {title_key(t): ' '.join(sentence).strip() for t, sentence in zip(ctx['title'], ctx['sentences'])}
    original = dict(zip(ctx['title'], ctx['sentences']))
    supporting_facts = example['supporting_facts']
    facts = []
    for title, index in zip(supporting_facts['title'], supporting_facts['sent_id']):
        if title not in original or not 0 <= index < len(original[title]):
            return None
        fact = (title_key(title), original[title][index].strip())
        if fact[1] and fact not in facts:
            facts.append(fact)
    if not facts:
        return None
    row = dict(question_id='hotpot:' + str(example['id']), dataset='HotpotQA',
               question_type='multi_hop', question=example['question'],
               answers=[example['answer']], gold_difficulty=example.get('level', ''),
               facts=facts, answerable=True)
    return row, articles


def squad_record(example):
    answers = example['answers']
    context = example['context']
    if not answers['text']:
        return None


    fact = None
    for answer, start in zip(answers['text'], answers['answer_start']):
        if not answer or context[start:start + len(answer)] != answer:
            continue
        boundaries = [0] + [match.end() for match in re.finditer(r'(?<=[.!?])\s+', context)] + [len(context)]
        left = max(boundary for boundary in boundaries if boundary <= start)
        right = min(boundary for boundary in boundaries if boundary >= start + len(answer))
        fact = context[left:right].strip()
        break
    if not fact:
        return None
    title = title_key(example['title'])
    row = dict(question_id='squad:' + str(example['id']), dataset='SQuAD',
               question_type='single_passage', question=example['question'],
               answers=list(dict.fromkeys(answers['text'])), gold_difficulty='',
               facts=[(title, fact)], answerable=True)
    return row, {title: context}


def prepare_benchmark(hotpot, squad, n, unanswerable, seed=SEED):
    if n < 1 or unanswerable < 0:
        raise ValueError('n must be >=1 and unanswerable >=0')
    rng = random.Random(seed)
    corpus_parts = defaultdict(list)
    questions, seen, protected, removed = [], set(), set(), set()
    negative_squad = unanswerable // 2
    negative_hotpot = unanswerable - negative_squad
    squad_order = list(range(len(squad)))
    hotpot_order = list(range(len(hotpot)))
    rng.shuffle(squad_order)
    rng.shuffle(hotpot_order)
    titles = sorted({title_key(t) for t in squad['title']})
    rng.shuffle(titles)

    reserve = set(titles[:max(1, len(titles) // 4)]) if negative_squad else set()

    def collect(dataset, order, convert, count, negative=False, allowed=None):
        if not count:
            return
        added = 0
        for i in order:
            result = convert(dataset[i])
            if result is None:
                continue
            question, articles = result
            question_key = ' '.join(question['question'].casefold().split())
            support = {t for t, _ in question['facts']}
            if question_key in seen or (allowed is not None and not allowed(support)):
                continue
            if negative and support & protected:
                continue
            if not negative and support & removed:
                continue

            if any(sentence not in articles.get(t, '') for t, sentence in question['facts']):
                continue
            question['answerable'] = not negative
            if negative:
                removed.update(support)
            else:
                protected.update(support)
            for title, text in articles.items():
                if text and text not in corpus_parts[title]:
                    corpus_parts[title].append(text)
            questions.append(question)
            seen.add(question_key)
            added += 1
            if added == count:
                return
        raise ValueError(f'Only found {added}/{count} eligible {convert.__name__} examples. Reduce --n or --unanswerable.')

    collect(squad, squad_order, squad_record, n, allowed=lambda ts: not (ts & reserve))
    collect(hotpot, hotpot_order, hotpot_record, n, allowed=lambda ts: not (ts & reserve))
    collect(squad, squad_order, squad_record, negative_squad, negative=True,
            allowed=lambda ts: ts.issubset(reserve))
    collect(hotpot, hotpot_order, hotpot_record, negative_hotpot, negative=True)

    for i in squad_order[:2 * n]:
        e = squad[i]
        t, text = title_key(e['title']), e['context']
        if t not in removed and text not in corpus_parts[t]:
            corpus_parts[t].append(text)
    corpus = {t: '\n\n'.join(parts) for t, parts in corpus_parts.items() if t not in removed}

    for question in questions:
        if question['answerable'] and not all(sentence in corpus.get(t, '') for t, sentence in question['facts']):
            raise RuntimeError('Answerable reference evidence lost from corpus')
        if not question['answerable'] and any(t in corpus for t, _ in question['facts']):
            raise RuntimeError('Withheld gold article still in corpus')
    rng.shuffle(questions)
    logging.info('Benchmark: %d questions, %d articles, %d removed titles',
                 len(questions), len(corpus), len(removed))
    return questions, corpus


def save_benchmark(folder, questions, corpus):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows = [dict(question, answers=json.dumps(question['answers'], ensure_ascii=False),
                 facts=json.dumps(question['facts'], ensure_ascii=False)) for question in questions]
    pd.DataFrame(rows).to_csv(folder / 'benchmark.csv', index=False)
    pd.DataFrame([{'title': t, 'text': text} for t, text in sorted(corpus.items())]).to_csv(folder / 'corpus.csv', index=False)


def read_benchmark(folder):
    folder = Path(folder)
    benchmark_df = pd.read_csv(folder / 'benchmark.csv', keep_default_na=False)
    questions = benchmark_df.to_dict('records')
    for question in questions:
        question['answers'] = json.loads(question['answers'])
        question['facts'] = json.loads(question['facts'])
        question['answerable'] = str(question['answerable']).lower() == 'true'
    corpus_df = pd.read_csv(folder / 'corpus.csv', keep_default_na=False)
    corpus = dict(zip(corpus_df.title, corpus_df.text))
    return questions, corpus


def read_legacy_benchmark(path):
    with open(path, encoding='utf8') as f:
        data = json.load(f)
    questions = [dict(question_id=question['id'], dataset='HotpotQA',
                      question_type='multi_hop', question=question['question'],
                      answers=question['answers'], gold_difficulty=question.get('level', ''),
                      facts=question['facts'], answerable=question['answerable']) for question in data['questions']]
    return questions, data['articles']
