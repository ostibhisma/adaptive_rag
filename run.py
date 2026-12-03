import argparse
import csv
import logging
import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.data import (LABELS, balanced_indices, load_hotpot, load_squad, prepare_benchmark,
                      read_benchmark, read_legacy_benchmark, save_benchmark)
from src.difficulty_classifier import train_classifier
from src.experiment import CORE, EXTENDED, run_condition
from src.generation import LLM
from src.retrieval import Retriever, EMBEDDING_MODEL
from src.reporting import write_reports, paired_statistics


def get_classifier(cache, train_enabled, size):
    path = cache / 'difficulty_classifier.joblib'
    if path.exists():
        logging.info('Loading existing logistic regression: %s (no retraining)', path)
        return joblib.load(path)
    if not train_enabled:
        raise RuntimeError('No saved classifier. Run with --clf-train true first.')
    logging.info('Loading HotpotQA train split for the classifier')
    training_data = load_hotpot('train')
    training_indices = balanced_indices(training_data, max(1000, size))
    validation_indices = balanced_indices(training_data, 300, exclude=training_indices, seed=43)
    training = training_data.select(training_indices)
    logging.info('Training logistic regression once: %s', pd.Series(training['level']).value_counts().to_dict())
    model = train_classifier(training, save_path=path)
    pd.DataFrame({'question_id': training['id'], 'level': training['level']}).to_csv(cache / 'classifier_training_ids.csv', index=False)
    validation_data = training_data.select(validation_indices)
    predicted = model.predict(validation_data['question'])
    report = classification_report(validation_data['level'], predicted, labels=list(LABELS), zero_division=0, output_dict=True)
    rows = []
    for label in list(LABELS) + ['macro avg', 'weighted avg']:
        rows.append(dict(label=label, **report[label]))
    rows.append(dict(label='accuracy', accuracy=report['accuracy']))
    pd.DataFrame(rows).to_csv(cache / 'classifier_validation.csv', index=False)
    matrix = confusion_matrix(validation_data['level'], predicted, labels=list(LABELS))
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).rename_axis('actual_label').to_csv(cache / 'classifier_confusion_matrix.csv')
    logging.info('Held-out classifier accuracy: %.3f (separate balanced HotpotQA training-split sample)', report['accuracy'])
    return model


def parse_args():
    parser = argparse.ArgumentParser(description='Run the same questions through each strategy. All experiment results are CSV.')
    parser.add_argument('--n', type=int, default=5, help='Answerable questions PER type (SQuAD and HotpotQA)')
    parser.add_argument('--unanswerable', type=int, default=2, help='Total constructed unanswerable questions')
    parser.add_argument('--clf-train', choices=['true', 'false'], default='true', help='Train only if no saved classifier exists')
    parser.add_argument('--train-size', type=int, default=1002)
    parser.add_argument('--ollama-model', default='qwen3:4b')
    parser.add_argument('--judge-model', default='qwen3:4b', help='Keep this identical when comparing generators')
    parser.add_argument('--output', type=Path, default=None, help='Run output directory (must be new or empty)')
    parser.add_argument('--cache', type=Path, default=Path('outputs'), help='Persistent classifier and ChromaDB')
    parser.add_argument('--chunk-size', type=int, default=512)
    parser.add_argument('--chunk-overlap', type=int, default=100)
    parser.add_argument('--max-k', type=int, default=8, help='Adaptive maximum K; one extra retrieval attempt')
    parser.add_argument('--benchmark-dir', type=Path, help='Reuse saved benchmark.csv and corpus.csv folder')
    parser.add_argument('--benchmark-json', type=Path, help='Optional legacy HotpotQA benchmark')
    parser.add_argument('--extended', action='store_true', help='Additional ablations, controls and paired statistics')
    parser.add_argument('--ollama-url', default='http://localhost:11434')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.n < 1 or args.unanswerable < 0 or not 0 <= args.chunk_overlap < args.chunk_size or not 5 <= args.max_k <= 10:
        raise ValueError('Require n>=1, unanswerable>=0, 0<=overlap<chunk_size, 5<=max-k<=10')
    if args.benchmark_dir and args.benchmark_json:
        raise ValueError('Choose only one benchmark source')
    output = args.output or args.cache / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Output already contains files: {output}. Use a fresh directory.')
    output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(output / 'run.log', mode='w', encoding='utf8'), logging.StreamHandler(sys.stdout)], force=True)
    for name in ('httpx', 'httpcore', 'urllib3', 'huggingface_hub'):
        logging.getLogger(name).setLevel(logging.WARNING)
    llm, judge = LLM(args.ollama_model, args.ollama_url), LLM(args.judge_model, args.ollama_url)
    llm.preflight()
    if args.judge_model != args.ollama_model:
        judge.preflight()
    classifier = get_classifier(args.cache, args.clf_train == 'true', args.train_size)

    import shutil
    for name in ('classifier_validation.csv', 'classifier_confusion_matrix.csv'):
        source = args.cache / name
        if source.exists() and source.resolve() != (output / name).resolve():
            shutil.copyfile(source, output / name)
    if args.benchmark_dir:
        questions, corpus = read_benchmark(args.benchmark_dir)
    elif args.benchmark_json:
        questions, corpus = read_legacy_benchmark(args.benchmark_json)
    else:
        questions, corpus = prepare_benchmark(load_hotpot('validation'), load_squad(), args.n, args.unanswerable)
    if not questions or not corpus:
        raise ValueError('Empty benchmark')
    for q in questions:
        if q['answerable'] and not all(sentence.strip() in corpus.get(title, '') for title, sentence in q['facts']):
            raise ValueError(f"Missing reference evidence in benchmark for {q['question_id']}")
        if not q['answerable'] and any(title in corpus for title, _ in q['facts']):
            raise ValueError(f"Withheld reference article in benchmark for {q['question_id']}")
    save_benchmark(output / 'benchmark', questions, corpus)
    methods = CORE + EXTENDED if args.extended else CORE
    pd.DataFrame([dict(**vars(args), actual_questions=len(questions), corpus_articles=len(corpus),
                       embedding_model=EMBEDDING_MODEL, seed=42, methods=' | '.join(methods))]).to_csv(output / 'configuration.csv', index=False)
    retriever = Retriever(corpus, args.cache / 'chroma_db', args.chunk_size, args.chunk_overlap)
    rows = []
    path = output / 'question_results.csv'

    with path.open('w', encoding='utf-8-sig', newline='') as results_file:
        writer = None
        for question_number, question in enumerate(questions, 1):
            for method in methods:
                logging.info('Question %d/%d | %s | %s', question_number, len(questions), method, question['question'])
                row = run_condition(question, method, classifier, retriever, llm, judge, args.max_k)
                if writer is None:
                    writer = csv.DictWriter(results_file, fieldnames=[column for column in row if column != 'retrieved_context'], extrasaction='ignore')
                    writer.writeheader()
                writer.writerow(row)
                results_file.flush()
                rows.append(row)
                logging.info('Answer=%r EM=%s F1=%s faithfulness=%s K=%s latency=%ss status=%s',
                             row['llm_answer'], row['exact_match'], row['f1'], row['faithfulness'], row['final_k'], row['latency_seconds'], row['status'])

            if question_number == 2 and all(result_row['technical_failure'] for result_row in rows):
                logging.error('All first two questions failed in every condition; stopping. Check run.log.')
                break
    results = pd.DataFrame(rows)
    write_reports(results, output)
    if args.extended:
        paired_statistics(results, output)
    logging.info('Finished %d/%d planned condition-question evaluations. Results: %s', len(rows), len(questions)*len(methods), output)
    if len(rows) < len(questions)*len(methods):
        raise RuntimeError('Run incomplete; partial CSVs are available. Fix errors before rerunning.')
    print('\nMain files: question_results.csv, summary_metrics.csv, routing_study.csv, run.log')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        logging.warning('Interrupted; completed rows remain in question_results.csv')
        raise
    except Exception:
        logging.exception('Experiment stopped')
        raise
