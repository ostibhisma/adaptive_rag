from itertools import combinations
import logging

import numpy as np
import pandas as pd

METRICS = ['exact_match', 'f1', 'reference_exact_match', 'reference_f1', 'faithfulness', 'recall_at_5', 'recall_at_10',
           'final_evidence_recall', 'joint_evidence_recall', 'article_recall', 'article_precision', 'mrr',
           'task_success', 'false_refusal', 'correct_refusal', 'difficulty_correct',
           'refused', 'rag_used', 'direct_used', 'direct_attempted', 'retry_used', 'technical_failure',
           'initial_k', 'final_k', 'latency_seconds', 'llm_calls', 'input_tokens', 'output_tokens', 'total_tokens',
           'retrieval_rounds', 'retrieval_operations', 'judge_calls', 'judge_tokens']


def summarize(group):
    question_count = len(group)
    row = dict(questions=question_count, answerable_questions=int(group.answerable.sum()) if question_count else 0,
               unanswerable_questions=int((~group.answerable).sum()) if question_count else 0,
               faithfulness_scored=int(group.faithfulness.notna().sum()),
               judge_failures=int(group.judge_error.fillna('').ne('').sum()),
               token_count_missing_rows=int(group.total_tokens.isna().sum()),
               direct_completed=int(group.direct_used.sum()) if question_count else 0,
               rag_rows=int(group.rag_used.sum()) if question_count else 0,
               dense_initial_routes=int(group.initial_algorithm.eq('dense').sum()),
               hybrid_initial_routes=int(group.initial_algorithm.eq('hybrid').sum()))
    for column in METRICS:
        value = pd.to_numeric(group[column], errors='coerce').mean()
        row[column] = round(float(value), 5) if pd.notna(value) else None
    return row


def write_reports(df, output):
    methods = df.method.drop_duplicates().tolist()
    overall = [dict(method=method, **summarize(df[df.method == method])) for method in methods]
    pd.DataFrame(overall).to_csv(output / 'summary_metrics.csv', index=False)


    adaptive = df[df.method == 'adaptive']
    direct_ids = set(adaptive.loc[adaptive.direct_used, 'question_id'])
    retrieval_ids = set(adaptive.loc[adaptive.rag_used, 'question_id'])
    groups = {
        'answerable_single_passage': df.answerable & df.question_type.eq('single_passage'),
        'answerable_multi_hop': df.answerable & df.question_type.eq('multi_hop'),
        'unanswerable_constructed': ~df.answerable,
        'adaptive_selected_direct': df.question_id.isin(direct_ids),
        'adaptive_selected_retrieval': df.question_id.isin(retrieval_ids),
    }
    rows = [dict(group=name, method=method, **summarize(df[mask & df.method.eq(method)]))
            for name, mask in groups.items() for method in methods]
    pd.DataFrame(rows).to_csv(output / 'routing_study.csv', index=False)

    deployable = df[~df.method.eq('gold_hop_router')]
    oracle = []
    for metric in ('exact_match', 'f1', 'faithfulness', 'task_success'):
        best = deployable.groupby('question_id')[metric].max().dropna()
        oracle.append(dict(metric=metric, questions=len(best), oracle_best_mean=best.mean() if len(best) else None))
    pd.DataFrame(oracle).to_csv(output / 'oracle_summary.csv', index=False)

    eligible = df[df.rag_used & ~df.refused & ~df.technical_failure].copy()
    rng = np.random.default_rng(42)
    queues = [list(rng.permutation(method_group.index)) for _, method_group in eligible.groupby('method')]
    indices = []
    while any(queues) and len(indices) < 100:
        for queue in queues:
            if queue and len(indices) < 100:
                indices.append(queue.pop())
    review = eligible.loc[indices, ['question_id', 'method', 'question', 'llm_answer', 'retrieved_context',
                                    'supported_claims', 'total_claims', 'faithfulness']].copy()
    review['human_supported_claims'] = ''
    review['human_total_claims'] = ''
    review['notes'] = ''
    review.to_csv(output / 'human_review.csv', index=False)
    logging.info('Wrote summary_metrics.csv, routing_study.csv, oracle_summary.csv and human_review.csv')


def paired_statistics(df, output):
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(42)
    rows = []
    for metric in ('exact_match', 'f1', 'faithfulness', 'task_success', 'final_evidence_recall', 'latency_seconds', 'total_tokens'):
        wide = df.pivot(index='question_id', columns='method', values=metric)
        for first_method, second_method in combinations(wide.columns, 2):
            paired = wide[[first_method, second_method]].dropna()
            differences = (paired[first_method] - paired[second_method]).to_numpy(dtype=float)
            question_count = len(differences)
            if question_count < 2:
                continue

            means = np.concatenate([differences[rng.integers(0, question_count, size=(100, question_count))].mean(axis=1) for _ in range(100)])
            lower_bound, upper_bound = np.quantile(means, [.025, .975])
            p_value = 1.0 if np.all(differences == 0) else float(wilcoxon(differences).pvalue)
            standard_deviation = differences.std(ddof=1)
            rows.append(dict(metric=metric, method_a=first_method, method_b=second_method, paired_questions=question_count,
                             mean_difference=differences.mean(), ci_low=lower_bound, ci_high=upper_bound, p_value=p_value,
                             paired_cohens_d=differences.mean()/standard_deviation if standard_deviation else None))
    stats = pd.DataFrame(rows)
    if len(stats):
        stats['holm_p_value'] = np.nan
        for _, group in stats.groupby('metric'):
            ordered = group.sort_values('p_value')
            p_value = np.minimum(1, np.maximum.accumulate(ordered.p_value.to_numpy() * np.arange(len(ordered), 0, -1)))
            stats.loc[ordered.index, 'holm_p_value'] = p_value
    stats.to_csv(output / 'paired_statistics.csv', index=False)
