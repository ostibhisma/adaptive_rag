import logging
import time
from collections import defaultdict

from src.difficulty_classifier import get_initial_k
from src.generation import (Usage, ModelError, REFUSAL, answer_question, check_evidence,
                            rewrite_question, judge_faithfulness, is_refusal, passage_text)
from src.metrics import answer_em_f1, retrieval_metrics
from src.retrieval import merge_documents

CORE = ['naive', 'hybrid', 'adaptive', 'adaptive_rag_only', 'direct_llm']
EXTENDED = ['hybrid_k10', 'hybrid_reformulation', 'routing_only', 'evidence_only',
            'routing_evidence', 'gold_hop_router']


def normalized(text):
    return ' '.join(text.casefold().split())


def evidence_recall(docs, facts):
    if not facts:
        return None


    grouped = defaultdict(list)
    for document in docs:
        grouped[document['title']].append(document)
    texts = defaultdict(list)
    for title, group in grouped.items():
        merged = []
        for document in sorted(group, key=lambda x: x.get('start', -1)):
            start, text = document.get('start', -1), document['text']
            if start >= 0 and merged and merged[-1][0] >= 0:
                previous_start, previous_text = merged[-1]
                overlap = previous_start + len(previous_text) - start
                if 0 <= overlap <= len(previous_text) and (overlap == 0 or previous_text[-overlap:] == text[:overlap]):
                    if len(text) > overlap:
                        merged[-1] = (previous_start, previous_text + text[overlap:])
                    continue
            merged.append((start, text))
        texts[title] = [normalized(document['text']) for document in group] + [normalized(text_part) for _, text_part in merged]
    return sum(any(normalized(sentence) in text for text in texts[title])
               for title, sentence in facts) / len(facts)


def run_condition(question, method, classifier, retriever, llm, judge, max_k=8):
    if method not in CORE + EXTENDED:
        raise ValueError(f'Unknown method: {method}')
    question_text = question['question']
    usage, judge_usage = Usage(), Usage()
    start = time.perf_counter()
    docs, initial_ranked, search_methods, queries = [], [], [], []
    answer = direct_answer = None
    predicted_level = confidence = initial_k = initial_algorithm = None
    first_check = None
    direct_attempted = retried = False
    errors = []
    route_methods = {'adaptive', 'adaptive_rag_only', 'routing_only', 'routing_evidence'}
    evidence_methods = {'adaptive', 'adaptive_rag_only', 'evidence_only', 'routing_evidence'}


    allow_direct = method in {'adaptive', 'routing_only', 'routing_evidence'}
    k = 10 if method == 'hybrid_k10' else 5
    algorithm = 'dense' if method in {'naive', 'evidence_only'} else 'hybrid'
    retrieval_calls = 0

    def search(query, mode, requested_k):
        nonlocal retrieval_calls
        search_methods.append(mode)
        queries.append(query)
        retrieval_calls += 2 if mode == 'hybrid' else 1
        return retriever.search(query, mode, requested_k)

    try:
        if method in route_methods:
            k, predicted_level = get_initial_k(question_text, classifier)
            if hasattr(classifier, 'predict_proba'):
                confidence = float(max(classifier.predict_proba([question_text])[0]))
            algorithm = 'hybrid' if predicted_level == 'hard' else 'dense'
            logging.info('Router predicted=%s confidence=%s retrieval_if_needed=%s k=%s', predicted_level, confidence, algorithm, k)
        elif method == 'gold_hop_router':

            k, algorithm = (4, 'hybrid') if question['question_type'] == 'multi_hop' else (3, 'dense')
        if method == 'direct_llm' or (allow_direct and predicted_level == 'easy'):
            direct_attempted = True
            try:
                direct_answer = answer_question(llm, question_text, None, usage)
            except ModelError as exc:
                errors.append('direct: ' + str(exc))
                if method == 'direct_llm':
                    raise

            if method == 'direct_llm' or (direct_answer is not None and not is_refusal(direct_answer)):
                answer = direct_answer
        if method != 'direct_llm' and answer is None:
            initial_k, initial_algorithm = k, algorithm
            initial_ranked = search(question_text, algorithm, k)
            docs = initial_ranked[:k]
            logging.info('Initial passages: %s', [(document['id'], document['title']) for document in docs])
            if method == 'hybrid_reformulation':
                try:
                    query = rewrite_question(llm, question_text, docs, usage)
                except ModelError as exc:
                    errors.append('rewrite: ' + str(exc))
                    query = question_text
                docs = merge_documents(docs, search(query, 'hybrid', 10), 10)
                retried = True
            answer = answer_question(llm, question_text, docs, usage)
            if method in evidence_methods:
                missing = ''
                try:
                    check = check_evidence(llm, question_text, answer, docs, usage)
                    first_check = check['supported']
                    missing = check['missing_query'].strip()
                except ModelError as exc:
                    errors.append('check: ' + str(exc))

                if first_check is not True or is_refusal(answer):
                    retried = True
                    target = min(max_k, k + 2)

                    query = (missing or question_text) if method in {'adaptive', 'adaptive_rag_only'} else question_text
                    docs = merge_documents(docs, search(query, 'hybrid', target), target)
                    logging.info('Retry: %s, k=%s, passages=%s', query, target, [(document['id'], document['title']) for document in docs])

                    answer = answer_question(llm, question_text, docs, usage)
    except (ModelError, RuntimeError, ValueError, KeyError) as exc:
        logging.exception('Pipeline failure question=%s method=%s', question['question_id'], method)
        errors.append(str(exc))
        answer = None
    latency = time.perf_counter() - start


    answerable = bool(question['answerable'])
    has_refused = is_refusal(answer)
    has_failed = answer is None
    scores = [answer_em_f1(answer, gold) for gold in question['answers']] if not has_failed and not has_refused else [(0.0, 0.0)]
    reference_em = max(score[0] for score in scores)
    reference_f1 = max(score[1] for score in scores)
    em, f1 = (reference_em, reference_f1) if answerable else (None, None)
    facts = question['facts'] if answerable else []
    recall = evidence_recall(docs, facts)
    titles = {text_part for text_part, _ in facts}
    article_metrics = retrieval_metrics(docs, titles) if titles else {}
    faithfulness = supported = total = None
    judge_error = ''
    if docs and not has_failed and not has_refused:
        try:
            faithfulness, supported, total = judge_faithfulness(judge, question_text, answer, docs, judge_usage)
        except ModelError as exc:
            judge_error = str(exc)
            logging.warning('Faithfulness missing: %s', exc)
    direct_used = not search_methods and not has_failed
    task_success = float(not has_failed and ((bool(em) and not has_refused) if answerable else has_refused))
    return dict(
        question_id=question['question_id'], dataset=question['dataset'], question_type=question['question_type'],
        answerable=answerable, method=method, question=question_text,
        expected_answer=' | '.join(question['answers']) if answerable else REFUSAL,
        original_reference_answer=' | '.join(question['answers']), gold_difficulty=question['gold_difficulty'],
        predicted_difficulty=predicted_level, classifier_confidence=confidence,
        difficulty_correct=float(predicted_level == question['gold_difficulty']) if predicted_level and question['gold_difficulty'] else None,
        rag_used=bool(search_methods), direct_attempted=direct_attempted, direct_used=direct_used,
        direct_attempt_answer=direct_answer, initial_algorithm=initial_algorithm or ('none' if not search_methods else ''),
        final_algorithm=search_methods[-1] if search_methods else 'none',
        retrieval_path=' -> '.join(search_methods) if search_methods else ('direct' if direct_attempted else 'not_started'),
        initial_k=initial_k or 0, final_k=len(docs), retry_used=retried, first_evidence_check=first_check,
        search_queries=' | '.join(queries), retrieved_titles=' | '.join(dict.fromkeys(document['title'] for document in docs)),
        retrieved_chunk_ids=' | '.join(document['id'] for document in docs),
        exact_match=em, f1=f1, reference_exact_match=reference_em, reference_f1=reference_f1, faithfulness=faithfulness, supported_claims=supported, total_claims=total,
        recall_at_5=evidence_recall(initial_ranked[:5], facts) if initial_ranked else None,
        recall_at_10=evidence_recall(initial_ranked[:10], facts) if initial_ranked else None,
        final_evidence_recall=recall, joint_evidence_recall=float(recall == 1) if recall is not None else None,
        article_recall=article_metrics.get('recall'), article_precision=article_metrics.get('precision'),
        mrr=article_metrics.get('mrr'), refused=has_refused, false_refusal=float(has_refused) if answerable else None,
        correct_refusal=float(has_refused and not has_failed) if not answerable else None,
        task_success=task_success, technical_failure=has_failed, status='error' if has_failed else ('recovered_warning' if errors else 'ok'),
        latency_seconds=round(latency, 5), llm_calls=usage.calls, input_tokens=usage.input_tokens if not usage.unknown_token_calls else None,
        output_tokens=usage.output_tokens if not usage.unknown_token_calls else None, total_tokens=usage.tokens if not usage.unknown_token_calls else None,
        token_count_missing_calls=usage.unknown_token_calls, retrieval_rounds=len(search_methods), retrieval_operations=retrieval_calls,
        judge_calls=judge_usage.calls, judge_tokens=judge_usage.tokens if not judge_usage.unknown_token_calls else None,
        judge_error=judge_error, pipeline_warnings=' | '.join(errors), retrieved_context=passage_text(docs),
        llm_answer=answer,
    )
