import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data import balanced_indices, prepare_benchmark, save_benchmark, read_benchmark
from src.experiment import CORE, EXTENDED, run_condition, evidence_recall
from src.generation import LLM, Usage, ModelError, is_refusal
from src.retrieval import reciprocal_rank_fusion, merge_documents
from src.reporting import write_reports, paired_statistics


DOCS = [dict(id=str(i), title=f'Title{i}', text=f'Entity {i} is American.', start=0) for i in range(12)]
QUESTION = dict(question_id='q1', dataset='test', question_type='multi_hop', answerable=True,
                question='Do both entities have the same nationality?', answers=['yes'],
                gold_difficulty='hard', facts=[('Title0', DOCS[0]['text']), ('Title4', DOCS[4]['text'])])


class FakeClassifier:
    def __init__(self, label):
        self.label = label
    def predict(self, questions):
        return [self.label] * len(questions)
    def predict_proba(self, questions):
        return np.array([[.7, .2, .1]] * len(questions))


class FakeRetriever:
    def __init__(self):
        self.calls = []
    def search(self, query, method, k):
        self.calls.append((query, method, k))
        return DOCS if len(self.calls) == 1 else [DOCS[4], DOCS[5], DOCS[0]] + DOCS[6:]


class FakeLLM:
    def __init__(self, answers=None, check=True, judge_error=False):
        self.answers = list(answers or ['yes'] * 10)
        self.check = check
        self.judge_error = judge_error
        self.roles = []
    def call(self, role, prompt, usage):
        self.roles.append(role)
        usage.calls += 1
        usage.input_tokens += 20
        usage.output_tokens += 5
        if role == 'answer':
            answer = self.answers.pop(0)
            if answer is None:
                raise ModelError('mock error')
            return {'answer': answer, 'abstain': is_refusal(answer)}
        if role == 'check':
            return {'supported': self.check, 'missing_query': 'Entity 4 nationality' if not self.check else ''}
        if role == 'rewrite':
            return {'query': 'Entity 4 nationality'}
        if role == 'judge':
            if self.judge_error:
                raise ModelError('mock judge error')
            return {'supported': 1, 'total': 1}
        raise AssertionError(role)


class FakeDataset(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            return [x[key] for x in self]
        return super().__getitem__(key)


class PipelineTests(unittest.TestCase):
    def test_direct_and_forced_rag(self):
        r = FakeRetriever()
        row = run_condition(QUESTION, 'adaptive', FakeClassifier('easy'), r, FakeLLM(), FakeLLM())
        self.assertFalse(row['rag_used'])
        self.assertTrue(row['direct_used'])
        self.assertEqual(row['exact_match'], 1)
        self.assertIsNone(row['faithfulness'])
        self.assertEqual(row['final_evidence_recall'], 0)
        self.assertEqual(row['llm_calls'], 1)
        self.assertFalse(r.calls)
        row = run_condition(QUESTION, 'adaptive_rag_only', FakeClassifier('easy'), r, FakeLLM(), FakeLLM())
        self.assertTrue(row['rag_used'])
        self.assertEqual(row['initial_k'], 2)
        self.assertEqual(row['initial_algorithm'], 'dense')

    def test_refusal_falls_back_to_retrieval(self):
        row = run_condition(QUESTION, 'adaptive', FakeClassifier('easy'), FakeRetriever(),
                            FakeLLM(["I don't know", 'yes']), FakeLLM())
        self.assertTrue(row['direct_attempted'])
        self.assertFalse(row['direct_used'])
        self.assertTrue(row['rag_used'])
        self.assertEqual(row['llm_answer'], 'yes')
        self.assertEqual(row['llm_calls'], 3)

    def test_adaptive_retry_changes_algorithm_k_and_query(self):
        r = FakeRetriever()
        row = run_condition(QUESTION, 'adaptive', FakeClassifier('medium'), r,
                            FakeLLM(check=False), FakeLLM())
        self.assertEqual(row['initial_algorithm'], 'dense')
        self.assertEqual(row['final_algorithm'], 'hybrid')
        self.assertEqual(row['initial_k'], 3)
        self.assertEqual(row['final_k'], 5)
        self.assertEqual(row['final_evidence_recall'], 1)
        self.assertEqual(r.calls[1], ('Entity 4 nationality', 'hybrid', 5))
        self.assertEqual(row['llm_answer'], 'yes')
        self.assertEqual(row['retrieval_operations'], 3)

    def test_all_conditions_and_gold_isolation(self):
        with patch('src.experiment.get_initial_k', wraps=__import__('src.experiment', fromlist=['get_initial_k']).get_initial_k):
            for method in CORE + EXTENDED:
                row = run_condition(QUESTION, method, FakeClassifier('hard'), FakeRetriever(), FakeLLM(), FakeLLM())
                self.assertEqual(row['llm_answer'], 'yes', method)
                self.assertFalse(row['technical_failure'])
        q = dict(QUESTION, answers=['secret_gold'], facts=[('secret_title', 'secret_fact')])
        class Guard(FakeLLM):
            def call(self, role, prompt, usage):
                self_outer.assertNotIn('secret_gold', prompt)
                self_outer.assertNotIn('secret_fact', prompt)
                return super().call(role, prompt, usage)
        self_outer = self
        run_condition(q, 'adaptive', FakeClassifier('hard'), FakeRetriever(), Guard(), Guard())

    def test_errors_not_refusals(self):
        q = dict(QUESTION, answerable=False)
        row = run_condition(q, 'naive', FakeClassifier('hard'), FakeRetriever(), FakeLLM([None]), FakeLLM())
        self.assertTrue(row['technical_failure'])
        self.assertFalse(row['refused'])
        self.assertEqual(row['correct_refusal'], 0)
        self.assertIsNone(row['exact_match'])
        self.assertIsNone(row['faithfulness'])
        row = run_condition(q, 'direct_llm', FakeClassifier('hard'), FakeRetriever(), FakeLLM(["I don't know."]), FakeLLM())
        self.assertEqual(row['correct_refusal'], 1)
        self.assertEqual(row['task_success'], 1)
        row = run_condition(q, 'direct_llm', FakeClassifier('hard'), FakeRetriever(), FakeLLM(), FakeLLM())
        self.assertEqual(row['reference_exact_match'], 1)
        self.assertEqual(row['task_success'], 0)

    def test_judge_failure_is_missing(self):
        row = run_condition(QUESTION, 'naive', FakeClassifier('hard'), FakeRetriever(), FakeLLM(), FakeLLM(judge_error=True))
        self.assertEqual(row['exact_match'], 1)
        self.assertIsNone(row['faithfulness'])
        self.assertFalse(row['technical_failure'])
        self.assertTrue(row['judge_error'])

    def test_evidence_matching_and_rrf(self):
        self.assertEqual(evidence_recall(DOCS[:3], QUESTION['facts']), .5)
        self.assertEqual(evidence_recall(DOCS[:5], QUESTION['facts']), 1)
        self.assertEqual(reciprocal_rank_fusion([['0', '1'], ['1', '2']])[0], '1')
        self.assertEqual(len(merge_documents(DOCS[:3], DOCS[2:], 5)), 5)
        split = [dict(title='T', text='The first half', start=0), dict(title='T', text='half is here.', start=10)]
        self.assertEqual(evidence_recall(split, [('T', 'The first half is here.')]), 1)

    def test_structured_api_retry(self):
        llm = LLM('qwen3:4b')
        def response(obj):
            r = Mock()
            r.json.return_value = {'message': {'content': json.dumps(obj)}, 'prompt_eval_count': 11, 'eval_count': 4}
            return r
        llm.session.post = Mock(side_effect=[response({'supported': 2, 'total': 1}), response({'supported': 1, 'total': 1})])
        usage = Usage()
        self.assertEqual(llm.call('judge', 'test', usage), {'supported': 1, 'total': 1})
        self.assertEqual(usage.calls, 2)
        self.assertEqual(usage.tokens, 30)
        self.assertFalse(llm.session.post.call_args.kwargs['json']['think'])

    def test_reports(self):
        rows = [run_condition(dict(QUESTION, question_id=f'q{i}'), method, FakeClassifier('easy'),
                              FakeRetriever(), FakeLLM(), FakeLLM()) for i in range(2) for method in CORE]
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            df = pd.DataFrame(rows)
            write_reports(df, folder)
            paired_statistics(df, folder)
            summary = pd.read_csv(folder / 'summary_metrics.csv')
            self.assertEqual(len(summary), len(CORE))
            self.assertTrue(pd.isna(summary.loc[summary.method == 'direct_llm', 'faithfulness'].iloc[0]))
            study = pd.read_csv(folder / 'routing_study.csv')
            subset = study[study.group == 'adaptive_selected_direct']
            self.assertTrue((subset.questions == 2).all())
            self.assertTrue((folder / 'paired_statistics.csv').exists())
            self.assertEqual(list(rows[0])[-1], 'llm_answer')

    def test_dataset_and_balancing(self):
        train = FakeDataset([{'level': lab} for lab in ('easy','medium','hard') for _ in range(5)])
        a = balanced_indices(train, 6)
        b = balanced_indices(train, 6, exclude=a)
        self.assertFalse(set(a) & set(b))
        self.assertEqual([sum(train[i]['level'] == lab for i in a) for lab in ('easy','medium','hard')], [2,2,2])
        squad = FakeDataset([dict(id=str(i), title=f'Squad{i}', context=f'Answer{i} is a fact.',
                                  question=f'Squad question {i}?', answers={'text': [f'Answer{i}'], 'answer_start': [0]}) for i in range(12)])
        hotpot = FakeDataset([dict(id=str(i), level='hard', question=f'Hotpot question {i}?', answer='yes',
                                   context={'title': [f'H{i}A', f'H{i}B'], 'sentences': [['A fact.'], ['B fact.']]},
                                   supporting_facts={'title': [f'H{i}A', f'H{i}B'], 'sent_id': [0,0]}) for i in range(12)])
        qs, corpus = prepare_benchmark(hotpot, squad, 3, 4)
        self.assertEqual(len(qs), 10)
        self.assertEqual(sum(q['answerable'] for q in qs), 6)
        for q in qs:
            if q['answerable']:
                self.assertTrue(all(s in corpus[t] for t,s in q['facts']))
            else:
                self.assertTrue(all(t not in corpus for t,s in q['facts']))
        with tempfile.TemporaryDirectory() as td:
            save_benchmark(td, qs, corpus)
            loaded, c = read_benchmark(td)
            self.assertEqual(c, corpus)
            self.assertEqual([q['answerable'] for q in loaded], [q['answerable'] for q in qs])


if __name__ == '__main__':
    unittest.main()
