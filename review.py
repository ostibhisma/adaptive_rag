import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score


def main():
    parser = argparse.ArgumentParser(description='After manual review, calculate judge/human agreement from the review CSV.')
    parser.add_argument('csv', type=Path, help='Completed human_review.csv')
    args = parser.parse_args()
    results = pd.read_csv(args.csv)
    columns = ['human_supported_claims', 'human_total_claims', 'supported_claims', 'total_claims']
    for column in columns:
        results[column] = pd.to_numeric(results[column], errors='coerce')
    human = results.dropna(subset=columns[:2]).copy()
    human = human[(human.human_total_claims > 0) & (human.human_supported_claims >= 0) &
                  (human.human_supported_claims <= human.human_total_claims)]
    valid = human.dropna(subset=columns[2:]).copy()
    valid = valid[(valid.total_claims > 0) & (valid.supported_claims >= 0) & (valid.supported_claims <= valid.total_claims)]
    if not len(valid):
        raise ValueError('No valid paired human and judge scores. Fill human_supported_claims and human_total_claims first.')
    human_scores = valid.human_supported_claims / valid.human_total_claims
    judge_scores = valid.supported_claims / valid.total_claims
    kappa = cohen_kappa_score(human_scores.eq(1), judge_scores.eq(1)) if len(set(human_scores.eq(1)) | set(judge_scores.eq(1))) > 1 else None
    summary = pd.DataFrame([dict(human_reviewed=len(human), valid_pairs=len(valid),
                                 binary_agreement=(human_scores.eq(1) == judge_scores.eq(1)).mean(),
                                 cohen_kappa_fully_supported=kappa,
                                 human_mean_faithfulness=(human.human_supported_claims / human.human_total_claims).mean(),
                                 judge_mean_on_pairs=judge_scores.mean(), mean_absolute_difference=(human_scores-judge_scores).abs().mean())])
    target = args.csv.with_name('human_agreement.csv')
    summary.to_csv(target, index=False)
    print(summary.to_string(index=False), '\nSaved:', target)
    print('Kappa is on the binary fully-supported decision. If below 0.7 or undefined, treat judge results cautiously.')


if __name__ == '__main__':
    main()
