"""Paired significance test for two per-image segmentation result CSV files."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats


def load_metric(path, metric):
    values = {}
    with Path(path).open(newline='', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        required = {'image_id', metric}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        for row in reader:
            image_id = row['image_id']
            if image_id in values:
                raise ValueError(f"Duplicate image_id '{image_id}' in {path}")
            values[image_id] = float(row[metric])
    if not values:
        raise ValueError(f'{path} contains no metric rows')
    return values


def align_scores(baseline, candidate):
    baseline_ids = set(baseline)
    candidate_ids = set(candidate)
    if baseline_ids != candidate_ids:
        missing_candidate = sorted(baseline_ids - candidate_ids)
        missing_baseline = sorted(candidate_ids - baseline_ids)
        raise ValueError(
            'The CSV files must contain the same image IDs. '
            f'Missing from candidate: {missing_candidate[:3]}; '
            f'missing from baseline: {missing_baseline[:3]}'
        )
    image_ids = sorted(baseline_ids)
    return (
        image_ids,
        np.asarray([baseline[item] for item in image_ids], dtype=np.float64),
        np.asarray([candidate[item] for item in image_ids], dtype=np.float64),
    )


def confidence_interval(differences, confidence=0.95):
    if len(differences) < 2:
        return np.nan, np.nan
    standard_error = stats.sem(differences)
    if standard_error == 0:
        mean = float(np.mean(differences))
        return mean, mean
    return stats.t.interval(
        confidence,
        df=len(differences) - 1,
        loc=np.mean(differences),
        scale=standard_error,
    )


def paired_test(baseline, candidate, test='ttest', alternative='two-sided'):
    differences = candidate - baseline
    if test == 'ttest':
        result = stats.ttest_rel(candidate, baseline, alternative=alternative)
    elif test == 'wilcoxon':
        if np.allclose(differences, 0):
            return 0.0, 1.0, differences
        result = stats.wilcoxon(
            candidate, baseline, alternative=alternative, zero_method='pratt'
        )
    else:
        raise ValueError(f'Unsupported test: {test}')
    return float(result.statistic), float(result.pvalue), differences


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            'Compare a candidate model with a baseline on the same test images.'
        )
    )
    parser.add_argument('--baseline', required=True, help='Baseline metrics CSV')
    parser.add_argument('--candidate', required=True, help='Candidate metrics CSV')
    parser.add_argument('--metric', default='dice', help='CSV metric column')
    parser.add_argument(
        '--test', choices=('ttest', 'wilcoxon'), default='ttest'
    )
    parser.add_argument(
        '--alternative',
        choices=('greater', 'two-sided', 'less'),
        default='two-sided',
        help=(
            "Defaults to the notebook's two-sided paired test. "
            "Use 'greater' only for a pre-specified directional hypothesis."
        ),
    )
    parser.add_argument('--alpha', type=float, default=0.05)
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 < args.alpha < 1:
        raise ValueError('--alpha must be between 0 and 1')

    baseline_by_id = load_metric(args.baseline, args.metric)
    candidate_by_id = load_metric(args.candidate, args.metric)
    _, baseline, candidate = align_scores(baseline_by_id, candidate_by_id)
    statistic, p_value, differences = paired_test(
        baseline, candidate, test=args.test, alternative=args.alternative
    )
    ci_low, ci_high = confidence_interval(differences)
    improvement = float(np.mean(differences))

    print(f'Samples: {len(baseline)}')
    print(f'Baseline mean {args.metric}: {np.mean(baseline):.6f}')
    print(f'Candidate mean {args.metric}: {np.mean(candidate):.6f}')
    print(f'Mean paired improvement: {improvement:+.6f}')
    print(f'95% CI for mean improvement: [{ci_low:+.6f}, {ci_high:+.6f}]')
    print(f'{args.test} statistic: {statistic:.6f}')
    print(f'p-value ({args.alternative}): {p_value:.6g}')

    if p_value < args.alpha:
        print(f'Conclusion: statistically significant at alpha={args.alpha}.')
        if improvement > 0:
            print('Direction: candidate has a significantly higher mean score.')
        elif improvement < 0:
            print('Direction: baseline has a significantly higher mean score.')
        else:
            print('Direction: the paired mean scores are equal.')
    else:
        print(
            'Conclusion: there is no statistically significant difference '
            f'at alpha={args.alpha}.'
        )


if __name__ == '__main__':
    main()
