"""Summarize held-out samples by product, method and direction."""
from collections import Counter
import csv
import os
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get('ENDCAP_AUDIT_OUTPUT', 'outputs/issue7-endcap-repro'))
HOLDOUT = ('S0002', 'S0003')
STATES = ('correct', 'mismatch', 'predicted_occlusion', 'out_of_frame', 'undetermined')


def summarize(rows):
    counts = Counter(r['status'] for r in rows)
    errors = [float(r['error_px']) for r in rows
              if r['status'] in ('correct', 'mismatch')]
    iou = [float(r['ellipse_iou']) for r in rows if r['ellipse_iou']]
    judged = counts['correct'] + counts['mismatch']
    return [len(rows), *(counts[state] for state in STATES),
            counts['correct'] / judged if judged else None,
            float(np.median(errors)) if errors else None,
            float(np.percentile(errors, 90)) if errors else None,
            len(iou), float(np.median(iou)) if iou else None]


def main():
    records = []
    for sample in HOLDOUT:
        rows = []
        for mode in ('depth', 'matches'):
            path = OUT / f'{mode}-{sample}.csv'
            if path.is_file():
                with path.open(newline='') as handle:
                    rows.extend(csv.DictReader(handle))
        for method in ('pairwise', 'automatic_match', 'cycle'):
            selected = [r for r in rows if r['method'] == method]
            if method == 'cycle' and selected:
                records.append([sample, 'cycle_hops', 'all', *summarize(selected)])
                # Keep the terminal failure for routes stopped before closure.
                last_hop = {}
                for row in selected:
                    route, hop = row['route'].split('/')
                    last_hop[route, row['landmark']] = (int(hop), row)
                records.append([sample, 'cycle_terminal', 'all', *summarize(
                    [row for _, row in last_hop.values()])])
                records.append([sample, 'cycle_closure', 'all', *summarize(
                    [row for hop, row in last_hop.values() if hop == 3])])
            elif selected:
                for forward in (True, False):
                    direction = [r for r in selected if
                                 (r['route'].split('-')[0] < r['route'].split('-')[1]) == forward]
                    records.append([sample, method, 'forward' if forward else 'reverse',
                                    *summarize(direction)])
    with (OUT / 'heldout-summary.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('sample', 'method', 'direction', 'evaluated', *STATES,
                         'precision_among_judged', 'median_px', 'p90_px',
                         'ellipse_iou_count', 'ellipse_iou_median'))
        writer.writerows(records)


if __name__ == '__main__':
    main()
