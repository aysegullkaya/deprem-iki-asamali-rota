"""Colab's export_en.json → segmentation_stage/results/<model>/ (test_metrics.json, test_cm.npy, history.json, roc_points.json)
Usage: python3 import_colab_results.py path/to/export_en.json
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'results')
E = json.load(open(sys.argv[1]))
for m, d in E.items():
    out = os.path.join(SRC, m); os.makedirs(out, exist_ok=True)
    json.dump(d['metrics'], open(f'{out}/test_metrics.json', 'w'), indent=1)
    np.save(f'{out}/test_cm.npy', np.array(d['cm'], dtype=np.int64))
    json.dump(d['hist'], open(f'{out}/history.json', 'w'), indent=1)
    json.dump(d['roc'], open(f'{out}/roc_points.json', 'w'))
    print(m, 'mIoU', round(d['metrics']['summary']['mIoU'], 4))
