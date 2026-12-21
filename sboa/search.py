from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / 'models'))
import numpy as np

from prepare_dirnet_data import RAW_HI, read_batteries, decompose
from train_dirnet_soh import fit, tensors, predict, metrics, digest, write_json, write_csv
from sboa import hunting, escaping

BATTERIES = ('CS2_35', 'CS2_36', 'CS2_37', 'CS2_38')

SPACE = {
    'lookback': [4, 6, 8, 12, 16, 24, 32, 48],
    'width': [8, 16, 24, 32],
    'depth': [1, 2, 3],
    'kan_hidden': [8, 16],
    'batch_size': [64, 128, 256],
    'alpha': [0.08, 0.85],
    'dropout': [0.0, 0.20],
    'lr': [0.0001, 0.005],
    'weight_decay': [0.000001, 0.01],
}
DISCRETE = list(SPACE)[:5]
POPULATION, UPDATES, SHORTLIST = 10, 4, 3

SEEDS = (17, 29, 43)


def decode(position, base):
    cfg = dict(base)
    for i, (key, values) in enumerate(SPACE.items()):
        x = float(np.clip(position[i], 0, 1))
        if key in DISCRETE:
            cfg[key] = values[min(int(x * len(values)), len(values)-1)]
        elif key in ('lr', 'weight_decay'):
            cfg[key] = float(10 ** (np.log10(values[0]) + x*np.log10(values[1]/values[0])))
        else:
            cfg[key] = float(values[0] + x*(values[1]-values[0]))
    return cfg


def encode(cfg):
    result = []
    for key, values in SPACE.items():
        if key in DISCRETE:
            result.append((values.index(cfg[key])+0.5)/len(values))
        elif key in ('lr', 'weight_decay'):
            result.append(np.log10(cfg[key]/values[0])/np.log10(values[1]/values[0]))
        else:
            result.append((cfg[key]-values[0])/(values[1]-values[0]))
    return np.array(result)
