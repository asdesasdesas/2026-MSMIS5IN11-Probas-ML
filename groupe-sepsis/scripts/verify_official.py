import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sepsis_ews.utility import UtilityContext, compute_prediction_utility


def main():
    p=argparse.ArgumentParser(); p.add_argument('official', type=Path); a=p.parse_args()
    spec=importlib.util.spec_from_file_location('official_evaluation', a.official)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    rng=np.random.default_rng(42)
    all_y=[]; all_p=[]; all_ids=[]; official_total=0.; official_zero=0.; official_best=0.
    for i in range(500):
        n=int(rng.integers(1,100)); y=np.zeros(n,int)
        if i%2: y[int(rng.integers(n)):]=1
        pred=rng.integers(0,2,n); opt=np.zeros(n,int)
        if y.any():
            onset=int(np.argmax(y))+6; opt[max(0,onset-12):onset+4]=1
        u=mod.compute_prediction_utility(y,pred)
        np.testing.assert_allclose(compute_prediction_utility(y,pred),u,atol=1e-10)
        official_total+=u; official_zero+=mod.compute_prediction_utility(y,np.zeros(n,int)); official_best+=mod.compute_prediction_utility(y,opt)
        all_y.extend(y); all_p.extend(pred); all_ids.extend([str(i)]*n)
    ctx=UtilityContext.build(all_ids,all_y)
    np.testing.assert_allclose(ctx.raw_utility(all_p),official_total,atol=1e-9)
    np.testing.assert_allclose(ctx.normalized_utility(all_p),(official_total-official_zero)/(official_best-official_zero),atol=1e-10)
    print('500 séjours : comparaison officielle réussie (utilité brute et normalisée).')
    print('SHA256 référence :',hashlib.sha256(a.official.read_bytes()).hexdigest())
if __name__=='__main__': main()