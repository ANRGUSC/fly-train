"""Check the released experiment tensors against the lab's source records."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from replay import ROOT, check, read
from trial7_inputs import targets
from engine import prepared

assets=ROOT/'dng02_trial7_study/provenance'
g=prepared(assets/'graph.npz')
v=read(ROOT/'dng02_trial8/preregistration.v2.json')
for path,key in [(ROOT/'data/flywire783/fly_neurons_real.csv.gz','data/flywire783/fly_neurons_real.csv.gz'),
                 (ROOT.parent/'data/namiki_2022/fig4D_dataset.hdf5','data/namiki_2022/fig4D_dataset.hdf5')]:
    check(path,v['data'][key])
n=pd.read_csv(ROOT/'data/flywire783/fly_neurons_real.csv.gz')
m=pd.read_csv(ROOT.parent/'data/provenance/flyvis_to_flywire.csv.gz')
assert n.root_id.is_unique and m.tensor_index.is_unique and len(m)==11822
np.testing.assert_array_equal(g['root'],n.root_id)
np.testing.assert_array_equal(g['entry'],m.tensor_index)
np.testing.assert_array_equal(g['root'][g['entry']],m.root_id)
np.testing.assert_array_equal(n.primary_type.iloc[g['entry']],m.primary_type)
np.testing.assert_array_equal(n.side.iloc[g['entry']],m.side)
np.testing.assert_array_equal(np.flatnonzero(n.primary_type.fillna('').str.startswith('DNg02')),g['dn'])
np.testing.assert_array_equal(n.side.iloc[g['dn']].values=='left',g['left'])
with np.load(assets/'vision.npz') as vis:
    np.testing.assert_array_equal(vis['src'],m.flyvis_source_index)
    np.testing.assert_array_equal(vis['eye'],m.side=='right')
for arm in ['secondary','primary']:
    y=targets(ROOT.parent/'data/namiki_2022/fig4D_dataset.hdf5',include_yaw=arm=='primary')
    with np.load(assets/(arm+'.npz')) as z:
        assert z.files==list(y)
        for name in y: np.testing.assert_array_equal(z[name],y[name])
print('Verified signed graph, 11,822 entry joins, 25 DNg02 assignments and both target exports')

channels=read(ROOT/'dng02_trial8_expanded/channels.json')
assert m.primary_type.str.fullmatch('T[45][abcd]').all()
np.testing.assert_array_equal(channels,['abcd'.index(x[-1])+1 for x in m.primary_type])
print('Verified all v4 T4/T5 channel assignments')
