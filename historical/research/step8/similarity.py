"""Compare Step 2 hashes with all eight right-angle rotations and reflections."""
import numpy as np
from PIL import Image
from scipy.fft import dctn


def orientations(path):
    with Image.open(path) as im:
        gray = np.asarray(im.convert('L').resize((32,32), Image.Resampling.LANCZOS),float)
    hashes = []
    for view in (gray,gray[:,::-1]):
        for turn in range(4):
            coeff = dctn(np.rot90(view,turn),norm='ortho')[:8,:8].flatten()
            bits = coeff > np.median(coeff[1:])
            bits[0] = False
            hashes.append(int.from_bytes(np.packbits(bits).tobytes(),'big'))
    return hashes


if __name__ == '__main__':
    import json
    import itertools
    from pathlib import Path
    out = Path(__file__).parent
    data = json.loads((out/'initial_positive_only/assignments.json').read_bytes())
    locked = json.loads((out.parent/'step7/evaluation_lock/manifest_v2.json').read_bytes())
    data['lock'] = [r for r in locked['items'] if r['cohort']=='Islam']
    targets = [(k,r,orientations(Path(locked['source_roots']['local_dataset'])/r['path']))
               for k,v in data.items() if not k.startswith('train') for r in v]
    for (k,r,h),(l,s,j) in itertools.combinations(targets,2):
        if k==l=='lock' or r['group']==s['group']:
            continue
        dist = min((x^j[0]).bit_count() for x in h)
        if dist<=12:
            print(k,Path(r['path']).name[:9],l,Path(s['path']).name[:9],dist)
