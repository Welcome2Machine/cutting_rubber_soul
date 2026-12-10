"""Replay one frozen 1207 native-frame tracker with a first-order near-contact patch.

Use one process per specimen: the frozen image engine binds its specimen at import.
The historical engine and the raw camera frames are local inputs.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

BASE_KERNEL_SHA256 = '38b0cda9e7e040f8ace9b139bfb2baaff47ef95389a3f8a6b62dec0ffc3b7bf0'


def registration(engine, near, output):
    """Compile the frozen kernels with one conditional model for fixed reference IDs."""
    src = (engine/'rapid_dic.cu').read_bytes()
    if hashlib.sha256(src).hexdigest() != BASE_KERNEL_SHA256:
        raise ValueError('Translation-kernel SHA differs from the verified 1207 engine')
    prefix, kernels = src.decode().split('extern "C" __global__ void locate(',1)
    near = np.asarray(near)
    if near.dtype != bool or near.ndim != 1 or not near.any():
        raise ValueError('Need the fixed original-ID near mask, in engine order')
    mask = ','.join(map(str,near.astype(int)))
    header = (f'constexpr int near_cohort_length={len(near)};\n'
              f'__constant__ unsigned char near_cohort[]={{ {mask} }};\n')
    model = Path(__file__).with_name('near_affine_dic.cuh').read_text(encoding='utf-8')
    source = prefix + header + model + '\nextern "C" __global__ void locate(' + kernels.replace('checked(','near_checked(')
    output.mkdir(parents=True,exist_ok=True)
    (output/'rapid_dic.cu').write_text(source,encoding='utf-8')
    loader=output/'compile_affine.py'
    shutil.copyfile(engine/'cuda_match.py',loader)
    spec=importlib.util.spec_from_file_location('softcut_affine_kernel',loader)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Registration


def replay(engine, trial, output):
    engine,output=Path(engine).resolve(),Path(output).resolve()
    if (output.exists() and any(output.iterdir())) or output==engine or engine in output.parents:
        raise ValueError('Choose a new independent output directory outside the frozen engine')
    manifest=json.loads((engine/'input_manifest.json').read_text(encoding='utf-8'))
    if trial not in manifest:
        raise ValueError('Unknown trial for this frozen batch')
    sys.path.insert(0,str(engine))
    import rapid_tracks
    if Path(rapid_tracks.__file__).parent.resolve()!=engine or rapid_tracks.BATCH.resolve()!=engine:
        raise ValueError('The active native engine belongs to another batch')
    case=engine/'cases'/trial
    with np.load(case/'material_tracks.npz') as z:
        near=z['inside_contact_roi_at_contact'].astype(bool)
        ids=z['point_id']
    before=rapid_tracks.Registration
    try:
        rapid_tracks.Registration=registration(engine,near,output)
        film=rapid_tracks.Film(trial)
        np.testing.assert_array_equal(film.s.ids[film.s.cohort],ids)
        film.out=output
        film.run()
    finally:
        rapid_tracks.Registration=before


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine',required=True,type=Path)
    parser.add_argument('--trial',required=True)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args(argv)
    if __name__=='__main__':
        replay(args.engine,args.trial,args.out)
        return 0
    # The project CLI already imported its own 'src' package. The frozen
    # 1207 engine must bind its snapshot of that package in a fresh process.
    return subprocess.run([sys.executable,str(Path(__file__).resolve()),'--engine',str(args.engine),
                           '--trial',args.trial,'--out',str(args.out)],check=False).returncode


if __name__=='__main__':
    main()
