# SPDX-License-Identifier: Apache-2.0
"""Export the experimental two-CTA Edge NVFP4 FC1 module."""

import argparse
import ast
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

PREFIX = 'nvfp4_moe_sm110_fc1_swiglu_n128_occ2'


def replace_once(source, pattern, replacement):
    source, count = re.subn(pattern, replacement, source)
    if count != 1:
        raise ValueError(f'Expected one FC1 site for {pattern!r}, got {count}')
    return source


def specialize(package):
    paths = list(package.rglob('*.py'))
    matches = [(path, node.name) for path in paths
               for node in ast.parse(path.read_text()).body
               if isinstance(node, ast.ClassDef)
               and 'BlockScaledContiguousGatherGroupedGemmActFusion' in node.name]
    if len(matches) != 1:
        raise ValueError(f'Expected one upstream FC1 gather class, got {len(matches)}')
    path, old_class = matches[0]
    source = path.read_text()
    changes = [
        (r'self\.occupancy\s*=\s*1\b', 'self.occupancy = 2'),
        # Four K=256 stages need at least 144 KiB. Keep MMA order with K=128.
        (r'\bmma_inst_tile_k\s*=\s*4\b', 'mma_inst_tile_k = 2'),
        (r'\bmin_blocks_per_mp\s*=\s*1\b', 'min_blocks_per_mp=2'),
        # One accumulator stage and both scales must fit in half of TMEM.
        (r'(?m)^([ \t]*)num_acc_stage\s*=[^\n]+', r'\g<1>num_acc_stage = 1'),
        (r'self\.num_tmem_alloc_cols\s*=\s*512\b', 'self.num_tmem_alloc_cols = 256'),
        (r'(?m)^([ \t]*)(return num_acc_stage, num_ab_stage,)',
         r'\g<1>num_ab_stage = _apxinf_occ2_stages(num_ab_stage)\n\g<1>\2'),
        (r'\bsmem\s*=\s*self\.shared_storage\.size_in_bytes\(\)',
         'smem=_apxinf_occ2_smem(self.shared_storage.size_in_bytes())'),
    ]
    for pattern, replacement in changes:
        source = replace_once(source, pattern, replacement)
    source += '''\n\ndef _apxinf_occ2_stages(stages):
    if stages < 4:
        raise ValueError(f'FC1 two-CTA budget only fits {stages} AB stages')
    return min(stages, 5)

def _apxinf_occ2_smem(size):
    if not 0 < size <= 113 * 1024:
        raise ValueError(f'FC1 shared storage exceeds two-CTA budget: {size}')
    return size
'''
    path.write_text(source)
    # Distinguish the device kernel, not just its host wrapper, in Nsight.
    for path in paths:
        source = path.read_text()
        updated = re.sub(rf'\b{old_class}\b', old_class + 'Occ2', source)
        if updated != source:
            path.write_text(updated)


def audit(obj):
    cuobjdump = os.environ.get('CUOBJDUMP', 'cuobjdump')
    usage = subprocess.check_output([cuobjdump, '--dump-resource-usage', obj], text=True)
    sass = subprocess.check_output([cuobjdump, '--dump-sass', obj], text=True)
    resources = re.findall(r'REG:\s*(\d+)\s+STACK:\s*(\d+)\s+SHARED:\s*(\d+)\s+LOCAL:\s*(\d+)', usage)
    if 'Occ2' not in usage or not resources or not sass.strip():
        raise ValueError(f'No auditable occ2 kernel in {obj}')
    # 384 threads x 80 regs x 2 blocks fits the 65536-register SM file.
    # At 81 regs, register allocation rounds up to 88 per thread.
    if (any(int(regs) > 80 or int(stack) or int(shared) or int(local)
            for regs, stack, shared, local in resources)
            or re.search(r'\b(?:LDL|STL)(?:\.|\s)', sass)):
        raise ValueError(f'FC1 occupancy or spill gate failed:\n{usage}')
    print(usage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kernel_root', type=Path, help='upstream TensorRT-Edge-LLM kernelSrcs directory')
    parser.add_argument('output', type=Path, help='destination for the audited AOT header and archive')
    args = parser.parse_args()
    root = args.kernel_root.resolve()
    output = args.output.resolve()
    pkg = 'nvfp4_moe_cutedsl'
    with tempfile.TemporaryDirectory() as directory:
        stage = Path(directory)
        shutil.copytree(root / pkg, stage / pkg, ignore=shutil.ignore_patterns('__pycache__'))
        specialize(stage / pkg)
        exported = stage / 'export'
        exported.mkdir()
        env = dict(os.environ, CUTE_DSL_ARCH='sm_110a', CUDA_MODULE_LOADING='LAZY')
        env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(stage), str(root), env.get('PYTHONPATH'))))
        subprocess.run([
            sys.executable, str(stage / pkg / 'export_fc1_kernel.py'),
            '--activation', 'swiglu', '--mma_tiler_n', '128',
            '--dummy-tokens', '128', '--dummy-experts', '256', '--dummy-top-k', '8',
            '--dummy-hidden-size', '2048', '--dummy-intermediate-size', '512',
            '--output_dir', str(exported), '--file_name', PREFIX,
            '--function_prefix', PREFIX, '--export_only',
        ], env=env, cwd=stage, check=True)
        obj = exported / f'{PREFIX}.o'
        audit(obj)
        archive = exported / 'libapxinf_edge_nvfp4_moe_prefill_fc1.a'
        subprocess.run(['ar', 'rcs', archive, obj], check=True)
        output.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exported / f'{PREFIX}.h', output)
        shutil.copy2(archive, output)


if __name__ == '__main__':
    main()
