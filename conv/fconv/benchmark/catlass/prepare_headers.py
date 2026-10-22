#!/usr/bin/env python3
"""Add an optional-bias path in build-local copies, without editing CATLASS."""
import argparse
from pathlib import Path


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unsupported CATLASS revision: expected one occurrence of {old!r}")
    return text.replace(old, new, 1)


def prepare(source, destination):
    block_path = Path('catlass/conv/block/block_conv3d_pingpong_bias.hpp')
    kernel_path = Path('catlass/conv/kernel/conv3d_bias.hpp')
    block = (source / block_path).read_text()
    block = replace_once(block, 'uint32_t l1BufAddrStart = 0)',
                         'uint32_t l1BufAddrStart = 0, bool useBias = true)')
    block = replace_once(block, ': conv3dParams(conv3dParams_)',
                         ': conv3dParams(conv3dParams_), useBias_(useBias)')
    block = replace_once(block, '    Conv3dParams conv3dParams;',
                         '    Conv3dParams conv3dParams;\n    bool useBias_;')
    start = block.index('                uint32_t biasGmOffset =')
    end = block.index('                if constexpr (!ENABLE_UNIT_FLAG)', start)
    block = (block[:start] + '                if (useBias_) {\n' +
             block[start:end] + '                }\n\n' + block[end:])
    block = replace_once(block, 'if (iterParams.kIter == 0) {',
                         'if (iterParams.kIter == 0 && useBias_) {')
    block = replace_once(block,
                         '                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0A_STAGES + L0B_STAGES);',
                         '                if (useBias_) AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0A_STAGES + L0B_STAGES);')
    block = replace_once(block,
                         'tileParams.l0CurrentM, tileParams.l0CurrentN, currentKL0, false, unitFlag);',
                         'tileParams.l0CurrentM, tileParams.l0CurrentN, currentKL0, iterParams.kIter == 0, unitFlag);')
    kernel = (source / kernel_path).read_text()
    kernel = replace_once(kernel, 'BlockConv blockConv(resource, params.problemShape);',
                          'BlockConv blockConv(resource, params.problemShape, 0, params.ptrBias != nullptr);')
    kernel = replace_once(kernel, 'biasGm.SetGlobalBuffer((__gm__ ElementBias*)params.ptrBias);',
                          'if (params.ptrBias) biasGm.SetGlobalBuffer((__gm__ ElementBias*)params.ptrBias);')
    for path, text in ((block_path, block), (kernel_path, kernel)):
        output = destination / path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('include', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prepare(args.include, args.output)
