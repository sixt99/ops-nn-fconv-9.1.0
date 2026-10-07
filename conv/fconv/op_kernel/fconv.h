#ifndef __FCONV_H__
#define __FCONV_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fconv_tiling_data.h"
#include "fconv_tiling_key.h"

namespace NsFconv {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Fconv {
public:
    __aicore__ inline Fconv() {}

    // __aicore__ inline void Init(/* params */);
    // __aicore__ inline void Process(/* params */);

private:
    // __aicore__ inline void CopyIn(/* params */);
    // __aicore__ inline void CopyOut(/* params */);
    // __aicore__ inline void Compute(/* params */);

private:
    // TPipe pipe;
    // TQue<QuePosition::VECIN, BUFFER_NUM> XXX;
    // TQue<QuePosition::VECOUT, BUFFER_NUM> YYY;
};

} // namespace NsFconv

#endif // __FCONV_H__