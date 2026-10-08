"""Compile the actual transpose helper against a host model of DMA/vnchwconv.

Checks FP32 bit preservation, tails, bounds, queue use, and multicore coverage.
This does not validate device compilation, asynchronous events, or performance.
Run: ASAN_OPTIONS=detect_leaks=0 python3 conv/fconv/tests/check_weight_transpose.py
"""
from pathlib import Path
import subprocess
import tempfile


kernel = Path(__file__).resolve().parents[1] / "op_kernel"
stub = r"""
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <vector>
using half=uint16_t;
#define __aicore__
constexpr int PIPE_ALL = 0;
namespace AscendC {
inline uint64_t workerId = 0, blocks = 1, subblocks = 1;
inline unsigned ubCapacity = 0;
inline uint64_t transposeCalls = 0;
inline std::vector<unsigned> writeCounts;
inline float* outputBase;
inline int64_t GetBlockIdx() { return workerId; }
inline int64_t GetBlockNum() { return blocks; }
inline int64_t GetSubBlockNum() { return subblocks; }
enum class TPosition { VECIN, VECOUT };
template<class T> struct LocalTensor {
    std::shared_ptr<std::vector<T>> storage;
    size_t offset = 0;
    size_t slot = 0;
    LocalTensor operator[](size_t i) const { return {storage, offset+i, slot}; }
    uint64_t GetPhyAddr() const {
        assert(offset < storage->size() && offset % 8 == 0);
        return reinterpret_cast<uint64_t>(storage->data()+offset);
    }
};
template<class T> struct GlobalTensor {
    T* data = nullptr;
    size_t size = 0;
    GlobalTensor operator[](size_t i) const {
        assert(i < size);
        return {data+i, size-i};
    }
};
template<TPosition P, unsigned Depth> struct TQue {
    std::shared_ptr<std::vector<float>> buffers[Depth];
    bool used[Depth]{};
    std::deque<LocalTensor<float>> queued;
    unsigned cursor=0;
    void Init(unsigned count, unsigned bytes) {
        assert(count == Depth);
        for (auto& b : buffers) b = std::make_shared<std::vector<float>>(bytes/4, -999.0f);
    }
    template<class T> LocalTensor<T> AllocTensor() {
        for (unsigned attempt=0; attempt<Depth; ++attempt) {
            unsigned i=cursor; cursor=(cursor+1)%Depth;
            if (used[i]) continue;
            used[i] = true;
            return {buffers[i], 0, i};
        }
        assert(false); return {};
    }
    template<class T> void EnQue(LocalTensor<T> t) { queued.push_back(t); }
    template<class T> LocalTensor<T> DeQue() {
        assert(!queued.empty()); auto t=queued.front(); queued.pop_front(); return t;
    }
    template<class T> void FreeTensor(LocalTensor<T> t) {
        assert(used[t.slot]); used[t.slot]=false;
    }
};
enum class HardEvent { MTE3_S };
inline bool pending = false;
template<HardEvent> void SetFlag(int) { assert(!pending); pending = true; }
template<HardEvent> void WaitFlag(int) { assert(pending); pending = false; }
struct TPipe {
    int FetchEventID(HardEvent) const { return 0; }
    unsigned total=0;
    template<class Q> void InitBuffer(Q& q, unsigned n, unsigned bytes) {
        total += n*bytes; assert(total <= ubCapacity); q.Init(n, bytes);
    }
};
struct DataCopyExtParams {
    uint16_t blockCount=0; uint32_t blockLen=0, srcStride=0, dstStride=0, rsv=0;
};
template<class T> struct DataCopyPadExtParams {
    bool isPad=false; uint8_t leftPadding=0, rightPadding=0; T paddingValue=0;
};
struct TransDataTo5HDParams {
    bool dstHighHalf=false, srcHighHalf=false;
    uint8_t repeatTimes=0; uint16_t dstRepStride=0, srcRepStride=0;
};
template<int> void PipeBarrier() {}
inline void Duplicate(LocalTensor<float> t, float value, uint32_t count) {
    assert(t.offset+count <= t.storage->size());
    for (unsigned i=0;i<count;++i) (*t.storage)[t.offset+i]=value;
}
inline void DataCopyPad(LocalTensor<float> dst, GlobalTensor<float> src,
                        DataCopyExtParams p, DataCopyPadExtParams<float> pad) {
    assert(p.blockLen%4==0 && p.srcStride%4==0);
    assert(pad.leftPadding==0 && pad.rightPadding<8 && pad.isPad);
    unsigned width=p.blockLen/4, pitch=(width+7)/8*8+p.dstStride*8;
    for (unsigned r=0;r<p.blockCount;++r) {
        size_t si=r*(width+p.srcStride/4), di=dst.offset+r*pitch;
        assert(si+width<=src.size && di+pitch<=dst.storage->size());
        std::memcpy(dst.storage->data()+di,src.data+si,p.blockLen);
        for (unsigned c=width;c<width+pad.rightPadding;++c)
            (*dst.storage)[di+c]=pad.paddingValue;
    }
}
inline void DataCopyPad(GlobalTensor<float> dst, LocalTensor<float> src, DataCopyExtParams p) {
    assert(p.blockLen%4==0 && p.dstStride%4==0);
    unsigned width=p.blockLen/4, pitch=(width+7)/8*8+p.srcStride*8;
    for (unsigned r=0;r<p.blockCount;++r) {
        size_t si=src.offset+r*pitch, di=r*(width+p.dstStride/4);
        assert(si+width<=src.storage->size() && di+width<=dst.size);
        std::memcpy(dst.data+di,src.storage->data()+si,p.blockLen);
        for (unsigned c=0;c<width;++c) {
            size_t index=dst.data-outputBase+di+c;
            assert(index<writeCounts.size()); ++writeCounts[index];
        }
    }
}
// FP32 semantics: transpose 16 source blocks of eight values into eight rows
// of 16 values, using two destination blocks per row. Repeat strides are 32B.
template<class T> void TransDataTo5HD(uint64_t dst[16], uint64_t src[16], TransDataTo5HDParams p) {
    ++transposeCalls;
    assert(p.repeatTimes>0);
    if(p.repeatTimes==1) assert(p.srcRepStride==0 && p.dstRepStride==0);
    for(unsigned r=0;r<p.repeatTimes;++r)
        for(unsigned w=0;w<8;++w)
            for(unsigned c=0;c<16;++c) {
                auto* s=reinterpret_cast<const char*>(src[c])+r*p.srcRepStride*32+w*4;
                auto* d=reinterpret_cast<char*>(dst[2*w+c/8])+r*p.dstRepStride*32+(c%8)*4;
                std::memcpy(d,s,4);
            }
}
}
"""
test = r"""
#include "fconv_weight_transpose.h"
#include <iostream>
int main() {
    unsigned cases=0;
    for (uint64_t channels : {1,7,8,15,16,17,127,128,129,256,367,368,369,736,1024})
        for (uint64_t taps : {2,3,7,8,9,27,63,64,65,95,96,97,125,129,191,192,193,255,256,257})
            for (uint64_t blocks : {1,3,24})
            for (uint64_t subblocks : {1,2})
            for (uint64_t ubBytes : {64*1024,128*1024,196352,192*1024,256*1024}) {
                uint64_t total=channels*taps;
                AscendC::ubCapacity=ubBytes;
                const uint32_t tapTile=std::min<uint64_t>(
                    std::min<uint64_t>(ubBytes/(4*128*4)/8*8,(taps+7)/8*8),255*8);
                assert(tapTile>0 && 4*128*tapTile*4<=ubBytes);
                const uint32_t channelTile=std::min<uint64_t>(
                    std::min<uint64_t>(ubBytes/(4*4*tapTile)/16*16,4080),
                    (channels+15)/16*16);
                assert(channelTile>0 && channelTile%16==0 && channelTile<=4095);
                assert(4*channelTile*tapTile*4<=ubBytes);
                std::vector<float> src(total),dst(total,-1);
                uint32_t special[]={0,0x80000000u,0x7f800000u,0xff800000u,
                                    0x7fc12345u,0x7f812345u,1,0x3f800000u};
                for(size_t i=0;i<total;++i) {
                    uint32_t bits=i<8?special[i]:static_cast<uint32_t>(i*2654435761u);
                    std::memcpy(&src[i],&bits,4);
                }
                AscendC::transposeCalls=0;
                AscendC::writeCounts.assign(total,0);
                AscendC::outputBase=dst.data();
                AscendC::blocks=blocks; AscendC::subblocks=subblocks;
                // Exercise the production helper's fused task numbering.  A
                // nonzero prefix rotates which worker receives weight tile 0,
                // but every tile must still be processed exactly once.
                const uint64_t precedingTasks =
                    (channels + 3*taps + 5*blocks + 7*subblocks + ubBytes/1024) %
                    (2*blocks*subblocks + 1);
                for (uint64_t core=0;core<blocks*subblocks;++core) {
                    AscendC::workerId=core;
                    AscendC::TPipe pipe;
                    FconvWeightTranspose<float> transpose;
                    transpose.Run(pipe,{src.data(),src.size()},{dst.data(),dst.size()},
                                  channels,taps,tapTile,channelTile,precedingTasks);
                    assert(!AscendC::pending);
                }
                uint64_t expectedCalls=0, previousCalls=0;
                for(uint64_t c=0;c<channels;c+=channelTile)
                    for(uint64_t t=0;t<taps;t+=tapTile) {
                        uint64_t cg=(std::min<uint64_t>(channelTile,channels-c)+15)/16;
                        uint64_t tg=(std::min<uint64_t>(tapTile,taps-t)+7)/8;
                        expectedCalls += 16*tg<=255 ? std::min(cg,tg) : cg;
                        previousCalls += cg;
                    }
                assert(AscendC::transposeCalls==expectedCalls);
                assert(expectedCalls<=previousCalls);
                for(uint64_t c=0;c<channels;++c) for(uint64_t t=0;t<taps;++t) {
                    assert(AscendC::writeCounts[t*channels+c]==1);
                    assert(std::memcmp(&src[c*taps+t],&dst[t*channels+c],4)==0);
                }
                ++cases;
            }
    std::cout << "PASS: " << cases << " bit-exact cases, tails and multicore coverage\n";
}
"""
with tempfile.TemporaryDirectory(prefix="fconv_weight_transpose_") as tmp:
    root = Path(tmp)
    (root / "kernel_operator.h").write_text(stub)
    (root / "test.cpp").write_text(test)
    subprocess.run(["g++", "-std=c++17", "-O1", "-g", "-Wall", "-Wextra",
                    "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                    "-I", str(root), "-I", str(kernel), str(root / "test.cpp"),
                    "-o", str(root / "test")], check=True)
    subprocess.run([str(root / "test")], check=True)
