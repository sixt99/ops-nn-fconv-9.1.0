"""Compile FconvInputPack against a host model of DMA and TransDataTo5HD.

Checks the exact NCDHW -> [N,C/8,S,8] bit mapping, aligned and unaligned
input paths, the large-output-stride fallback, bounds, and multicore coverage.
This does not replace device compilation or profiling.
"""
from pathlib import Path
import subprocess
import tempfile


kernel = Path(__file__).resolve().parents[1] / "op_kernel"
stub = r"""
#pragma once
#include <cassert>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <vector>
using half=uint16_t;
#define __aicore__
namespace AscendC {
inline uint64_t workerId=0, blocks=1, subblocks=1, transposeCalls=0;
inline unsigned ubCapacity=0;
inline bool pending=false;
inline std::vector<unsigned> writeCounts;
inline float* outputBase=nullptr;
inline int64_t GetBlockIdx(){return workerId;}
inline int64_t GetBlockNum(){return blocks;}
inline int64_t GetSubBlockNum(){return subblocks;}
enum class TPosition { VECIN, VECOUT };
template<class T> struct LocalTensor {
    std::shared_ptr<std::vector<T>> storage; size_t offset=0, slot=0;
    LocalTensor operator[](size_t i) const { return {storage,offset+i,slot}; }
    uint64_t GetPhyAddr() const {
        assert(offset<storage->size() && offset%8==0);
        return reinterpret_cast<uint64_t>(storage->data()+offset);
    }
};
template<class T> struct GlobalTensor {
    T* data=nullptr; size_t size=0;
    GlobalTensor operator[](size_t i) const { assert(i<size); return {data+i,size-i}; }
};
template<TPosition P,unsigned Depth> struct TQue {
    std::shared_ptr<std::vector<float>> buffers[Depth]; bool used[Depth]{};
    std::deque<LocalTensor<float>> queued; unsigned cursor=0;
    void Init(unsigned count,unsigned bytes){
        assert(count==Depth);
        for(auto& b:buffers)b=std::make_shared<std::vector<float>>(bytes/4,-999.0f);
    }
    template<class T> LocalTensor<T> AllocTensor(){
        for(unsigned n=0;n<Depth;++n){unsigned i=cursor;cursor=(cursor+1)%Depth;
            if(!used[i]){used[i]=true;return {buffers[i],0,i};}}
        assert(false);return {};
    }
    template<class T> void EnQue(LocalTensor<T> t){queued.push_back(t);}
    template<class T> LocalTensor<T> DeQue(){assert(!queued.empty());auto t=queued.front();queued.pop_front();return t;}
    template<class T> void FreeTensor(LocalTensor<T> t){assert(used[t.slot]);used[t.slot]=false;}
};
enum class HardEvent { MTE3_S };
template<HardEvent> void SetFlag(int){assert(!pending);pending=true;}
template<HardEvent> void WaitFlag(int){assert(pending);pending=false;}
struct TPipe {
    unsigned total=0; int FetchEventID(HardEvent)const{return 0;}
    template<class Q> void InitBuffer(Q& q,unsigned count,unsigned bytes){
        total+=count*bytes;assert(total<=ubCapacity);q.Init(count,bytes);
    }
};
struct DataCopyParams { uint16_t blockCount=0,blockLen=0,srcStride=0,dstStride=0; };
struct DataCopyExtParams { uint16_t blockCount=0;uint32_t blockLen=0,srcStride=0,dstStride=0,rsv=0; };
template<class T> struct DataCopyPadExtParams { bool isPad=false;uint8_t leftPadding=0,rightPadding=0;T paddingValue=0; };
struct TransDataTo5HDParams { bool dstHighHalf=false,srcHighHalf=false;uint8_t repeatTimes=0;uint16_t dstRepStride=0,srcRepStride=0; };
inline void DataCopy(LocalTensor<float> dst,GlobalTensor<float> src,DataCopyParams p){
    for(unsigned r=0;r<p.blockCount;++r){
        size_t si=r*(p.blockLen+p.srcStride)*8,di=dst.offset+r*(p.blockLen+p.dstStride)*8;
        assert(si+p.blockLen*8<=src.size && di+p.blockLen*8<=dst.storage->size());
        std::memcpy(dst.storage->data()+di,src.data+si,p.blockLen*32);
    }
}
inline void DataCopy(GlobalTensor<float> dst,LocalTensor<float> src,DataCopyParams p){
    for(unsigned r=0;r<p.blockCount;++r){
        size_t si=src.offset+r*(p.blockLen+p.srcStride)*8,di=r*(p.blockLen+p.dstStride)*8;
        assert(si+p.blockLen*8<=src.storage->size() && di+p.blockLen*8<=dst.size);
        std::memcpy(dst.data+di,src.storage->data()+si,p.blockLen*32);
        for(size_t i=0;i<p.blockLen*8;++i)++writeCounts[dst.data-outputBase+di+i];
    }
}
inline void DataCopyPad(LocalTensor<float> dst,GlobalTensor<float> src,
                        DataCopyExtParams p,DataCopyPadExtParams<float> pad){
    assert(p.blockLen%4==0 && p.srcStride%4==0 && pad.isPad);
    unsigned width=p.blockLen/4,pitch=(width+7)/8*8+p.dstStride*8;
    for(unsigned r=0;r<p.blockCount;++r){
        size_t si=r*(width+p.srcStride/4),di=dst.offset+r*pitch;
        assert(si+width<=src.size && di+pitch<=dst.storage->size());
        std::memcpy(dst.storage->data()+di,src.data+si,p.blockLen);
        for(unsigned i=width;i<width+pad.rightPadding;++i)(*dst.storage)[di+i]=pad.paddingValue;
    }
}
template<class T> void TransDataTo5HD(uint64_t dst[16],uint64_t src[16],TransDataTo5HDParams p){
    ++transposeCalls;assert(p.repeatTimes>0);
    if(p.repeatTimes==1)assert(p.srcRepStride==0 && p.dstRepStride==0);
    for(unsigned r=0;r<p.repeatTimes;++r)for(unsigned w=0;w<8;++w)for(unsigned c=0;c<16;++c){
        auto* s=reinterpret_cast<const char*>(src[c])+r*p.srcRepStride*32+w*4;
        auto* d=reinterpret_cast<char*>(dst[2*w+c/8])+r*p.dstRepStride*32+(c%8)*4;
        std::memcpy(d,s,4);
    }
}
}
"""

test = r"""
#include "fconv_input_pack.h"
#include <algorithm>
#include <iostream>
int main(){
    unsigned cases=0;
    for(uint64_t channels:{32,64,160})for(uint64_t spatial:{1,7,8,9,127,128,129,2039,2040,2041})
    for(uint32_t requestedTile:{8u,128u,2040u})for(uint64_t workers:{1,6,40}){
        uint32_t tile=std::min<uint64_t>(requestedTile,(spatial+7)/8*8);
        uint64_t total=channels*spatial;
        std::vector<float> src(total),dst(total,-1.0f);
        for(size_t i=0;i<src.size();++i){uint32_t bits=static_cast<uint32_t>(i*2654435761u+17u);std::memcpy(&src[i],&bits,4);}
        AscendC::writeCounts.assign(total,0);AscendC::outputBase=dst.data();
        AscendC::transposeCalls=0;AscendC::blocks=workers;AscendC::subblocks=1;
        AscendC::ubCapacity=4*16*tile*sizeof(float);
        uint64_t reportedTasks=0;
        for(uint64_t worker=0;worker<workers;++worker){
            AscendC::workerId=worker;AscendC::TPipe pipe;FconvInputPack<float> pack;
            uint64_t tasks=pack.Run(pipe,{src.data(),src.size()},{dst.data(),dst.size()},1,channels,spatial,tile);
            if(worker==0)reportedTasks=tasks;else assert(tasks==reportedTasks);
            assert(!AscendC::pending);
        }
        uint64_t expectedTasks=(channels/16)*((spatial+tile-1)/tile);
        assert(reportedTasks==expectedTasks && AscendC::transposeCalls==expectedTasks);
        for(uint64_t c=0;c<channels;++c)for(uint64_t s=0;s<spatial;++s){
            size_t di=(c/8)*spatial*8+s*8+c%8;
            assert(AscendC::writeCounts[di]==1);
            assert(std::memcmp(&src[c*spatial+s],&dst[di],4)==0);
        }
        ++cases;
    }
    // Exercise the two-transfer path when the destination plane gap exceeds uint16_t.
    {
        uint64_t channels=32,spatial=65544;uint32_t tile=128;uint64_t total=channels*spatial;
        std::vector<float> src(total),dst(total,-1.0f);
        for(size_t i=0;i<src.size();++i)src[i]=static_cast<float>(i);
        AscendC::writeCounts.assign(total,0);AscendC::outputBase=dst.data();AscendC::transposeCalls=0;
        AscendC::blocks=40;AscendC::subblocks=1;AscendC::ubCapacity=4*16*tile*sizeof(float);
        for(uint64_t worker=0;worker<40;++worker){AscendC::workerId=worker;AscendC::TPipe pipe;FconvInputPack<float> pack;
            pack.Run(pipe,{src.data(),src.size()},{dst.data(),dst.size()},1,channels,spatial,tile);}
        for(uint64_t c=0;c<channels;++c)for(uint64_t s=0;s<spatial;++s){size_t di=(c/8)*spatial*8+s*8+c%8;
            assert(AscendC::writeCounts[di]==1 && src[c*spatial+s]==dst[di]);}
        ++cases;
    }
    std::cout<<"PASS: "<<cases<<" bit-exact input-pack cases, DMA paths and multicore coverage\n";
}
"""

with tempfile.TemporaryDirectory(prefix="fconv_input_pack_") as tmp:
    root = Path(tmp)
    (root / "kernel_operator.h").write_text(stub)
    (root / "test.cpp").write_text(test)
    subprocess.run(["g++", "-std=c++17", "-O1", "-g", "-Wall", "-Wextra",
                    "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                    "-I", str(root), "-I", str(kernel), str(root / "test.cpp"),
                    "-o", str(root / "test")], check=True)
    subprocess.run([str(root / "test")], check=True)
