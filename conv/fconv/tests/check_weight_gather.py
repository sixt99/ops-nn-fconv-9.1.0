"""Run the actual bulk-gather helper against bounds-checked host API models.

Covers raw 16/32-bit preservation, channel tails, UB capacity, task rotation,
queue ownership, and exact DMA block counts. No NPU timings or device compiler.
"""
from pathlib import Path
import os
import subprocess
import tempfile

KERNEL = Path(__file__).resolve().parents[1] / 'op_kernel'
STUB = r'''
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <vector>
#define __aicore__
constexpr int PIPE_V=0;
using half=uint16_t;
namespace AscendC {
inline uint64_t workerId=0, blocks=1, subblocks=1, loads=0, readBytes=0;
inline uint32_t ubCapacity=0;
inline bool pending=false, bulkOnly=true;
inline uint8_t* outputBase=nullptr;
inline std::vector<unsigned> writes;
inline int64_t GetBlockIdx(){return workerId;}
inline int64_t GetBlockNum(){return blocks;}
inline int64_t GetSubBlockNum(){return subblocks;}
enum class TPosition {VECIN,VECOUT,VECCALC};
struct Storage { std::vector<uint8_t> data; explicit Storage(size_t n):data(n,0xcd){} };
template<class T> struct LocalTensor {
    std::shared_ptr<Storage> storage; size_t byte=0,slot=0;
    LocalTensor operator[](size_t i) const {return {storage,byte+i*sizeof(T),slot};}
    uint64_t GetPhyAddr() const {assert(byte%32==0 && byte<storage->data.size());
        return reinterpret_cast<uint64_t>(storage->data.data()+byte);}
    template<class U> LocalTensor<U> ReinterpretCast() const {return {storage,byte,slot};}
    T get(size_t i) const {assert(byte+(i+1)*sizeof(T)<=storage->data.size()); T v;
        std::memcpy(&v,storage->data.data()+byte+i*sizeof(T),sizeof(T));return v;}
    void set(size_t i,T v) const {assert(byte+(i+1)*sizeof(T)<=storage->data.size());
        std::memcpy(storage->data.data()+byte+i*sizeof(T),&v,sizeof(T));}
};
template<class T> struct GlobalTensor {
    T* data;size_t size;
    GlobalTensor operator[](size_t i) const {assert(i<size);return {data+i,size-i};}
};
template<TPosition,unsigned Depth> struct TQue {
    std::shared_ptr<Storage> buffers[Depth];bool used[Depth]{};
    std::deque<LocalTensor<uint8_t>> queued;unsigned cursor=0;
    void Init(unsigned n,unsigned bytes){assert(n==Depth && bytes%32==0);
        for(auto& b:buffers)b=std::make_shared<Storage>(bytes);}
    template<class T> LocalTensor<T> AllocTensor(){
        for(unsigned n=0;n<Depth;++n){unsigned i=cursor;cursor=(cursor+1)%Depth;
            if(!used[i]){used[i]=true;return {buffers[i],0,i};}}
        assert(false);return {};}
    template<class T> void EnQue(LocalTensor<T> t){queued.push_back(t.template ReinterpretCast<uint8_t>());}
    template<class T> LocalTensor<T> DeQue(){assert(!queued.empty());auto t=queued.front();queued.pop_front();
        return t.template ReinterpretCast<T>();}
    template<class T> void FreeTensor(LocalTensor<T> t){assert(used[t.slot]);used[t.slot]=false;}
};
template<TPosition> struct TBuf {
    std::shared_ptr<Storage> storage;
    void Init(unsigned bytes){assert(bytes%32==0);storage=std::make_shared<Storage>(bytes);}
    template<class T> LocalTensor<T> Get(){return {storage,0,0};}
};
enum class HardEvent {MTE3_S};
template<HardEvent> void SetFlag(int){assert(!pending);pending=true;}
template<HardEvent> void WaitFlag(int){assert(pending);pending=false;}
template<int> void PipeBarrier(){}
struct TPipe {
    unsigned bytes=0;
    template<class Q> void InitBuffer(Q& q,unsigned n,unsigned size){bytes+=n*size;assert(bytes<=ubCapacity);q.Init(n,size);}
    template<class B> void InitBuffer(B& b,unsigned size){bytes+=size;assert(bytes<=ubCapacity);b.Init(size);}
    int FetchEventID(HardEvent)const{return 0;}
};
struct DataCopyParams {uint16_t blockCount=0,blockLen=0,srcStride=0,dstStride=0;};
struct TransDataTo5HDParams {bool dstHighHalf=false,srcHighHalf=false;uint8_t repeatTimes=0;uint16_t dstRepStride=0,srcRepStride=0;};
struct DataCopyExtParams {uint16_t blockCount=0;uint32_t blockLen=0,srcStride=0,dstStride=0,rsv=0;};
template<class T> struct DataCopyPadExtParams {bool isPad=false;uint8_t leftPadding=0,rightPadding=0;T paddingValue=0;};
template<class T> void DataCopyPad(LocalTensor<T> dst,GlobalTensor<T> src,DataCopyExtParams p,DataCopyPadExtParams<T> pad){
    if(bulkOnly) assert(p.blockCount==1 && p.srcStride==0 && p.dstStride==0 && !pad.isPad);
    size_t pitch=(p.blockLen+31)/32*32+p.dstStride*32;
    for(unsigned r=0;r<p.blockCount;++r){size_t si=r*(p.blockLen+p.srcStride),di=dst.byte+r*pitch;
        assert(si+p.blockLen<=src.size*sizeof(T) && di+pitch<=dst.storage->data.size());
        std::memcpy(dst.storage->data.data()+di,reinterpret_cast<uint8_t*>(src.data)+si,p.blockLen);
        if(pad.isPad)for(unsigned i=0;i<pad.rightPadding;++i)
            dst.set((di-dst.byte+p.blockLen)/sizeof(T)+i,pad.paddingValue);}
    ++loads;readBytes+=p.blockCount*p.blockLen;
}
template<class T> void DataCopyPad(GlobalTensor<T> dst,LocalTensor<T> src,DataCopyExtParams p){
    assert(p.blockLen%sizeof(T)==0 && p.dstStride%sizeof(T)==0);
    size_t pitch=(p.blockLen+31)/32*32+p.srcStride*32;
    for(unsigned r=0;r<p.blockCount;++r){size_t si=src.byte+r*pitch,di=r*(p.blockLen+p.dstStride)/sizeof(T);
        assert(si+p.blockLen<=src.storage->data.size() && di+p.blockLen/sizeof(T)<=dst.size);
        std::memcpy(dst.data+di,src.storage->data.data()+si,p.blockLen);
        for(size_t c=0;c<p.blockLen/sizeof(T);++c)++writes[(reinterpret_cast<uint8_t*>(dst.data)-outputBase)/sizeof(T)+di+c];}
}
template<class T> void Duplicate(LocalTensor<T> dst,T value,uint32_t count){
    for(unsigned i=0;i<count;++i)dst.set(i,value);}
template<class T> void TransDataTo5HD(uint64_t dst[16],uint64_t src[16],TransDataTo5HDParams p){
    static_assert(sizeof(T)==2 || sizeof(T)==4);assert(p.repeatTimes>0);
    if(p.repeatTimes==1)assert(p.srcRepStride==0 && p.dstRepStride==0);
    for(unsigned r=0;r<p.repeatTimes;++r)for(unsigned w=0;w<32/sizeof(T);++w)for(unsigned c=0;c<16;++c){
        auto* s=reinterpret_cast<const char*>(src[c])+r*p.srcRepStride*32+w*sizeof(T);
        char* d;
        if constexpr(sizeof(T)==2)d=reinterpret_cast<char*>(dst[w])+r*p.dstRepStride*32+c*2;
        else d=reinterpret_cast<char*>(dst[2*w+c/8])+r*p.dstRepStride*32+(c%8)*4;
        std::memcpy(d,s,sizeof(T));}
}
template<class T> void DataCopy(LocalTensor<T> dst,GlobalTensor<T> src,DataCopyParams p){
    DataCopyExtParams q{};q.blockCount=p.blockCount;q.blockLen=p.blockLen*32;
    q.srcStride=p.srcStride*32;q.dstStride=p.dstStride;
    DataCopyPad(dst,src,q,DataCopyPadExtParams<T>{});
}
template<class T> void DataCopy(GlobalTensor<T> dst,LocalTensor<T> src,DataCopyParams p){
    DataCopyExtParams q{};q.blockCount=p.blockCount;q.blockLen=p.blockLen*32;
    q.srcStride=p.srcStride;q.dstStride=p.dstStride*32;
    DataCopyPad(dst,src,q);
}
template<class T> void CreateVecIndex(LocalTensor<T> dst,T first,uint32_t count){
    for(unsigned i=0;i<count;++i)dst.set(i,first+static_cast<T>(i));}
template<class T> void Muls(LocalTensor<T> dst,LocalTensor<T> src,T factor,int32_t count){
    for(int32_t i=0;i<count;++i)dst.set(i,src.get(i)*factor);}
template<class T> void Adds(LocalTensor<T> dst,LocalTensor<T> src,T value,int32_t count){
    for(int32_t i=0;i<count;++i)dst.set(i,src.get(i)+value);}
template<class T> void Gather(LocalTensor<T> dst,LocalTensor<T> src,LocalTensor<uint32_t> offsets,uint32_t base,uint32_t count){
    assert(dst.byte%32==0 && src.byte%32==0 && offsets.byte%32==0);
    // A2/A3's actual count wrapper has an 8-bit repeat counter, with
    // 128 elements per repeat for 16-bit and 64 for 32-bit storage.
    constexpr unsigned width=256/sizeof(T);
    assert((sizeof(T)==2 || sizeof(T)==4) && count<=255u*width && base%sizeof(T)==0);
    const uint8_t repeats=count/width;
    const unsigned tail=count%width;
    for(unsigned repeat=0;repeat<repeats;++repeat)for(unsigned lane=0;lane<width;++lane){
        unsigned i=repeat*width+lane;uint32_t offset=base+offsets.get(i);
        assert(offset%sizeof(T)==0);dst.set(i,src.get(offset/sizeof(T)));}
    const unsigned begin=repeats*width;
    assert((dst.byte+begin*sizeof(T))%32==0 && (offsets.byte+begin*4)%32==0);
    for(unsigned lane=0;lane<tail;++lane){unsigned i=begin+lane;
        uint32_t offset=base+offsets.get(i);assert(offset%sizeof(T)==0);
        dst.set(i,src.get(offset/sizeof(T)));}
}
}
'''
TEST = r'''
#include "fconv_weight_gather.h"
#include "fconv_weight_transpose.h"
#include "fconv_input_pack.h"
#include <iostream>
uint16_t bitsAt(uint32_t i){
    // Unlike a linear uint16 sequence, this does not repeat every 65536
    // elements and accidentally hide a wrong large GM address/stride.
    const uint16_t special[]={0,0x8000,0x7f80,0xff80,0x7fc1,0x7f81,1,0x3f80};
    if(i<8)return special[i];
    uint32_t x=i*2654435761u;x^=x>>16;x*=2246822519u;x^=x>>13;
    return static_cast<uint16_t>(x);
}
template<class T> void FillBits(std::vector<T>& values){
    const uint32_t special32[]={0,0x80000000u,0x7f800000u,0xff800000u,0x7fc12345u,0x7f812345u,1,0x3f800000u};
    for(size_t i=0;i<values.size();++i){
        uint32_t bits;
        if constexpr(sizeof(T)==2)bits=bitsAt(static_cast<uint32_t>(i));
        else {bits=static_cast<uint32_t>(i)*2654435761u;bits^=bits>>16;bits*=2246822519u;bits^=bits>>13;
              if(i<8)bits=special32[i];}
        std::memcpy(&values[i],&bits,sizeof(T));
    }
}
template<class T> unsigned CheckWeights(){
    constexpr uint32_t c0=32/sizeof(T);
    unsigned cases=0;
    for(uint64_t channels:{1,7,15,16,17,127,128,129,512,768,1024,4096})
    for(uint32_t taps:{3u,9u,27u,63u})for(uint32_t tile:{16u,128u,352u,448u,512u,592u,880u,1200u})
    for(uint32_t blocks:{1u,3u,20u,24u})for(uint32_t subs:{1u,2u})for(uint64_t prefix:{0,7,49})for(bool table:{false,true}){
        // Production only selects complete 27-tap filters; retain other
        // legal helper cases without pretending an overflowing Gather is valid.
        if(table && tile*taps>255u*(256u/sizeof(T)))continue;
        std::vector<T> src(channels*taps),dst(src.size());
        FillBits(src);
        AscendC::blocks=blocks;AscendC::subblocks=subs;
        AscendC::ubCapacity=4*tile*taps*sizeof(T)+tile*4*(table?taps:1);
        AscendC::writes.assign(src.size(),0);AscendC::outputBase=reinterpret_cast<uint8_t*>(dst.data());
        AscendC::loads=0;AscendC::readBytes=0;AscendC::bulkOnly=true;
        for(unsigned w=0;w<blocks*subs;++w){AscendC::workerId=w;AscendC::TPipe pipe;
            FconvWeightGather<T> op;
            op.Run(pipe,{src.data(),src.size()},{dst.data(),dst.size()},channels,taps,tile,prefix,table);
            assert(!AscendC::pending);}
        assert(AscendC::loads==(channels+tile-1)/tile);
        assert(AscendC::readBytes==src.size()*sizeof(T));
        for(size_t c=0;c<channels;++c)for(unsigned t=0;t<taps;++t){
            assert(std::memcmp(&dst[t*channels+c],&src[c*taps+t],sizeof(T))==0);assert(AscendC::writes[t*channels+c]==1);}
        // Also execute the original transpose with the same tile and
        // compare every output bit, including channel tails and special encodings.
        std::fill(dst.begin(),dst.end(),T{});AscendC::writes.assign(src.size(),0);
        AscendC::bulkOnly=false;uint32_t tapTile=(taps+c0-1)/c0*c0;
        AscendC::ubCapacity=4*tile*tapTile*sizeof(T);
        for(unsigned w=0;w<blocks*subs;++w){AscendC::workerId=w;AscendC::TPipe pipe;
            FconvWeightTranspose<T> op;
            op.Run(pipe,{src.data(),src.size()},{dst.data(),dst.size()},channels,taps,tapTile,tile,prefix);}
        for(size_t c=0;c<channels;++c)for(unsigned t=0;t<taps;++t){
            assert(std::memcmp(&dst[t*channels+c],&src[c*taps+t],sizeof(T))==0);assert(AscendC::writes[t*channels+c]==1);}
        ++cases;
    }
    // Real reported weight sizes, natural production tiles, and smaller
    // production tiles. Reuse queue slots repeatedly and check all elements.
    for(uint64_t channels:{512ull*1024,1024ull*1024,2048ull*1024})for(bool table:{false,true}){
        constexpr uint32_t taps=27;
        const uint32_t tile=table?(sizeof(T)==2?592:352):(sizeof(T)==2?880:448);
        std::vector<T> src(channels*taps),dst(src.size());
        FillBits(src);
        AscendC::blocks=20;AscendC::subblocks=2;
        AscendC::ubCapacity=4*tile*taps*sizeof(T)+tile*4*(table?taps:1);
        AscendC::writes.assign(src.size(),0);AscendC::outputBase=reinterpret_cast<uint8_t*>(dst.data());
        AscendC::loads=0;AscendC::readBytes=0;AscendC::bulkOnly=true;
        for(unsigned worker=0;worker<40;++worker){
            AscendC::workerId=worker;AscendC::TPipe pipe;FconvWeightGather<T> op;
            op.Run(pipe,{src.data(),src.size()},{dst.data(),dst.size()},channels,taps,tile,192,table);}
        assert(AscendC::loads==(channels+tile-1)/tile && AscendC::readBytes==src.size()*sizeof(T));
        for(uint64_t c=0;c<channels;++c)for(unsigned t=0;t<taps;++t){
            assert(std::memcmp(&dst[t*channels+c],&src[c*taps+t],sizeof(T))==0 && AscendC::writes[t*channels+c]==1);}
        ++cases;
    }
    std::cout<<"PASS: "<<cases<<" weight cases for "<<sizeof(T)*8<<"-bit storage"<<std::endl;
    return cases;
}
int main(){
    const unsigned cases=CheckWeights<uint16_t>()+CheckWeights<float>();
    // Exercise the actual BF16/FP16 input packer as well as the unchanged FP32 tests.
    for(uint64_t spatial:{1,15,16,17,128,129,3468,13068,65544})
    for(uint32_t tile:{16u,128u,512u,1536u})for(uint32_t workers:{1u,6u,40u}){
        const uint64_t channels=32,total=channels*spatial;
        std::vector<uint16_t> src(total),dst(total,0xffff);
        for(size_t i=0;i<total;++i)src[i]=bitsAt(static_cast<uint32_t>(i));
        AscendC::writes.assign(total,0);AscendC::outputBase=reinterpret_cast<uint8_t*>(dst.data());AscendC::bulkOnly=false;
        AscendC::blocks=workers;AscendC::subblocks=1;AscendC::ubCapacity=4*16*tile*2;
        for(unsigned w=0;w<workers;++w){AscendC::workerId=w;AscendC::TPipe pipe;FconvInputPack<uint16_t> op;
            op.Run(pipe,{src.data(),src.size()},{dst.data(),dst.size()},1,channels,spatial,tile);}
        for(uint64_t c=0;c<channels;++c)for(uint64_t p=0;p<spatial;++p){
            uint64_t di=(c/16)*spatial*16+p*16+c%16;
            assert(dst[di]==src[c*spatial+p] && AscendC::writes[di]==1);}
    }
    std::cout<<"PASS: "<<cases<<" actual-helper cases; 16/32-bit mapping, tails, UB bounds, DMA blocks, worker coverage\n";
}
'''
with tempfile.TemporaryDirectory(prefix='fconv_weight_gather_') as tmp:
    root = Path(tmp)
    (root / 'kernel_operator.h').write_text(STUB)
    (root / 'test.cpp').write_text(TEST)
    subprocess.run(['g++', '-std=c++17', '-O1', '-g', '-Wall', '-Wextra',
                    '-fsanitize=address,undefined', '-fno-omit-frame-pointer',
                    '-I', str(root), '-I', str(KERNEL), str(root / 'test.cpp'), '-o', str(root / 'test')], check=True)
    subprocess.run([str(root / 'test')], check=True,
                   env=dict(os.environ, ASAN_OPTIONS='detect_leaks=0'))
