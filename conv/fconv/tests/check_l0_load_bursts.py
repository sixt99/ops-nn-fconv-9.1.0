"""Check the actual A/B load helpers against independent element mappings.

Covers all M tails and N fractal counts, narrow/wide rows, both K halves,
kw shifts, nonzero slab offsets, and untouched destination guards. Host only;
compiler unrolling and device timing must be checked on the NPU toolchain.
"""
from pathlib import Path
import os
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
source = (root / 'op_kernel/fconv.cpp').read_text()
helpers = source[source.index('// Load one flattened'):source.index('template <uint32_t schMode>')]
test = r'''
unsigned cases = 0;
template<class T> AscendC::LocalTensor<T> buffer(unsigned size) {
    AscendC::LocalTensor<T> result;
    result.storage=std::make_shared<std::vector<T>>(size, T(-99));
    return result;
}
template<class T> void check() {
    constexpr unsigned c0 = 32 / sizeof(T), fractal = 16 * c0;
    // A1 is [K/C0, M, C0]; L0A is [M/16, halfK/C0, 16, C0].
    for(unsigned m=16; m<=128; m+=16) for(unsigned halfK: {16u,32u,64u,128u}) {
        if(halfK > 256 / sizeof(T)) continue;
        auto src=buffer<T>(m*halfK*2);
        for(unsigned i=0;i<src.size();++i) src.at(i)=T(int(i%251)-125);
        AscendC::LoadData2DParams p{};
        p.repeatTimes=halfK/c0; p.srcStride=m/16;
        for(unsigned part: {0u,1u}) {
            auto dst=buffer<T>(m*halfK+32);
            unsigned issued=AscendC::pipelineClock[1][1];
            LoadFconvATile(dst,src[part*m*halfK],p,m/16,halfK);
            assert(AscendC::pipelineClock[1][1]-issued==m/16);
            for(unsigned mi=0;mi<m;++mi) for(unsigned k=0;k<halfK;++k) {
                unsigned di=(mi/16)*16*halfK+(k/c0)*fractal+(mi%16)*c0+k%c0;
                unsigned si=((part*halfK/c0+k/c0)*m+mi)*c0+k%c0;
                assert(float(dst.at(di))==float(src.at(si)));
            }
            for(unsigned i=m*halfK;i<dst.size();++i) assert(float(dst.at(i))==-99);
            ++cases;
        }
    }
    // B1 is [K/C0, slab rows, Win, C0]; L0B is [halfK/C0, N/16, 16, C0].
    for(unsigned wout: {16u,32u,48u,64u,80u,96u,112u,128u,
                        144u,160u,176u,192u,208u,224u,240u,256u})
        for(unsigned halfK: {16u,32u,64u,128u}) {
        if(halfK > 256 / sizeof(T)) continue;
        const unsigned win=wout+2, hin=13, dominant=2, slabBase=23;
        const unsigned stride=((20*win+15)/16)*16, kb=halfK/c0;
        auto src=buffer<T>(2*kb*stride*c0);
        for(unsigned i=0;i<src.size();++i) src.at(i)=T(int(i%251)-125);
        AscendC::LoadData2DParams p{};
        p.repeatTimes=kb; p.srcStride=stride/16;
        for(unsigned begin: {0u,16u,48u,112u}) for(unsigned n=16;n<=128;n+=16)
            for(unsigned part: {0u,1u}) for(unsigned kw: {0u,1u,2u}) for(unsigned kh: {0u,2u}) {
                auto dst=buffer<T>(halfK*n+32);
                unsigned issued=AscendC::pipelineClock[1][1];
                LoadFusedHoutWoutTile(dst,src,p,part,kb,stride,win,wout,dominant,hin,kh,slabBase,kw,begin,n);
                assert(AscendC::pipelineClock[1][1]-issued==n/16);
                for(unsigned k=0;k<halfK;++k) for(unsigned pos=0;pos<n;++pos) {
                    unsigned row=(begin+pos)/wout, col=(begin+pos)%wout;
                    unsigned diagonal=dominant*hin+row+kh-slabBase;
                    unsigned si=((part*kb+k/c0)*stride+diagonal*win+col+kw)*c0+k%c0;
                    unsigned di=(k/c0)*n*c0+(pos/16)*fractal+(pos%16)*c0+k%c0;
                    assert(float(dst.at(di))==float(src.at(si)));
                }
                for(unsigned i=halfK*n;i<dst.size();++i) assert(float(dst.at(i))==-99);
                ++cases;
            }
        auto untouched=buffer<T>(32);
        LoadFusedHoutWoutTile(untouched,src,p,0,kb,stride,win,wout,dominant,hin,0,slabBase,0,0,0);
        for(unsigned i=0;i<untouched.size();++i) assert(float(untouched.at(i))==-99);
        ++cases;
    }
}
int main() {
    check<float>();check<half>();check<bfloat16_t>();
    std::cout<<"PASS: "<<cases<<" actual A/B load-helper cases, exact element mapping and destination guards\n";
}
'''
with tempfile.TemporaryDirectory(prefix='fconv_load_bursts_') as tmp:
    path = Path(tmp)
    (path/'test.cpp').write_text((root/'tests/bias_host_stub.h').read_text()+helpers+test)
    subprocess.run(['g++','-std=c++17','-O1','-Wall','-Wextra','-Wno-unknown-pragmas',
                    '-fsanitize=address,undefined','-fno-omit-frame-pointer',
                    str(path/'test.cpp'),'-o',str(path/'test')],check=True)
    subprocess.run([str(path/'test')],check=True,env={**os.environ,'ASAN_OPTIONS':'detect_leaks=0'},timeout=120)
