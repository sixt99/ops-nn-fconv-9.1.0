"""Run the actual biased pointwise branch with a host Matmul model.

Checks bias broadcast, tile tails, output offsets and core ownership, not the
vendor Matmul implementation or device instruction timing.
"""
from pathlib import Path
import os
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
source = (root / 'op_kernel/fconv.cpp').read_text()
start = source.index('        if (tilingData.hasBias) {', source.index('const AscendC::tiling::TCubeTiling*'))
end = source.index('        const uint32_t blockIdx', start)
body = source[start:end]
stub = (root / 'tests/bias_host_stub.h').read_text()
model = r'''
enum class CubeFormat { ND, NZ };
constexpr int FCONV_BIAS_MM_CFG = 0;
struct CubeTiling { unsigned M, N, Ka, Kb, baseM, baseN; };
#define REGIST_MATMUL_OBJ(pipe, workspace, mm, tiling) mm.Init(tiling)
namespace matmul {
template<AscendC::TPosition P, CubeFormat F, class T> struct MatmulType { using type=T; };
template<class A,class B,class C,class Bias,const auto& Config> struct Matmul {
    AscendC::GlobalTensor<typename A::type> a;
    AscendC::GlobalTensor<typename B::type> b;
    const CubeTiling* tiling;
    unsigned m, n;
    bool computed = false;
    void Init(const CubeTiling* t) { tiling=t; }
    void SetOrgShape(unsigned M,unsigned N,unsigned Ka,unsigned Kb) {
        assert(M==tiling->M && N==tiling->N && Ka==tiling->Ka && Kb==Ka);
    }
    void SetTail(unsigned M,unsigned N) { m=M; n=N; }
    void SetTensorA(AscendC::GlobalTensor<typename A::type> t,bool transpose) { assert(!transpose); a=t; }
    void SetTensorB(AscendC::GlobalTensor<typename B::type> t,bool transpose) { assert(!transpose); b=t; }
    void Iterate(bool accumulate, AscendC::LocalTensor<float> c) {
        assert(accumulate && !computed);
        computed = true;
        unsigned alignedM=(m+15)/16*16;
        for(unsigned row=0;row<m;++row)
            for(unsigned col=0;col<n;++col) {
                size_t offset=(col/16)*alignedM*16+(row/16)*256+(row%16)*16+col%16;
                for(unsigned k=0;k<tiling->Ka;++k)
                    c.at(offset)+=float(a.at(row*tiling->Ka+k))*float(b.at(k*tiling->N+col));
            }
    }
    void End() { assert(computed); computed=false; }
};
}

'''
pointwise_helper = (root/'op_kernel/fconv_pointwise_bias.h').read_text()
pointwise_helper = pointwise_helper.replace('const AscendC::tiling::TCubeTiling*', 'const CubeTiling*')
wrapper = r'''
template<class InputT, class BiasT> void runBiasPointwise(InputT* x,InputT* filter,BiasT* bias,InputT* y,CubeTiling* mmTiling) {
    using WeightT=InputT; using OutputT=InputT;
    struct { bool hasBias=true; bool biasIsFp32=std::is_same<BiasT,float>::value; } tilingData;
'''
main = r'''
template<class T, class BiasT=float> void check(unsigned m,unsigned n,unsigned k,unsigned cores,bool zero) {
    CubeTiling t{m,n,k,k,std::min(128u,(m+15)/16*16),std::min(128u,(n+15)/16*16)};
    std::vector<T> x(k*n), weights(m*k), output(m*n,T(-999));
    std::vector<BiasT> bias(m);
    for(unsigned i=0;i<x.size();++i) x[i]=T(zero ? 0.f : float(int(i%7)-3)/8);
    for(unsigned i=0;i<weights.size();++i) weights[i]=T(float(int(i%5)-2)/8);
    for(unsigned i=0;i<m;++i) bias[i]=BiasT(zero ? 1.000123f + float(i % 13) * 0.000017f : float(int(i%13)-6)/4);
    AscendC::l1Capacity=512*1024; AscendC::l0cCapacity=128*1024;
    AscendC::blocks=cores;
    AscendC::atomic=false;
    AscendC::fixCount=0;
    for(unsigned core=0;core<cores;++core) {
        AscendC::workerId=core;
        runBiasPointwise(x.data(),weights.data(),bias.data(),output.data(),&t);
    }
    assert(AscendC::fixCount==((m+t.baseM-1)/t.baseM)*((n+t.baseN-1)/t.baseN));
    for(unsigned row=0;row<m;++row)
        for(unsigned col=0;col<n;++col) {
            float expected=bias[row];
            for(unsigned ci=0;ci<k;++ci) expected+=float(weights[row*k+ci])*float(x[ci*n+col]);
            assert(float(output[row*n+col])==float(T(expected)));
        }
}
int main() {
    for(unsigned cores:{1,3,20}) for(bool zero:{true,false}) {
        check<float>(16,36,16,cores,zero);
        check<float>(17,144,32,cores,zero);
        check<float>(144,256,160,cores,zero);
        check<half>(17,131,32,cores,zero);
        check<half,half>(17,131,32,cores,zero);
        check<bfloat16_t,bfloat16_t>(33,257,32,cores,zero);
        check<bfloat16_t>(33,257,32,cores,zero);
    }
    std::cout << "PASS: 42 actual pointwise branch cases, zero/random inputs, FP32/FP16/BF16, channel/spatial tails and multicore coverage\n";
}
'''
with tempfile.TemporaryDirectory(prefix='fconv_bias_pointwise_') as tmp:
    path = Path(tmp)
    (path/'test.cpp').write_text(stub + (root/'op_kernel/fconv_bias.h').read_text() + model + pointwise_helper + wrapper + body + '\n}\n' + main)
    subprocess.run(['g++','-std=c++17','-O1','-Wall','-Wextra','-fsanitize=address,undefined',
                    '-fno-omit-frame-pointer',str(path/'test.cpp'),'-o',str(path/'test')],check=True)
    subprocess.run([str(path/'test')], check=True, env={**os.environ, 'ASAN_OPTIONS':'detect_leaks=0'}, timeout=90)

    # Missing synchronization must be detected by the pipeline model, even
    # though the host executes memory accesses in C++ issue order.
    helper = (root/'op_kernel/fconv_bias.h').read_text()
    wait = '    AscendC::WaitFlag<AscendC::HardEvent::M_S>(cubeDone);'
    mutations = [
        helper.replace(wait, '', 1),
        helper.replace('    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(operandsReady);', '', 1),
        helper[:helper.rindex(wait)] + helper[helper.rindex(wait):].replace(wait, '', 1),
    ]
    for modified in mutations:
        (path/'test.cpp').write_text(stub + modified + model + pointwise_helper + wrapper + body + '\n}\n' + main)
        subprocess.run(['g++','-std=c++17','-O1',str(path/'test.cpp'),'-o',str(path/'test')],check=True)
        result = subprocess.run([str(path/'test')], capture_output=True, text=True, timeout=90)
        assert result.returncode != 0 and 'Assertion' in result.stderr, result.stdout + result.stderr
    print('PASS: pipeline model rejects missing scratch, operand-ready, and HF32-restore waits')
