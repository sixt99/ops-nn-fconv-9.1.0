"""Execute main's actual direct kernel body with checked host DMA/MMAD models.

Validates optional bias across Cin/slab/core splits. Device instructions and
cross-core scheduling still require NPU validation.
"""
from pathlib import Path
import os
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
source = (root / 'op_kernel/fconv.cpp').read_text()
helpers = source[source.index('// Load one flattened'):source.index('template <uint32_t schMode>')]
body = source[source.index('            constexpr uint32_t A1_SLOT_COUNT'):source.rindex('\n        }\n    }\n}')]
wrapper = r'''
template<class InputT, class OutputT, class BiasT> void runDirect(
    int64_t Cin,int64_t Cout,int64_t Din,int64_t Hin,int64_t Win,uint64_t l1Bytes,
    std::vector<InputT>& packed,std::vector<InputT>& weights,std::vector<OutputT>& output,
    std::vector<BiasT>& bias) {
    using WeightT=InputT;
    (void)bias;
    const int64_t Kd=3,Kh=3,Kw=3,Dout=Din-2,Hout=Hin-2,Wout=Win-2;
    const uint64_t l0cBytes=128*1024;
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<InputT> inputPackedGm{packed.data(),packed.size()};
    AscendC::GlobalTensor<InputT> weightsTransposedGm{weights.data(),weights.size()};
    AscendC::GlobalTensor<OutputT> outputGm{output.data(),output.size()};
'''
main = r'''
template<class T, class Out=float, class BiasT=float>
void check(int cin,int cout,int din,int hin,int wout,int slab,int cores,bool biased,bool zero=false,bool fractional=false) {
    int win=wout+2, dout=din-2,hout=hin-2;
    unsigned c0=32/sizeof(T),cinSize=std::min(cin,int(512/sizeof(T)));
    unsigned stride=(slab*win+15)/16*16;
    uint64_t l1Bytes=3*128*512+cinSize*stride*sizeof(T);
    std::vector<T> input(size_t(cin)*din*hin*win),packed(input.size()),weights(size_t(27)*cout*cin);
    std::vector<Out> output(size_t(cout)*dout*hout*wout,Out(0));
    std::vector<BiasT> bias(biased?cout:0);
    for(size_t i=0;i<input.size();++i) input[i]=T(zero?0:float(int(i%7)-3)*(fractional?0.013f:1.f));
    for(size_t i=0;i<weights.size();++i) weights[i]=T(float(int(i%5)-2)*(fractional?0.017f:1.f));
    for(int m=0;m<int(bias.size());++m) bias[m]=BiasT(zero ? 1.000123f + float(m % 9) * 0.000017f : float(m%9-4)/4);
    for(int c=0;c<cin;++c) for(int d=0;d<din;++d) for(int h=0;h<hin;++h) for(int w=0;w<win;++w)
        packed[(((size_t(c/c0)*din+d)*hin+h)*win+w)*c0+c%c0]=input[((size_t(c)*din+d)*hin+h)*win+w];
    AscendC::l1Capacity=l1Bytes; AscendC::l0cCapacity=128*1024; AscendC::blocks=cores;
    if (biased) {
        for(int worker=0;worker<cores*2;++worker) {
            AscendC::TPipe p;
            AscendC::TBuf<AscendC::TPosition::VECIN> buffer;
            p.InitBuffer(buffer,4096*sizeof(Out));
            AscendC::GlobalTensor<Out> outGm{output.data(),output.size()};
            FconvInitOutputBiasFromStorage(buffer.Get<Out>(),outGm,bias.data(),
                std::is_same<BiasT,float>::value,cout,dout*hout*wout,worker,cores*2);
        }
    }
    for(int core=0;core<cores;++core) {
        AscendC::workerId=core;
        std::memset(AscendC::tokens,0,sizeof(AscendC::tokens));
        std::memset(AscendC::allocated,0,sizeof(AscendC::allocated));
        std::memset(AscendC::pipelineClock,0,sizeof(AscendC::pipelineClock));
        std::memset(AscendC::eventClock,0,sizeof(AscendC::eventClock));
        std::memset(AscendC::a1LastRead,0,sizeof(AscendC::a1LastRead));
        std::memset(AscendC::a1LastWrite,0,sizeof(AscendC::a1LastWrite));
        runDirect(cin,cout,din,hin,win,l1Bytes,packed,weights,output,bias);
        for(auto& family:AscendC::tokens) for(unsigned token:family) assert(token==0);
        assert(!AscendC::atomic);
    }
    for(int m=0;m<cout;++m) for(int d=0;d<dout;++d) for(int h=0;h<hout;++h) for(int w=0;w<wout;++w) {
        double expected=biased?float(Out(bias[m])):0;
        for(int c=0;c<cin;++c) for(int kd=0;kd<3;++kd) for(int kh=0;kh<3;++kh) for(int kw=0;kw<3;++kw)
            expected+=double(input[((size_t(c)*din+d+kd)*hin+h+kh)*win+w+kw])*
                      float(weights[(size_t((kd*3+kh)*3+kw)*cout+m)*cin+c]);
        float actual=float(output[((size_t(m)*dout+d)*hout+h)*wout+w]);
        if(fractional ? std::abs(actual-expected)>0.0002+0.00002*std::abs(expected) : actual!=float(Out(expected))) {
            std::cerr<<"FAIL bias="<<biased<<" cin/cout="<<cin<<"/"<<cout<<" slab="<<slab
                     <<" at "<<m<<","<<d<<","<<h<<","<<w<<" got "<<actual<<" expected "<<expected<<"\n";
            std::abort();
        }
    }
}
int main() {
    for(bool bias:{false,true}) for(int slab:{1,2,8,40}) {
        check<float>(32,16,5,7,16,slab,3,bias);
        check<float>(32,16,3,3,16,slab,3,bias,true);
        check<half,half>(32,16,3,3,16,slab,3,bias,true);
        check<half,half,half>(32,16,3,3,16,slab,3,bias,true);
        check<bfloat16_t,bfloat16_t,bfloat16_t>(32,16,3,3,16,slab,3,bias,true);
        check<float>(160,144,3,3,16,slab,3,bias);
        check<half>(288,144,3,3,16,slab,3,bias);
        check<bfloat16_t>(32,16,4,5,48,slab,2,bias);
        check<half,half>(288,144,3,3,16,slab,3,bias,true);
        check<bfloat16_t,bfloat16_t>(288,144,3,3,16,slab,3,bias,true);
    }
    for(int cores:{1,3,40}) for(bool bias:{false,true})
        check<float>(32,16,4,5,48,2,cores,bias,false,true);
    // Non-power-of-two K fractal counts exercise the alternate A traversal;
    // Cout=144 also takes the original traversal for the 16-channel M tail.
    for(bool bias:{false,true}) for(int width:{16,48}) {
        check<float>(96,144,3,3,width,2,3,bias);
        check<bfloat16_t>(96,144,3,3,width,2,3,bias);
    }
    for(bool bias:{false,true})
        check<bfloat16_t>(288,144,3,3,16,2,3,bias);
    // Exercise the real bias initialization across full/tail chunks and the measured
    // spatial plane size, with more workers than tasks as well as many tasks.
    for(int workers:{1,3,40}) for(int spatial:{16,48,4096,4112,92160}) {
        const int channels=17;
        std::vector<float> output(channels*spatial), expected(output.size()), bias(channels);
        for(int c=0;c<channels;++c) bias[c]=1.000123f+float(c)*0.000017f;
        for(size_t i=0;i<output.size();++i) {
            output[i]=float(int(i%97)-48)/8;
            expected[i]=bias[i/spatial];
        }
        for(int worker=0;worker<workers;++worker) {
            AscendC::TPipe p;
            AscendC::GlobalTensor<float> outGm{output.data(),output.size()};
            AscendC::GlobalTensor<float> biasGm{bias.data(),bias.size()};
            AscendC::TBuf<AscendC::TPosition::VECIN> buffer;
            p.InitBuffer(buffer,4096*sizeof(float));
            FconvInitOutputBias(buffer.Get<float>(),outGm,biasGm,channels,spatial,worker,workers);
        }
        assert(output==expected);
        for(auto& family:AscendC::tokens) for(unsigned token:family) assert(token==0);
    }
    std::cout<<"PASS: 15 broadcast initialization cases, chunk tails, 92160-position planes, and 1/3/40 workers\n";
    std::cout<<"PASS: 96 actual direct-branch cases, with/without bias, both A traversals, split reductions, slabs, tails and multicore coverage\n";
}
'''
with tempfile.TemporaryDirectory(prefix='fconv_bias_direct_') as tmp:
    path = Path(tmp)
    (path/'test.cpp').write_text((root/'tests/bias_host_stub.h').read_text() +
        (root/'op_kernel/fconv_bias.h').read_text() + (root/'op_kernel/fconv_output_init.h').read_text() +
        helpers + wrapper + body + '\n}\n' + main)
    subprocess.run(['g++','-std=c++17','-O1','-Wall','-Wextra','-fsanitize=address,undefined',
                    '-fno-omit-frame-pointer',str(path/'test.cpp'),'-o',str(path/'test')],check=True)
    subprocess.run([str(path/'test')],check=True,env={**os.environ,'ASAN_OPTIONS':'detect_leaks=0'},timeout=180)
