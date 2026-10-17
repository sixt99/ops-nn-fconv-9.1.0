"""Exercise runtime bias storage selection without optional-input dtype macros.

Runs the actual GM initialization helper under ASan/UBSan. A forced FP32
interpretation of matching 16-bit bias must fail, reproducing the unsafe read.
This models host memory operations, not device instructions or binary dispatch.
"""
from pathlib import Path
import os
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
stub = (root / 'tests/bias_host_stub.h').read_text()
helper = (root / 'op_kernel/fconv_output_init.h').read_text()
main = r'''
template<class Out, class Bias> void check(int spatial, int workers) {
    constexpr int channels=17;
    std::vector<Bias> bias(channels);
    for(int c=0;c<channels;++c) bias[c]=Bias((c-8)/8.0f+0.000123f);
    std::vector<Out> output(channels*spatial,Out(-99.0f));
    for(int worker=0;worker<workers;++worker) {
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECIN> buffer;
        pipe.InitBuffer(buffer,4096*sizeof(Out));
        AscendC::GlobalTensor<Out> outGm{output.data(),output.size()};
        FconvInitOutputBiasFromStorage(buffer.Get<Out>(),outGm,bias.data(),
            std::is_same<Bias,float>::value,channels,spatial,worker,workers);
    }
    for(int c=0;c<channels;++c) for(int p=0;p<spatial;++p)
        assert(float(output[c*spatial+p])==float(Out(bias[c])));
    for(auto& family:AscendC::tokens) for(unsigned token:family) assert(token==0);
}
int main() {
    AscendC::l1Capacity=512*1024;
    for(int spatial:{16,4112,92160}) for(int workers:{1,3,40}) {
        check<half,half>(spatial,workers);
        check<bfloat16_t,bfloat16_t>(spatial,workers);
        check<half,float>(spatial,workers);
        check<bfloat16_t,float>(spatial,workers);
        check<float,float>(spatial,workers);
    }
}
'''
with tempfile.TemporaryDirectory(prefix='fconv_bias_storage_') as tmp:
    path=Path(tmp)
    cpp=path/'check.cpp'
    exe=path/'check'
    env={**os.environ,'ASAN_OPTIONS':'detect_leaks=0'}
    def build(source):
        cpp.write_text(stub+source+main)
        subprocess.run(['g++','-std=c++17','-O1','-fsanitize=address,undefined',
                        '-fno-omit-frame-pointer',str(cpp),'-o',str(exe)],check=True)
    build(helper)
    subprocess.run([str(exe)],check=True,env=env)
    print('PASS: 45 runtime bias storage cases: five dtype pairs, chunk tails, 92160 positions, 1/3/40 workers')
    # The old unsafe interpretation must not accidentally pass this regression.
    build(helper.replace('if (biasIsFp32)', 'if (true)'))
    bad=subprocess.run([str(exe)],capture_output=True,text=True,env=env)
    assert bad.returncode!=0 and 'AddressSanitizer: heap-buffer-overflow' in bad.stderr,bad.stdout+bad.stderr
    print('PASS: regression detects FP16 allocation incorrectly read as FP32')
