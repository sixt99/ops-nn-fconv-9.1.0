"""Compile/run the actual standalone example with host ACL API stubs.

Checks CLI parsing, bias dtype/layout/values, and equivalent bias values sent to
native and Fconv. Does not validate device convolution arithmetic or timings.
"""
from pathlib import Path
import os
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
stub = r'''
#pragma once
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <limits>
using aclError=int; using aclnnStatus=int; using aclrtStream=void*; using aclrtEvent=void*;
enum aclDataType {ACL_FLOAT,ACL_FLOAT16,ACL_BF16};
enum aclFormat {ACL_FORMAT_NCDHW,ACL_FORMAT_ND};
constexpr int ACL_SUCCESS=0,ACL_ERROR_INTERNAL_ERROR=1,ACL_MEM_MALLOC_HUGE_FIRST=0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE=0,ACL_MEMCPY_DEVICE_TO_HOST=1,ACL_EVENT_TIME_LINE=0;
struct aclTensor {std::vector<int64_t> shape; aclDataType dtype; aclFormat format; void* data;};
struct aclIntArray {std::vector<int64_t> values;};
struct aclOpExecutor {aclTensor* output; aclTensor* bias; aclTensor* input=nullptr; std::vector<int64_t> permutation;};
inline aclTensor* lastFconvBias=nullptr;
inline int aclInit(void*) {return 0;} inline int aclFinalize() {return 0;}
inline int aclrtSetDevice(int) {return 0;} inline int aclrtResetDevice(int) {return 0;}
inline int aclrtCreateStream(aclrtStream* s) {*s=nullptr;return 0;}
inline int aclrtDestroyStream(aclrtStream) {return 0;}
inline int aclrtSynchronizeStream(aclrtStream) {return 0;}
inline int aclrtMalloc(void** p,size_t n,int) {*p=std::malloc(n);assert(*p);return 0;}
inline int aclrtFree(void* p) {std::free(p);return 0;}
inline int aclrtMemcpy(void* dst,size_t capacity,const void* src,size_t n,int) {assert(n<=capacity);std::memcpy(dst,src,n);return 0;}
inline int aclrtCreateEventWithFlag(aclrtEvent* e,int) {*e=nullptr;return 0;}
inline int aclrtRecordEvent(aclrtEvent,aclrtStream) {return 0;}
inline int aclrtDestroyEvent(aclrtEvent) {return 0;}
inline int aclrtEventElapsedTime(float* n,aclrtEvent,aclrtEvent) {*n=1;return 0;}
inline uint16_t aclFloatToFloat16(float f) {_Float16 h=static_cast<_Float16>(f);uint16_t b;std::memcpy(&b,&h,2);return b;}
inline float aclFloat16ToFloat(uint16_t b) {_Float16 h;std::memcpy(&h,&b,2);return h;}
inline aclTensor* aclCreateTensor(const int64_t* shape,size_t rank,aclDataType dtype,const int64_t*,int,
                                 aclFormat format,const int64_t*,size_t,void* data) {
    return new aclTensor{{shape,shape+rank},dtype,format,data};
}
inline int aclDestroyTensor(const aclTensor* p) {delete p;return 0;}
inline aclIntArray* aclCreateIntArray(const int64_t* dims,size_t count) {return new aclIntArray{{dims,dims+count}};}
inline int aclDestroyIntArray(const aclIntArray* p) {delete p;return 0;}
inline int aclnnPermuteGetWorkspaceSize(const aclTensor* in,const aclIntArray* dims,aclTensor* out,
                                       uint64_t* size,aclOpExecutor** executor) {
    assert(in->shape.size()==dims->values.size() && in->shape.size()==out->shape.size());
    for(size_t i=0;i<in->shape.size();++i)assert(out->shape[i]==in->shape[dims->values[i]]);
    *size=0;*executor=new aclOpExecutor{out,nullptr,const_cast<aclTensor*>(in),dims->values};return 0;
}
inline int aclnnPermute(void*,uint64_t,aclOpExecutor* e,aclrtStream) {
    size_t count=1;for(auto d:e->output->shape)count*=d;
    const size_t bytes=e->output->dtype==ACL_FLOAT?4:2;
    for(size_t out=0;out<count;++out) {
        size_t rest=out;std::vector<size_t> coord(e->input->shape.size());
        for(size_t j=coord.size();j-->0;) {coord[e->permutation[j]]=rest%e->output->shape[j];rest/=e->output->shape[j];}
        size_t in=0;for(size_t j=0;j<coord.size();++j)in=in*e->input->shape[j]+coord[j];
        std::memcpy(static_cast<char*>(e->output->data)+out*bytes,static_cast<char*>(e->input->data)+in*bytes,bytes);
    }
    if(e->permutation==std::vector<int64_t>{0,2,5,1,3,4})
        for(size_t i=0;i<count;++i)assert(static_cast<uint16_t*>(e->output->data)[i]==i%997);
    delete e;return 0;
}
inline float readBias(aclTensor* bias,int64_t c) {
    if(bias->dtype==ACL_FLOAT)return static_cast<float*>(bias->data)[c];
    uint16_t bits=static_cast<uint16_t*>(bias->data)[c];
    if(bias->dtype==ACL_FLOAT16)return aclFloat16ToFloat(bits);
    uint32_t full=uint32_t(bits)<<16;float value;std::memcpy(&value,&full,4);return value;
}
inline void checkBias(aclTensor* bias,aclTensor* weight) {
    if(!bias)return;
    assert((bias->dtype==ACL_FLOAT || bias->dtype==weight->dtype) && bias->format==ACL_FORMAT_ND);
    assert(bias->shape.size()==1 && bias->shape[0]==weight->shape[0]);
    for(int64_t c=0;c<bias->shape[0];++c)
        assert(readBias(bias,c)==(int(c%17)-8)/8.f);
}
inline int aclnnFconvGetWorkspaceSize(aclTensor*,aclTensor* weight,aclTensor* bias,aclTensor* output,
                                     uint64_t* size,aclOpExecutor** executor) {
    checkBias(bias,weight);lastFconvBias=bias;
    static aclOpExecutor e;e={output,bias};*executor=&e;*size=0;return 0;
}
inline int aclnnConvolutionGetWorkspaceSize(aclTensor*,aclTensor* weight,aclTensor* bias,
        aclIntArray*,aclIntArray*,aclIntArray*,bool,aclIntArray*,int,aclTensor* output,int8_t,
        uint64_t* size,aclOpExecutor** executor) {
    assert(bool(bias)==bool(lastFconvBias));
    if(bias) {
        assert(bias->dtype==ACL_FLOAT);
        for(int64_t c=0;c<bias->shape[0];++c) assert(readBias(bias,c)==readBias(lastFconvBias,c));
    }
    checkBias(bias,weight);
    static aclOpExecutor e;e={output,bias};*executor=&e;*size=0;return 0;
}
inline int execute(aclOpExecutor* e) {
    int64_t spatial=e->output->shape[2]*e->output->shape[3]*e->output->shape[4];
    int64_t count=e->output->shape[0]*e->output->shape[1]*spatial;
    for(int64_t i=0;i<count;++i) {
        float value=e->bias?readBias(e->bias,i/spatial%e->output->shape[1]):0;
        if(e->output->dtype==ACL_FLOAT)static_cast<float*>(e->output->data)[i]=value;
        else {
            uint16_t bits;
            if(e->output->dtype==ACL_FLOAT16)bits=aclFloatToFloat16(value);
            else {uint32_t b;std::memcpy(&b,&value,4);bits=b>>16;}
            static_cast<uint16_t*>(e->output->data)[i]=bits;
        }
    }
    return 0;
}
inline int aclnnFconv(void*,uint64_t,aclOpExecutor* e,aclrtStream) {return execute(e);}
inline int aclnnConvolution(void*,uint64_t,aclOpExecutor* e,aclrtStream) {
    int result=execute(e);
    const char* bad=std::getenv("FCONV_TEST_BAD_BASELINE");
    if(bad && e->output->dtype==ACL_FLOAT)
        static_cast<float*>(e->output->data)[0]=std::strcmp(bad,"nan")==0?std::numeric_limits<float>::quiet_NaN():100;
    return result;
}
'''
with tempfile.TemporaryDirectory(prefix='fconv_example_bias_') as tmp:
    folder=Path(tmp)
    for name in ('acl/acl.h','aclnnop/aclnn_convolution.h','aclnnop/aclnn_permute.h','aclnn_fconv.h','mstx/ms_tools_ext.h'):
        header=folder/name
        header.parent.mkdir(parents=True,exist_ok=True)
        header.write_text(stub if name=='acl/acl.h' else '#include "acl/acl.h"\n')
    executable=folder/'example'
    subprocess.run(['g++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-omit-frame-pointer',
                    '-I',str(folder),str(root/'examples/test_aclnn_fconv.cpp'),'-o',str(executable)],check=True)
    env={**os.environ,'ASAN_OPTIONS':'detect_leaks=0'}
    plugin=folder/'catlass_stub.cpp'
    plugin.write_text(r'''
#include "acl/acl.h"
#include <iostream>
#include <random>
extern "C" int FconvCatlassLaunch(const int64_t* x,const int64_t* w,void* input,void* weight,
                                  void* output,void* bias,int dtype,aclrtStream) {
    assert(dtype==ACL_BF16 || dtype==ACL_FLOAT16);
    assert(input && weight && output);
    if(std::getenv("FCONV_TEST_CATLASS_FAIL"))return 12345;
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    auto encode=[&](float value) {
        if(dtype==ACL_FLOAT16)return aclFloatToFloat16(value);
        uint32_t bits;std::memcpy(&bits,&value,4);bits+=0x7fff+((bits>>16)&1);
        return static_cast<uint16_t>(bits>>16);
    };
    // Independently verify the actual NCDHW -> NDC1HWC0 packing.
    for(int64_t n=0;n<x[0];++n)for(int64_t c=0;c<x[1];++c)
      for(int64_t d=0;d<x[2];++d)for(int64_t h=0;h<x[3];++h)for(int64_t v=0;v<x[4];++v) {
        size_t offset=(((((n*x[2]+d)*(x[1]/16)+c/16)*x[3]+h)*x[4]+v)*16+c%16);
        assert(static_cast<uint16_t*>(input)[offset]==encode(dist(gen)));
    }
    // OIDHW -> (Kd,Ci1,Kh,Kw,Co1,16,16) packing.
    for(int64_t co=0;co<w[0];++co)for(int64_t ci=0;ci<w[1];++ci)
      for(int64_t d=0;d<w[2];++d)for(int64_t h=0;h<w[3];++h)for(int64_t v=0;v<w[4];++v) {
        size_t offset=((((((d*(w[1]/16)+ci/16)*w[3]+h)*w[4]+v)*(w[0]/16)+co/16)*16+co%16)*16+ci%16);
        assert(static_cast<uint16_t*>(weight)[offset]==encode(dist(gen)));
    }
    if(bias)for(int64_t c=0;c<w[0];++c) {
        float value=dtype==ACL_BF16?static_cast<float*>(bias)[c]:aclFloat16ToFloat(static_cast<uint16_t*>(bias)[c]);
        assert(value==(int(c%17)-8)/8.f);
    }
    const int64_t D=x[2]-w[2]+1,H=x[3]-w[3]+1,W=x[4]-w[4]+1;
    for(int64_t n=0;n<x[0];++n)for(int64_t c=0;c<w[0];++c)
      for(int64_t d=0;d<D;++d)for(int64_t h=0;h<H;++h)for(int64_t v=0;v<W;++v) {
        size_t logical=((((n*w[0]+c)*D+d)*H+h)*W+v);
        size_t packed=(((((n*D+d)*(w[0]/16)+c/16)*H+h)*W+v)*16+c%16);
        static_cast<uint16_t*>(output)[packed]=logical%997;
    }
    std::cout << "CATLASS_TEST bias=" << bool(bias) << " dtype=" << dtype << "\n";
    return 0;
}
''')
    library=folder/'libfconv_catlass.so'
    subprocess.run(['g++','-std=c++17','-shared','-fPIC','-I',str(folder),str(plugin),'-o',str(library)],check=True)
    catlass_env={**env,'FCONV_CATLASS_LIBRARY':str(library)}
    catlass_count=0
    for dtype in ('bf16','fp16','fp32'):
        for flag in ('--bias','--no-bias'):
            result=subprocess.run([str(executable),'1,32,3,3,18','16,32,3,3,3','1,16,1,1,16',
                                   dtype,flag,'--catlass'],env=catlass_env,text=True,capture_output=True)
            assert result.returncode==0,result.stdout+result.stderr
            if dtype=='fp32':
                assert 'CATLASS FP32 is not available.' in result.stdout
                assert 'CATLASS time:' not in result.stdout
            else:
                assert result.stdout.count(f'CATLASS_TEST bias={int(flag=="--bias")}')==3,result.stdout
                assert 'CATLASS time: 1 ms' in result.stdout
                assert 'CATLASS TFLOP/s:' in result.stdout
                assert 'includes input/weight packing and output unpacking' in result.stdout
            catlass_count+=1
    result=subprocess.run([str(executable),'1,32,1,1,16','16,32,1,1,1','1,16,1,1,16',
                           'bf16','--catlass'],env={**env,'FCONV_CATLASS_LIBRARY':str(folder/'missing.so')},
                          text=True,capture_output=True)
    assert result.returncode==500001%256 and 'CATLASS failed:' in result.stdout,result.stdout+result.stderr
    assert 'Native convolution time:' in result.stdout and 'Fconv time:' in result.stdout
    result=subprocess.run([str(executable),'1,32,3,3,18','16,32,3,3,3','1,16,1,1,16',
                           'bf16','--catlass'],env={**catlass_env,'FCONV_TEST_CATLASS_FAIL':'1'},
                          text=True,capture_output=True)
    assert result.returncode==500001%256 and 'CATLASS launch failed: 12345' in result.stdout,result.stdout+result.stderr
    assert 'CATLASS time:' not in result.stdout
    result=subprocess.run([str(executable),'1,1,1,1,16','16,1,1,1,1','1,16,1,1,16',
                           'fp16','--catlass'],env=catlass_env,text=True,capture_output=True)
    assert result.returncode==0 and 'CATLASS skipped: Cin and Cout' in result.stdout,result.stdout+result.stderr
    count=0
    for shapes in [('1,32,1,1,16','16,32,1,1,1','1,16,1,1,16'),
                   ('1,32,3,3,18','16,32,3,3,3','1,16,1,1,16')]:
        for dtype in ('fp32','fp16','bf16'):
            for flags in ([],['--no-bias'],['--bias'],['--bias','--bias-dtype=fp32'],['--bias','--bias-dtype=matching'],['--bias','--zero-input']):
                result=subprocess.run([str(executable),*shapes,dtype,*flags],env=env,text=True,capture_output=True)
                assert result.returncode==0, result.stdout+result.stderr
                assert 'Correctness check PASSED' in result.stdout
                assert ('bias = yes' if '--bias' in flags else 'bias = no') in result.stdout
                if '--bias' in flags:
                    expected_dtype='fp32' if '--bias-dtype=fp32' in flags else dtype
                    assert f'bias dtype = {expected_dtype}' in result.stdout
                count+=1
    for bad in ('nan','finite'):
        result=subprocess.run([str(executable),'1,32,1,1,16','16,32,1,1,1','1,16,1,1,16','--bias'],
                              env={**env,'FCONV_TEST_BAD_BASELINE':bad},text=True,capture_output=True)
        assert result.returncode!=0 and 'Correctness check FAILED' in result.stdout
    for dtype in ('fp32','fp16','bf16'):
        for stage in ('input','weights','both'):
            result=subprocess.run([str(executable),'1,32,3,3,18','16,32,3,3,3','1,16,1,1,16',
                                   dtype,f'--preprocess-only={stage}'],
                                  env={**env,'FCONV_TEST_BAD_BASELINE':'nan'},text=True,capture_output=True)
            assert result.returncode==0, result.stdout+result.stderr
            assert f'Fconv preprocessing stage: {stage}' in result.stdout
            assert 'Fconv preprocessing time: 1 ms' in result.stdout
            assert 'TFLOP/s' not in result.stdout and 'Correctness check' not in result.stdout
            assert 'Native convolution time' not in result.stdout
            count+=1
    for flags in (['--bias','--no-bias'],['--unknown'],['1,2','1,2'],['--preprocess-only=unknown'],
                  ['--catlass','--preprocess-only=both']):
        result=subprocess.run([str(executable),*flags],env=env,capture_output=True)
        assert result.returncode!=0
    result=subprocess.run([str(executable),'--help'],env=env,text=True,capture_output=True)
    assert result.returncode==0 and '--bias|--no-bias' in result.stdout
print(f'PASS: {count} example runs plus {catlass_count} CATLASS flag/bias/dtype cases, missing-plugin and unaligned-shape handling; host stubs only, no device arithmetic/timing validation')
