"""Compile/run the actual standalone example with host ACL API stubs.

Checks CLI parsing, bias dtype/layout/values, and equivalent bias values sent to
conv3d_ops_nn and Fconv. Does not validate device convolution arithmetic or timings.
"""
from pathlib import Path
import os
import subprocess
import tempfile
import re
import math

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
inline int aclInit(void*) {return std::getenv("FCONV_TEST_STOP_BEFORE_ALLOCATION")?1:0;}
inline int aclFinalize() {setenv("FCONV_TEST_ACL_FINALIZED","1",1);return 0;}
inline int aclrtSetDevice(int) {return 0;} inline int aclrtResetDevice(int) {return 0;}
inline int aclrtCreateStream(aclrtStream* s) {*s=nullptr;return 0;}
inline int aclrtDestroyStream(aclrtStream) {return 0;}
inline int aclrtSynchronizeStream(aclrtStream) {return 0;}
inline int aclrtMalloc(void** p,size_t n,int) {*p=std::malloc(n);assert(*p);return 0;}
inline int aclrtFree(void* p) {std::free(p);return 0;}
inline int aclrtMemcpy(void* dst,size_t capacity,const void* src,size_t n,int) {assert(n<=capacity);std::memcpy(dst,src,n);return 0;}
inline int aclrtMemset(void* dst,size_t capacity,int value,size_t n) {assert(n<=capacity);std::memset(dst,value,n);return 0;}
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
    for name in ('acl/acl.h','aclnnop/aclnn_convolution.h','aclnn_fconv.h'):
        header=folder/name
        header.parent.mkdir(parents=True,exist_ok=True)
        header.write_text(stub if name=='acl/acl.h' else '#include "acl/acl.h"\n')
    executable=folder/'example'
    subprocess.run(['g++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-omit-frame-pointer',
                    '-I',str(folder),str(root/'examples/test_aclnn_fconv.cpp'),'-o',str(executable)],check=True)
    env={**os.environ,'ASAN_OPTIONS':'detect_leaks=0'}
    # Inspect defaults before allocating the multi-gigabyte large case.
    result=subprocess.run([str(executable)],
                          env={**env,'FCONV_TEST_STOP_BEFORE_ALLOCATION':'1'},text=True,capture_output=True)
    assert result.returncode!=0
    for line in ('shapeInput  = {1, 1024, 20, 42, 130}',
                 'shapeWeight = {2048, 1024, 3, 3, 3}',
                 'shapeResult = {1, 2048, 18, 40, 128}',
                 'dtype = fp32', 'bias = yes', 'bias dtype = fp32'):
        assert line in result.stdout,result.stdout+result.stderr
    count=0
    for shapes in [('1,32,1,1,16','16,32,1,1,1','1,16,1,1,16'),
                   ('1,32,3,3,18','16,32,3,3,3','1,16,1,1,16')]:
        for dtype in ('fp32','fp16','bf16'):
            for flags in ([],['--no-bias'],['--bias'],['--bias','--bias-dtype=fp32'],['--bias','--bias-dtype=matching'],['--bias','--zero-input']):
                result=subprocess.run([str(executable),*shapes,dtype,*flags],env=env,text=True,capture_output=True)
                assert result.returncode==0, result.stdout+result.stderr
                assert 'Fconv error statistics:' in result.stdout
                assert 'mean abs error=0, variance abs error=0' in result.stdout
                assert 'PASSED' not in result.stdout and 'FAILED' not in result.stdout
                assert 'aclnnFconvTest failed' not in result.stdout
                assert result.stdout.index('\nconv3d_ops_nn\n') < result.stdout.index('\nFconv\n')
                assert ('bias = no' if '--no-bias' in flags else 'bias = yes') in result.stdout
                if '--no-bias' not in flags:
                    expected_dtype='fp32' if '--bias-dtype=fp32' in flags else dtype
                    assert f'bias dtype = {expected_dtype}' in result.stdout
                count+=1
    for bad in ('nan','finite'):
        result=subprocess.run([str(executable),'1,32,1,1,16','16,32,1,1,1','1,16,1,1,16','--bias'],
                              env={**env,'FCONV_TEST_BAD_BASELINE':bad},text=True,capture_output=True)
        assert result.returncode==0 and 'Fconv error statistics:' in result.stdout
        assert ('nonfinite errors=1' if bad=='nan' else 'nonfinite errors=0') in result.stdout
    for dtype in ('fp32','fp16','bf16'):
        for stage in ('input','weights','both'):
            result=subprocess.run([str(executable),'1,32,3,3,18','16,32,3,3,3','1,16,1,1,16',
                                   dtype,f'--preprocess-only={stage}'],
                                  env={**env,'FCONV_TEST_BAD_BASELINE':'nan'},text=True,capture_output=True)
            assert result.returncode==0, result.stdout+result.stderr
            assert f'Fconv preprocessing stage: {stage}' in result.stdout
            assert 'Fconv preprocessing time: 1 ms' in result.stdout
            assert 'TFLOP/s' not in result.stdout and 'Fconv error statistics:' not in result.stdout
            assert 'conv3d_ops_nn time' not in result.stdout
            count+=1
    for flags in (['--bias','--no-bias'],['--unknown'],['1,2','1,2'],['--preprocess-only=unknown'],
                  ['--conv3d_catlass'], ['--conv3d_ascendc'], ['--conv3d_flaggems']):
        result=subprocess.run([str(executable),*flags],env=env,capture_output=True)
        assert result.returncode!=0
    result=subprocess.run([str(executable),'--help'],env=env,text=True,capture_output=True)
    assert result.returncode==0 and '--bias|--no-bias' in result.stdout
print(f'PASS: {count} Fconv/ops-nn example cases, error statistics and CLI checks (host stubs only)')
