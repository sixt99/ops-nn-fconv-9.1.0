"""Execute production Gather tile planning with host capacity/override checks."""
from pathlib import Path
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parents[1] / 'op_host/fconv_tiling.cpp'
source = SOURCE.read_text()
override = source[source.index('uint32_t GetPreprocessTile('):source.index('\nint64_t GetShapeElementCount')]
start = source.index('        const uint64_t weightTaps =')
end = source.index('        if (std::getenv("FCONV_PREPROCESS_REPORT")', start)
planning = source[start:end]
program = r'''
#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <iostream>
namespace ge { constexpr bool GRAPH_FAILED=false; }
#define OP_LOGE(...) ((void)0)
#define OP_CHECK_IF(condition, log, action) do {if(condition){log;action;}} while(false)
struct Tiles {
    uint64_t Kd=3, Kh=3, Kw=3, Cin=1024, Cout=1024, ubBytes=196608;
    uint32_t weightTransposeChannelTile=0;
};
''' + override + '\nbool Plan(Tiles& tilingData, uint64_t elementBytes){\n' + planning + r'''
return true;
}
int main(){
    unsigned cases=0;
    for(uint64_t bytes:{2,4})for(uint64_t ub:{65536,196608,262144})
    for(uint64_t kd:{1,3,7})for(uint64_t kh:{1,3,7})
    for(uint64_t cin:{32,96,160,256,1024})for(uint64_t cout:{16,96,160,1024}){
        Tiles t; t.Kd=kd;t.Kh=kh;t.Cin=cin;t.Cout=cout;t.ubBytes=ub;
        assert(Plan(t,bytes));
        uint64_t tile=t.weightTransposeChannelTile, taps=kd*kh*3;
        assert(tile>0 && tile%16==0 && tile<=4080 && tile<=cin*cout);
        assert(tile*(4*taps*bytes+4)<=ub);
        assert(tile<=255*(256/bytes));
        ++cases;
    }
    Tiles half;assert(Plan(half,2) && half.weightTransposeChannelTile==880);
    Tiles fp32;assert(Plan(fp32,4) && fp32.weightTransposeChannelTile==448);
    for(const char* value:{"128","256","16"}){
        setenv("FCONV_TRANSPOSE_CHANNEL_TILE",value,1);
        Tiles t;assert(Plan(t,4));assert(t.weightTransposeChannelTile==std::strtoul(value,nullptr,10));
    }
    for(const char* value:{"0","-1","17","512","garbage","128x"}){
        setenv("FCONV_TRANSPOSE_CHANNEL_TILE",value,1);
        Tiles t;assert(Plan(t,4) && t.weightTransposeChannelTile==448);
    }
    unsetenv("FCONV_TRANSPOSE_CHANNEL_TILE");
    Tiles tiny;tiny.ubBytes=32;assert(!Plan(tiny,4));
    Tiles huge;huge.Kd=4096;assert(!Plan(huge,2));
    std::cout<<"PASS: "<<cases<<" production tile plans, dtype defaults, capacity rejection, and overrides\n";
}
'''
with tempfile.TemporaryDirectory(prefix='fconv_gather_tiling_') as tmp:
    root=Path(tmp)
    (root/'test.cpp').write_text(program)
    subprocess.run(['g++','-std=c++17','-O1','-Wall','-Wextra',str(root/'test.cpp'),'-o',str(root/'test')],check=True)
    subprocess.run([str(root/'test')],check=True)
