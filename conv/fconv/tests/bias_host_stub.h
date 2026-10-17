#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <type_traits>
#include <vector>
#define __gm__
using GM_ADDR = void*;
#define __aicore__
constexpr int PIPE_M = 0;
constexpr int PIPE_ALL = 1;
constexpr int PIPE_MTE2 = 2;
using half = _Float16;
struct bfloat16_t {
    uint16_t bits = 0;
    bfloat16_t() = default;
    bfloat16_t(float value)
    {
        uint32_t u;
        std::memcpy(&u, &value, 4);
        u += 0x7fff + ((u >> 16) & 1);
        bits = u >> 16;
    }
    operator float() const
    {
        uint32_t u = uint32_t(bits) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
};
enum class QuantMode_t { NoQuant, F322BF16, F322F16 };
namespace AscendC {
inline bfloat16_t Cast(float value) { return bfloat16_t(value); }
inline int64_t workerId = 0, blocks = 1;
inline unsigned fixCount = 0, rowCopies = 0, fullCopies = 0, aCopies = 0;
inline uint64_t l1Capacity = 0, l0cCapacity = 0;
inline bool atomic = false;
// Record A1 operations from the actual kernel to check refill issue order.
inline const void* a1Storage = nullptr;
inline unsigned a1SlotElements = 0;
struct A1Operation { char kind; unsigned slot; };
inline std::vector<A1Operation> a1Operations;
inline int64_t GetBlockIdx() { return workerId; }
inline int64_t GetBlockNum() { return blocks; }
enum class TPosition { GM, A1, B1, A2, B2, CO1, VECIN };
enum class Hardware { L0A, L0B, L0C };
enum class HardEvent { MTE2_MTE1, MTE1_MTE2, MTE1_M, M_MTE1, M_FIX, FIX_M, FIX_S, M_S, MTE2_V, V_MTE3, MTE3_MTE2, MTE3_S, MTE3_V };
using TEventID = unsigned;
inline unsigned tokens[13][16]{}, allocated[13]{};
// Logical clocks model cross-pipeline ordering without treating C++ issue
// order as completion order. Track MTE2, MTE1, Cube and Scalar independently.
inline unsigned pipelineClock[4][4]{}, eventClock[13][16][4]{};
inline unsigned a1LastRead[3]{}, a1LastWrite[3]{};
inline unsigned a1DependencyChecks = 0;
template <HardEvent E>
constexpr int eventSource()
{
    if constexpr (E == HardEvent::MTE2_MTE1) return 0;
    if constexpr (E == HardEvent::MTE1_MTE2 || E == HardEvent::MTE1_M) return 1;
    if constexpr (E == HardEvent::M_MTE1 || E == HardEvent::M_S) return 2;
    return -1;
}
template <HardEvent E>
constexpr int eventDestination()
{
    if constexpr (E == HardEvent::MTE1_MTE2) return 0;
    if constexpr (E == HardEvent::MTE2_MTE1 || E == HardEvent::M_MTE1) return 1;
    if constexpr (E == HardEvent::MTE1_M) return 2;
    if constexpr (E == HardEvent::M_S) return 3;
    return -1;
}
template <HardEvent E>
void SetFlag(unsigned id)
{
    auto& t = tokens[int(E)][id];
    assert(!t);
    ++t;
    constexpr int source = eventSource<E>();
    if constexpr (source >= 0) {
        ++pipelineClock[source][source];
        std::copy(pipelineClock[source], pipelineClock[source] + 4, eventClock[int(E)][id]);
    }
}
template <HardEvent E>
void WaitFlag(unsigned id)
{
    auto& t = tokens[int(E)][id];
    assert(t == 1);
    --t;
    constexpr int destination = eventDestination<E>();
    if constexpr (destination >= 0) {
        for (int p = 0; p < 4; ++p)
            pipelineClock[destination][p] =
                std::max(pipelineClock[destination][p], eventClock[int(E)][id][p]);
    }
}
template <int P>
void PipeBarrier()
{
    if constexpr (P == PIPE_ALL) {
        for (unsigned j = 0; j < 4; ++j) {
            unsigned latest = 0;
            for (unsigned i = 0; i < 4; ++i) latest = std::max(latest, pipelineClock[i][j]);
            for (unsigned i = 0; i < 4; ++i) pipelineClock[i][j] = latest;
        }
    }
}
inline bool hf32Enabled = false, biasInFlight = false;
inline void SetHF32Mode(bool enabled)
{
    if (biasInFlight) {
        assert(pipelineClock[3][2] >= pipelineClock[2][2]);
        biasInFlight = false;
    }
    hf32Enabled = enabled;
}
template <class T>
void SetAtomicAdd()
{
    atomic = true;
}
inline void SetAtomicNone() { atomic = false; }
template <class T>
struct LocalTensor {
    std::shared_ptr<std::vector<T>> storage;
    size_t offset = 0;
    std::shared_ptr<void> owner;
    T* alias = nullptr;
    size_t aliasSize = 0;
    TPosition position = TPosition::A1;
    size_t size() const { return alias ? aliasSize : storage->size(); }
    LocalTensor operator[](size_t i) const
    {
        assert(offset + i < size());
        auto result = *this;
        result.offset += i;
        return result;
    }
    T& at(size_t i) const
    {
        assert(offset + i < size());
        return alias ? alias[offset + i] : (*storage)[offset + i];
    }
    template<class U> LocalTensor<U> ReinterpretCast() const
    {
        assert(offset * sizeof(T) % sizeof(U) == 0);
        auto keepAlive = alias ? owner : std::shared_ptr<void>(storage);
        auto ptr = reinterpret_cast<U*>(alias ? alias : storage->data());
        return {nullptr, offset * sizeof(T) / sizeof(U), keepAlive, ptr,
            size() * sizeof(T) / sizeof(U), position};
    }
};
template <class T>
struct GlobalTensor {
    T* data = nullptr;
    size_t size = 0;
    GlobalTensor operator[](size_t i) const
    {
        assert(i < size);
        return {data + i, size - i};
    }
    void SetGlobalBuffer(T* p, size_t n) { data=p; size=n; }
    T GetValue(size_t i) const { return at(i); }
    T& at(size_t i) const
    {
        assert(i < size);
        return data[i];
    }
};
template <TPosition P, unsigned D>
struct TQue {
    unsigned bytes = 0;
    template <class T>
    LocalTensor<T> AllocTensor()
    {
        auto storage = std::make_shared<std::vector<T>>(bytes / sizeof(T));
        if constexpr (P == TPosition::A1) {
            a1Storage = storage.get();
            a1SlotElements = bytes / sizeof(T) / 3;
        }
        return {storage, 0, {}, nullptr, 0, P};
    }
};
template <TPosition P>
struct TBuf {
    unsigned bytes = 0;
    template <class T> LocalTensor<T> Get() {
        return {std::make_shared<std::vector<T>>(bytes / sizeof(T)), 0, {}, nullptr, 0, P};
    }
};
struct TPipe {
    unsigned l1Bytes = 0;
    template <class Q>
    void InitBuffer(Q& q, unsigned count, unsigned bytes)
    {
        q.bytes = bytes;
        assert(count == 1);
        l1Bytes += bytes;
        assert(l1Bytes <= l1Capacity);
    }
    template <class Q> void InitBuffer(Q& q, unsigned bytes) { InitBuffer(q, 1, bytes); }
    template <HardEvent E>
    unsigned AllocEventID()
    {
        unsigned id = allocated[int(E)]++;
        assert(id < 8);
        return id;
    }
    template <HardEvent E>
    unsigned FetchEventID()
    {
        unsigned id = allocated[int(E)];
        assert(id < 8 && tokens[int(E)][id] == 0);
        return id;
    }
    template <HardEvent E>
    void ReleaseEventID(unsigned id)
    {
        assert(!tokens[int(E)][id]);
    }
};
template <Hardware H>
struct LocalMemAllocator {
    template <TPosition P, class T>
    LocalTensor<T> Alloc(unsigned n)
    {
        assert(n * sizeof(T) <= (H == Hardware::L0C ? l0cCapacity : 65536));
        return {std::make_shared<std::vector<T>>(n), 0, {}, nullptr, 0, P};
    }
};
struct DataCopyParams {
    uint16_t blockCount = 0, blockLen = 0, srcStride = 0, dstStride = 0;
};
struct DataCopyEnhancedParams {};
template <class T> struct InitConstValueParams {
    uint16_t repeatTimes, blockNum, dstGap;
    T initValue;
};
template <class T> void InitConstValue(LocalTensor<T> dst, InitConstValueParams<T> p) {
    if (dst.position == TPosition::A2 || dst.position == TPosition::B2) {
        // Scalar must have observed the last Cube user before scratch reuse.
        assert(pipelineClock[3][2] >= pipelineClock[2][2]);
        ++pipelineClock[1][1];
    }
    unsigned block = (dst.position == TPosition::A2 || dst.position == TPosition::B2) ? 512 : 32;
    for (unsigned i = 0; i < p.repeatTimes; ++i)
        for (unsigned j = 0; j < p.blockNum * block / sizeof(T); ++j)
            dst.at(i * (p.blockNum + p.dstGap) * block / sizeof(T) + j) = p.initValue;
}
struct Nd2NzParams {
    unsigned ndNum, nValue, dValue, srcNdMatrixStride, srcDValue, dstNzC0Stride, dstNzNStride, dstNzMatrixStride;
};
struct LoadData2DParams {
    uint16_t startIndex = 0, srcStride = 0, dstGap = 0;
    uint8_t repeatTimes = 0, sid = 0;
    bool ifTranspose = false;
    uint8_t addrMode = 0;
};
struct MmadParams {
    uint16_t m = 0, n = 0, k = 0;
    bool isBias = false, cmatrixInitVal = false;
};
struct FixpipeParamsV220 {
    uint16_t mSize = 0, nSize = 0;
    uint32_t srcStride = 0, dstStride = 0;
    QuantMode_t quantPre{};
    unsigned ndNum = 0;
};
constexpr int CFG_ROW_MAJOR = 0;
template <class T>
void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, const DataCopyParams& p)
{
    ++fullCopies;
    if (p.blockCount == 1)
        ++rowCopies;
    unsigned block = 32 / sizeof(T);
    for (unsigned b = 0; b < p.blockCount; ++b)
        for (unsigned j = 0; j < p.blockLen * block; ++j)
            dst.at(b * (p.blockLen + p.dstStride) * block + j) = src.at(b * (p.blockLen + p.srcStride) * block + j);
}
template <class T>
void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, const Nd2NzParams& p)
{
    if (dst.storage.get() == a1Storage) {
    ++aCopies;
    const unsigned slot = unsigned(dst.offset / a1SlotElements);
    // An asynchronous GM write must wait for the preceding MTE1 read.
    assert(pipelineClock[0][1] >= a1LastRead[slot]);
    a1LastWrite[slot] = ++pipelineClock[0][0];
    ++a1DependencyChecks;
    a1Operations.push_back({'C', slot});
    }
    assert(p.ndNum == 1 && p.dstNzNStride == 1 && p.dstNzC0Stride >= p.nValue);
    unsigned c0 = 32 / sizeof(T);
    for (unsigned m = 0; m < p.nValue; ++m)
        for (unsigned k = 0; k < p.dValue; ++k)
            dst.at((k / c0) * p.dstNzC0Stride * c0 + m * c0 + k % c0) = src.at(m * p.srcDValue + k);
}
inline void DataCopy(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t count)
{
    assert(count % 8 == 0 && count <= 4096);
    for (unsigned i = 0; i < count; ++i) dst.at(i) = src.at(i);
}
template <class T>
inline void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t count)
{
    assert(count % (32 / sizeof(T)) == 0 && count <= 4096);
    for (unsigned i = 0; i < count; ++i) dst.at(i) = src.at(i);
}
template <class T>
inline void Duplicate(LocalTensor<T> dst, T value, uint32_t count)
{
    assert(count <= 4096);
    for (uint32_t i=0; i<count; ++i) dst.at(i)=value;
}
inline void Adds(LocalTensor<float> dst, LocalTensor<float> src, float bias, uint32_t count)
{
    for (unsigned i = 0; i < count; ++i) dst.at(i) = src.at(i) + bias;
}
template <class T>
void LoadData(LocalTensor<T> dst, LocalTensor<T> src, const LoadData2DParams& p)
{
    ++pipelineClock[1][1];
    if (src.storage.get() == a1Storage) {
        const unsigned slot = unsigned(src.offset / a1SlotElements);
        // C++ issue order alone cannot make an MTE2 write visible to MTE1.
        assert(pipelineClock[1][0] >= a1LastWrite[slot]);
        a1LastRead[slot] = ++pipelineClock[1][1];
        ++a1DependencyChecks;
        a1Operations.push_back({'R', slot});
    }
    assert(!p.ifTranspose && !p.addrMode);
    const unsigned fractal = 16 * 32 / sizeof(T);
    for (unsigned r = 0; r < p.repeatTimes; ++r)
        for (unsigned j = 0; j < fractal; ++j)
            dst.at(r * (1 + p.dstGap) * fractal + j) = src.at((p.startIndex + r * p.srcStride) * fractal + j);
}
template <class T>
void Mmad(LocalTensor<float> dst, LocalTensor<T> a, LocalTensor<T> b, const MmadParams& p)
{
    assert(p.m % 16 == 0 && p.n % 16 == 0 && p.k % (32 / sizeof(T)) == 0);
    if (p.k == 8) {
        assert((std::is_same<T, float>::value) && !hf32Enabled);
        assert(pipelineClock[2][1] >= pipelineClock[1][1]);
        assert(pipelineClock[3][2] >= pipelineClock[2][2]);
        biasInFlight = true;
    }
    ++pipelineClock[2][2];
    unsigned c0 = 32 / sizeof(T);
    for (unsigned m = 0; m < p.m; ++m)
        for (unsigned n = 0; n < p.n; ++n) {
            size_t ci = (n / 16) * p.m * 16 + (m / 16) * 256 + (m % 16) * 16 + n % 16;
            float value = p.cmatrixInitVal ? 0 : dst.at(ci);
            for (unsigned k = 0; k < p.k; ++k) {
                size_t ai = (m / 16) * 16 * p.k + (k / c0) * 16 * c0 + (m % 16) * c0 + k % c0;
                size_t bi = (k / c0) * p.n * c0 + (n / 16) * 16 * c0 + (n % 16) * c0 + k % c0;
                value += float(a.at(ai)) * float(b.at(bi));
            }
            dst.at(ci) = value;
        }
}
template <class T, class S, int>
void Fixpipe(GlobalTensor<T> dst, LocalTensor<S> src, const FixpipeParamsV220& p)
{
    assert(p.ndNum == 1 && p.srcStride == (p.mSize + 15u) / 16u * 16u);
    if constexpr (std::is_same<T, float>::value)
        assert(p.quantPre == QuantMode_t::NoQuant);
    else if constexpr (std::is_same<T, bfloat16_t>::value)
        assert(p.quantPre == QuantMode_t::F322BF16);
    else
        assert(p.quantPre == QuantMode_t::F322F16);
    ++fixCount;
    for (unsigned m = 0; m < p.mSize; ++m)
        for (unsigned n = 0; n < p.nSize; ++n) {
            size_t si = (n / 16) * p.srcStride * 16 + (m / 16) * 256 + (m % 16) * 16 + n % 16;
            dst.at(m * p.dstStride + n) = T((atomic ? float(dst.at(m * p.dstStride + n)) : 0.0f) + float(src.at(si)));
        }
}
} // namespace AscendC
