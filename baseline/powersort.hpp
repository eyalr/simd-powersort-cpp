#pragma once
#include "../record.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace powersort {
using std::size_t;
using std::uint32_t;

using powersort_record_detail::Record;

enum class Merge { scalar, branching, network, simd };

namespace detail {
inline constexpr size_t width = 8, min_run = 32;

#if defined(__AVX512F__)
inline constexpr int lanes_per_register = 8;
using V = __m512i;
inline void store(Record* p, V v) { _mm512_storeu_si512(p,v); }
inline V load(const Record* a) { return _mm512_loadu_si512(a); }
inline V lanes() { return _mm512_setr_epi64(0,1,2,3,4,5,6,7); }
inline V flip(V x) { return _mm512_permutexvar_epi64(_mm512_setr_epi64(7,6,5,4,3,2,1,0), x); }

// Sort temporary (key, local slot) tokens. Keep the original payloads intact.
inline V tokens(V records, int base) {
    V slots = _mm512_add_epi64(lanes(), _mm512_set1_epi64(base));
    return _mm512_mask_blend_epi32(0xaaaa, slots, records);
}

template<int Distance, unsigned High>
inline V exchange(V x) {
    V other;
    if constexpr (Distance == 4) other = _mm512_shuffle_i64x2(x,x,0x4e);
    if constexpr (Distance == 2) other = _mm512_permutex_epi64(x,0x4e);
    if constexpr (Distance == 1) other = _mm512_permutex_epi64(x,0xb1);
    return _mm512_mask_max_epu64(_mm512_min_epu64(x,other),High,x,other);
}
inline V bitonic(V x) {
    return exchange<1,0xaa>(exchange<2,0xcc>(exchange<4,0xf0>(x)));
}
inline V sort_vector(V x) {
    x = exchange<1,0x66>(x);
    x = exchange<2,0x3c>(x);
    x = exchange<1,0x5a>(x);
    return bitonic(x);
}
inline void split(V& x, V& y) {
    V lo = _mm512_min_epu64(x,y);
    y = _mm512_max_epu64(x,y);
    x = lo;
}
inline V fetch(V a, V b, V c, V d, V idx) {
    // permutex2var uses only the low four bits of each index.
    V ab = _mm512_permutex2var_epi64(a,idx,b);
    V cd = _mm512_permutex2var_epi64(c,idx,d);
    return _mm512_mask_blend_epi64(_mm512_test_epi64_mask(idx,_mm512_set1_epi64(16)),ab,cd);
}
#elif defined(__AVX2__)
// Keep the same 8-record window, using two 256-bit registers per side.
inline constexpr int lanes_per_register = 4;
using V = __m256i;
inline V load(const Record* p) { return _mm256_loadu_si256(reinterpret_cast<const V*>(p)); }
inline void store(Record* p, V v) { _mm256_storeu_si256(reinterpret_cast<V*>(p),v); }
inline V flip(V x) { return _mm256_permute4x64_epi64(x,0x1b); }
inline V choose(V a, V b, V mask) {
    return _mm256_castpd_si256(_mm256_blendv_pd(
        _mm256_castsi256_pd(a),_mm256_castsi256_pd(b),_mm256_castsi256_pd(mask)));
}
inline V tokens(V raw, int base) {
    V ids = _mm256_setr_epi64x(base,base+1,base+2,base+3);
    // Bias the high word for signed 64-bit comparisons in AVX2.
    return _mm256_xor_si256(_mm256_blend_epi32(ids,raw,0xaa),_mm256_set1_epi64x(INT64_MIN));
}
template<int Distance, int High>
inline V exchange(V x) {
    V y = _mm256_permute4x64_epi64(x,Distance==2?0x4e:0xb1);
    V high = _mm256_setr_epi64x(-(High&1),-((High>>1)&1),-((High>>2)&1),-((High>>3)&1));
    return choose(x,y,_mm256_xor_si256(_mm256_cmpgt_epi64(x,y),high));
}
inline V bitonic(V x) { return exchange<1,10>(exchange<2,12>(x)); }
inline V sort_vector(V x) { return bitonic(exchange<1,6>(x)); }
inline void split(V& x, V& y) {
    V greater = _mm256_cmpgt_epi64(x,y);
    V lo = choose(x,y,greater);
    y = choose(y,x,greater);
    x = lo;
}
inline V fetch(V a, V b, V c, V d, V idx) {
    // Turn each 64-bit slot j into two 32-bit lanes 2j and 2j+1.
    V same = _mm256_shuffle_epi32(idx,0xa0);
    V perm = _mm256_add_epi32(_mm256_slli_epi32(same,1),_mm256_set1_epi64x(1ll<<32));
    V bit2 = _mm256_slli_epi64(idx,61);
    V ab = choose(_mm256_permutevar8x32_epi32(a,perm),_mm256_permutevar8x32_epi32(b,perm),bit2);
    V cd = choose(_mm256_permutevar8x32_epi32(c,perm),_mm256_permutevar8x32_epi32(d,perm),bit2);
    return choose(ab,cd,_mm256_slli_epi64(idx,60));
}
#endif

#if defined(__AVX512F__) || defined(__AVX2__)
inline void merge_vectors(V& a, V& b) {
    b = flip(b);
    split(a,b);
    a = bitonic(a);
    b = bitonic(b);
}

// Stable base case. Sort four vectors of tokens, then route the records once.
inline void sort_block(Record* p) {
    constexpr int k = lanes_per_register;
    V a = load(p), b = load(p+k), c = load(p+2*k), d = load(p+3*k);
    V w = sort_vector(tokens(a,0)), x = sort_vector(tokens(b,k));
    V y = sort_vector(tokens(c,2*k)), z = sort_vector(tokens(d,3*k));
    merge_vectors(w,x);
    merge_vectors(y,z);
    z = flip(z);
    y = flip(y);
    split(w,z);
    split(x,y);
    split(w,x);
    split(z,y);
    store(p,     fetch(a,b,c,d,bitonic(w)));
    store(p+k,   fetch(a,b,c,d,bitonic(x)));
    store(p+2*k, fetch(a,b,c,d,bitonic(z)));
    store(p+3*k, fetch(a,b,c,d,bitonic(y)));
}
inline void sort32(Record* p);

// A mixed window emits eight records, an all-one-side window just signals
// bulk transfer. Return the number of records contributed by the buffered side.
// Left slots are 0..7, right slots 8..15, always numbered in memory order.
template<bool Back>
inline unsigned window(Record* out, const Record* left, const Record* right) {
#if defined(__AVX512F__)
    V l = load(left), r = load(right);
    V x = tokens(l,0), y = flip(tokens(r,8));
    unsigned mask = _mm512_cmplt_epu64_mask(x,y);
    if (mask!=0 && mask!=255) {
        V idx = bitonic(Back ? _mm512_max_epu64(x,y) : _mm512_min_epu64(x,y));
        store(out,_mm512_permutex2var_epi64(l,idx,r));
    }
#else
    V l0 = load(left), l1 = load(left+4), r0 = load(right), r1 = load(right+4);
    V x0 = tokens(l0,0), x1 = tokens(l1,4);
    V y0 = flip(tokens(r1,12)), y1 = flip(tokens(r0,8));
    V m0 = _mm256_cmpgt_epi64(y0,x0), m1 = _mm256_cmpgt_epi64(y1,x1);
    unsigned mask = _mm256_movemask_pd(_mm256_castsi256_pd(m0))
                 | (_mm256_movemask_pd(_mm256_castsi256_pd(m1))<<4);
    if (mask!=0 && mask!=255) {
        V q0 = Back ? choose(x0,y0,m0) : choose(y0,x0,m0);
        V q1 = Back ? choose(x1,y1,m1) : choose(y1,x1,m1);
        split(q0,q1);
        store(out,fetch(l0,l1,r0,r1,bitonic(q0)));
        store(out+4,fetch(l0,l1,r0,r1,bitonic(q1)));
    }
#endif
    // Left records in the low half and right records in the high half
    // have the same count, given by the set bits of mask.
    return std::popcount(mask);
}
#endif

// Return the first index whose key fails to continue the requested order.
enum class Order { equal, increasing, decreasing };
template<Order order, bool Simd>
inline size_t scan(const Record* x, size_t i, size_t n) {
#if defined(__AVX512F__)
    if constexpr (Simd) {
        constexpr int failure = order==Order::equal ? _MM_CMPINT_NE :
                                order==Order::increasing ? _MM_CMPINT_GT : _MM_CMPINT_LE;
        for (; n-i >= width; i+=width) {
            unsigned bad = _mm512_cmp_epu32_mask(load(x+i-1),load(x+i),failure) & 0xaaaa;
            if (bad) return i + std::countr_zero(bad)/2;
        }
    }
#elif defined(__AVX2__)
    if constexpr (Simd) {
        for (; n-i >= 4; i+=4) {
            V a=tokens(load(x+i-1),0), b=tokens(load(x+i),0);
            V match;
            if constexpr (order==Order::equal) match = _mm256_cmpeq_epi64(a,b);
            else match = _mm256_cmpgt_epi64(a,b);
            unsigned bad = _mm256_movemask_pd(_mm256_castsi256_pd(match));
            if constexpr (order!=Order::increasing) bad ^= 15;
            if (bad) return i+std::countr_zero(bad);
        }
    }
#endif
    for (;i<n;++i) {
        uint32_t a = x[i-1].key, b = x[i].key;
        if (order==Order::equal ? a!=b : order==Order::increasing ? a>b : a<=b) break;
    }
    return i;
}

template<bool Simd>
inline size_t natural(Record* x, size_t n) {
    if (n<2) return n;
    size_t i = 1;
    if (x[0].key==x[1].key) i = scan<Order::equal,Simd>(x,2,n);
    if (i==n) return n;
    if (x[i-1].key < x[i].key) return scan<Order::increasing,Simd>(x,i+1,n);

    // Reverse equal plateaus before the whole descending run so ties stay stable.
    if (i>1) std::reverse(x,x+i);
    i = scan<Order::decreasing,Simd>(x,i+1,n);
    // Once ties occur, groups can be much shorter than one vector.
    while (i<n && x[i-1].key==x[i].key) {
        size_t j = i-1;
        i = scan<Order::equal,false>(x,i+1,n);
        std::reverse(x+j,x+i);
        if (i==n || x[i-1].key<x[i].key) break;
        i = scan<Order::decreasing,false>(x,i+1,n);
    }
    std::reverse(x,x+i);
    return i;
}

template<bool Simd>
inline size_t make_run(Record* x, size_t n) {
    size_t i = natural<Simd>(x,n);
    size_t end = std::min(n,min_run);
    if (i>=end) return i;
#if defined(__AVX512F__) || defined(__AVX2__)
    if constexpr (Simd) {
        if (end==min_run && i<min_run/2) {
            sort32(x);
            return end;
        }
    }
#endif
    for (;i<end;++i) {
        Record v = x[i];
        size_t j = i;
        while (j && v.key < x[j-1].key) {
            x[j] = x[j-1];
            --j;
        }
        x[j] = v;
    }
    return end;
}

// Normalized midpoints (l+m)/(2n) and (m+r)/(2n), using half-open runs.
// The differing bit always occurs within the first 32 bits for n <= 2^31.
inline int power(size_t l, size_t m, size_t r, size_t n) {
    if (n <= (1ull<<31)) {
        auto code = [n](size_t v) { return uint32_t((std::uint64_t(v)<<31)/n); };
        return 1+std::countl_zero(code(l+m)^code(m+r));
    }
    // Record size bounds n, so doubling a remainder fits size_t.
    size_t a = l+m, b = m+r;
    int p = 1;
    while ((a>=n)==(b>=n)) {
        if (a>=n) { a-=n; b-=n; }
        a*=2; b*=2; ++p;
    }
    return p;
}

// Count the true prefix of a monotone predicate. The first 'known' are true.
template<class Test>
inline size_t gallop(size_t n, size_t known, Test test) {
    size_t lo = known, hi = known;
    while (hi<n && test(hi)) {
        lo = hi+1;
        hi = 2*hi+1;
    }
    hi = std::min(hi,n);
    while (lo<hi) {
        size_t mid = lo+(hi-lo)/2;
        if (test(mid)) lo = mid+1;
        else hi = mid;
    }
    return lo;
}

// In both directions 's' is the buffered shorter run. 't' is the run still
// in the array. Forward takes s (left) on equality, backward takes s (right).
template<bool Back>
inline const Record& at(const Record* p, size_t i) {
    return Back ? *(p-i-1) : p[i];
}
template<bool Back>
inline void advance(Record*& p, size_t n) {
    if constexpr (Back) p-=n;
    else p+=n;
}
template<bool Back>
inline Record* chunk(Record* p, size_t n) { return Back ? p-n : p; }

template<bool Back, bool FromBuffer>
inline void transfer(Record*& dst, Record*& src, size_t& size, size_t count) {
    Record* out = chunk<Back>(dst,count);
    Record* in = chunk<Back>(src,count);
    if constexpr (FromBuffer) std::memcpy(out,in,sizeof(Record)*count);
    else std::memmove(out,in,sizeof(Record)*count);
    advance<Back>(dst,count);
    advance<Back>(src,count);
    size-=count;
}
template<bool Back>
inline bool first(uint32_t s, uint32_t t) { return Back ? s>=t : s<=t; }

template<bool Back, Merge mode>
inline void step(Record*& dst, Record*& s, size_t& a, Record*& t, size_t& b) {
    const Record& left = at<Back>(s,0);
    const Record& right = at<Back>(t,0);
    bool take = first<Back>(left.key,right.key);
    if constexpr (mode==Merge::scalar) {
        *chunk<Back>(dst,1) = take ? left : right;
        advance<Back>(s,take);
        advance<Back>(t,!take);
        a-=take;
        b-=!take;
    } else if (take) {
        *chunk<Back>(dst,1) = left;
        advance<Back>(s,1);
        --a;
    } else {
        *chunk<Back>(dst,1) = right;
        advance<Back>(t,1);
        --b;
    }
    advance<Back>(dst,1);
}

// When two streams progress in lockstep, a shuffle can replace the network.
// The trimming in merge() ensures a forward merge starts with the right
// side and a backward merge ends with the left side. Check R[i] < L[i]
// and L[i] <= R[i+1], including the boundary with the next unread window.
// Backward checks L[i-1] <= R[i] instead. Only t needs a lookahead.
#if defined(__AVX512F__) || defined(__AVX2__)
template<bool Back>
inline bool interleave(Record* dst, const Record* s, const Record* t) {
    constexpr int k = lanes_per_register;
    const Record* l = Back ? t-k : s;
    const Record* r = Back ? s-k : t;
    V a = load(l), b = load(r);
    V neighbor = load(Back ? l-1 : r+1);
#if defined(__AVX512F__)
    unsigned ok = _mm512_cmpgt_epu32_mask(a,b);
    if constexpr (Back) ok &= _mm512_cmple_epu32_mask(neighbor,b);
    else ok &= _mm512_cmple_epu32_mask(a,neighbor);
    if ((ok & 0xaaaa)!=0xaaaa) return false;
    V lo = _mm512_permutex2var_epi64(b,_mm512_setr_epi64(0,8,1,9,2,10,3,11),a);
    V hi = _mm512_permutex2var_epi64(b,_mm512_setr_epi64(4,12,5,13,6,14,7,15),a);
#else
    V x = tokens(a,0), y = tokens(b,0), z = tokens(neighbor,0);
    V fail = Back ? _mm256_cmpgt_epi64(z,y) : _mm256_cmpgt_epi64(x,z);
    V ok = _mm256_andnot_si256(fail,_mm256_cmpgt_epi64(x,y));
    if (_mm256_movemask_pd(_mm256_castsi256_pd(ok))!=15) return false;
    V even = _mm256_unpacklo_epi64(b,a), odd = _mm256_unpackhi_epi64(b,a);
    V lo = _mm256_permute2x128_si256(even,odd,0x20);
    V hi = _mm256_permute2x128_si256(even,odd,0x31);
#endif
    Record* out = chunk<Back>(dst,2*k);
    store(out,lo);
    store(out+k,hi);
    return true;
}
#endif

template<bool Back, Merge mode>
inline void combine(Record* dst, Record* s, size_t a, Record* t, size_t b) {
    auto from_s = [&](size_t i) { return first<Back>(at<Back>(s,i).key,at<Back>(t,0).key); };
    auto from_t = [&](size_t i) { return !first<Back>(at<Back>(s,0).key,at<Back>(t,i).key); };
#if defined(__AVX512F__) || defined(__AVX2__)
    if constexpr (mode==Merge::simd) {
        // Try once at entry. The first miss switches to the general merge.
        constexpr size_t k = lanes_per_register;
        if (a>=64 && b>=64) {
            while (a>=k && b>k && interleave<Back>(dst,s,t)) {
                advance<Back>(s,k);
                advance<Back>(t,k);
                advance<Back>(dst,2*k);
                a-=k;
                b-=k;
            }
        }
    }
#endif
    while (a>=width && b>=width) {
#if defined(__AVX512F__) || defined(__AVX2__)
        if constexpr (mode==Merge::simd || mode==Merge::network) {
            size_t k = window<Back>(chunk<Back>(dst,width),
                                    chunk<Back>(Back?t:s,width),
                                    chunk<Back>(Back?s:t,width));
            if (k==width) transfer<Back,true>(dst,s,a,gallop(a,width,from_s));
            else if (k==0) transfer<Back,false>(dst,t,b,gallop(b,width,from_t));
            else {
                advance<Back>(s,k);
                advance<Back>(t,width-k);
                advance<Back>(dst,width);
                a-=k;
                b-=width-k;
            }
            continue;
        }
#endif
        if (from_s(width-1)) transfer<Back,true>(dst,s,a,gallop(a,width,from_s));
        else if (from_t(width-1)) transfer<Back,false>(dst,t,b,gallop(b,width,from_t));
        else {
            for (size_t i=0;i<width;++i) step<Back,mode>(dst,s,a,t,b);
        }
    }
    while (a && b) {
        if (b>=width && from_t(width-1)) transfer<Back,false>(dst,t,b,gallop(b,width,from_t));
        else if (a>=width && from_s(width-1)) transfer<Back,true>(dst,s,a,gallop(a,width,from_s));
        else step<Back,mode>(dst,s,a,t,b);
    }
    if (a) transfer<Back,true>(dst,s,a,a);
    // Any remaining unbuffered records already occupy their output positions.
}

#if defined(__AVX512F__)
inline void sort32(Record* p) { sort_block(p); }
#elif defined(__AVX2__)
inline void sort32(Record* p) {
    sort_block(p);
    sort_block(p+16);
    Record tmp[16];
    std::memcpy(tmp,p,sizeof(tmp));
    combine<false,Merge::simd>(p,tmp,16,p+16,16);
}
#endif

struct Workspace {
    std::unique_ptr<Record[]> buf;
    size_t capacity = 0;
    size_t limit;
    explicit Workspace(size_t n) : limit(n/2) {}
    Record* reserve(size_t need) {
        if (capacity<need) {
            buf.reset();
            capacity = std::min(limit,std::bit_ceil(need));
            buf.reset(new Record[capacity]);
        }
        return buf.get();
    }
};

template<Merge mode>
inline void merge(Record* x, size_t m, size_t n, Workspace& temp) {
    if (x[m-1].key<=x[m].key) return;
    size_t skip = gallop(m,0,[&](size_t i){return x[i].key<=x[m].key;});
    size_t tail = gallop(n-m,0,[&](size_t i){return x[n-1-i].key>=x[m-1].key;});
    size_t a = m-skip, b = n-m-tail;
    Record* start = x+skip;
    Record* middle = x+m;
    Record* buf = temp.reserve(std::min(a,b));
    if (a<=b) {
        std::memcpy(buf,start,a*sizeof(Record));
        combine<false,mode>(start,buf,a,middle,b);
    } else {
        std::memcpy(buf,middle,b*sizeof(Record));
        combine<true,mode>(middle+b,buf+b,b,middle,a);
    }
}
} // namespace detail

// Select scan/leaf and merge implementations independently for experiments.
// Compile without AVX2 and AVX-512F for the portable scalar version.
template<bool VectorLeaves=true, Merge mode=Merge::simd>
inline void sort(Record* x, size_t n) {
    if (n<2) return;
    struct Pending { size_t start; int p; };
    Pending stack[std::numeric_limits<size_t>::digits+1];
    size_t height = 0;
    detail::Workspace temp(n);
    size_t l = 0, m = detail::make_run<VectorLeaves>(x,n);
    auto pop = [&] {
        size_t prev = stack[--height].start;
        detail::merge<mode>(x+prev,l-prev,m-prev,temp);
        l = prev;
    };
    while (m<n) {
        size_t r = m+detail::make_run<VectorLeaves>(x+m,n-m);
        int p = detail::power(l,m,r,n);
        while (height && stack[height-1].p>p) pop();
        stack[height++] = {l,p};
        l = m;
        m = r;
    }
    while (height) pop();
}
} // namespace powersort
