// Rigid-body 3-D acoustic wave propagation, in cells and time steps.
// Input (little-endian): five int32s nx, ny, nz, source0, source1, then the
// binary solid mask in z,y,x order. Output: one float32 y,x plane every
// three time steps, starting at zero. Projection is for horizontal azimuths.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
#ifdef FIELD_DOUBLE
using Real = double;
#else
using Real = float;
#endif
constexpr Real r = Real(.565), a = r*r;
constexpr int layers = 14, lanes = 16;
using Buffer = std::vector<Real>;

struct Coeff {
    Real b[lanes], c[lanes], gain[lanes];
    explicit Coeff(bool reverse = false) {
        const auto damp = [](Real depth) {
            return std::exp(-Real(.80)*std::pow(std::max(Real(0),1-depth/layers), Real(3)));
        };
        for (int i=0; i<lanes; ++i) {
            int l = reverse ? lanes-1-i : i;
            b[i] = damp(l-Real(.5));
            c[i] = damp(l);
            gain[i] = l<layers ? a : 0;
        }
    }
};

// Two inactive lanes permit full-width SIMD, including on the reversed side.
// Both outward staggered edges have a private guard element.
struct XState {
    Real mem[lanes+1], div[lanes];
    template<int D>
    inline void update(const Real* __restrict p, Real* __restrict q, const Coeff& k) {
        Real* __restrict m = mem + (D<0);
        #pragma omp simd
        for (int i=0; i<lanes; ++i)
            m[i] = k.b[i]*m[i] + (k.b[i]-1)*(p[i]-p[i-D]);
        #pragma omp simd
        for (int i=0; i<lanes; ++i) {
            Real d = m[i+D]-m[i];
            Real h = k.c[i]*div[i] + (k.c[i]-1)*(p[i+D]+p[i-D]-2*p[i]+d);
            div[i] = h;
            q[i] += k.gain[i]*(d+h);
        }
    }
};

// Each Y or Z absorber owns disjoint strips of complete interior x rows.
// Update the staggered edge just before using it to keep the rows in cache.
struct FaceState {
    const int width, stride;
    Buffer mem, div;
    FaceState(int w,int n,int step)
        : width(w),stride(step),mem((layers+1)*w*n),div(layers*w*n) {}
    inline void update(int row,const Real* __restrict p,Real* __restrict q,const Coeff& k) {
        const int w = width, s = stride;
        Real* __restrict m = mem.data()+row*w*(layers+1);
        Real* __restrict v = div.data()+row*w*layers;
        Real b = k.b[0];
        #pragma omp simd
        for (int i=0; i<w; ++i)
            m[i] = b*m[i]+(b-1)*(p[i]-p[i-s]);
        for (int l=0; l<layers; ++l) {
            b = k.b[l+1];
            const Real c = k.c[l];
            #pragma omp simd
            for (int i=0; i<w; ++i) {
                Real next = b*m[i+w]+(b-1)*(p[i+s]-p[i]);
                m[i+w] = next;
                Real d = next-m[i];
                Real h = c*v[i]+(c-1)*(p[i+s]+p[i-s]-2*p[i]+d);
                v[i] = h;
                q[i] += a*(d+h);
            }
            m+=w; v+=w;
            if (l+1<layers) { p+=s; q+=s; }
        }
    }
};

struct Contact { int idx, count; };
struct Contribution { int idx, plus, minus; };
constexpr int rows = 8;
struct Surface {
    std::vector<int> walls;
    std::vector<Contact> air;
    std::vector<std::vector<Contribution>> strips;
    Surface(const std::vector<uint8_t>& solid,int nx,int ny,int nz)
        : strips((ny+rows-1)/rows) {
        const int plane=nx*ny;
        // Keep the original face order in each projection strip so results
        // are independent of the worker count. Vertical dipoles cancel.
        for (int z=1; z<nz-1; ++z) for (int y=1; y<ny-1; ++y) {
            int base=z*plane+y*nx;
            for (int i=base+1; i<base+nx-1; ++i) {
                if (!solid[i]) {
                    int n=solid[i-1]+solid[i+1]+solid[i-nx]+solid[i+nx]+solid[i-plane]+solid[i+plane];
                    if (n) air.push_back({i,n});
                    continue;
                }
                bool outside=false;
                for (int off : {1,-1,nx,-nx,plane,-plane}) {
                    const int f=i+off;
                    if (solid[f]) continue;
                    outside=true;
                    if (off==plane || off==-plane) continue;
                    const int plus=f%plane, minus=i%plane;
                    const int j=plus/(nx*rows), k=minus/(nx*rows);
                    if (j==k) strips[j].push_back({f,plus,minus});
                    else {
                        strips[j].push_back({f,plus,-1});
                        strips[k].push_back({f,-1,minus});
                    }
                }
                if (outside) walls.push_back(i);
            }
        }
    }
};

int number(const char* text) {
    std::string_view str(text);
    int n = -1;
    auto result=std::from_chars(str.begin(),str.end(),n);
    return result.ec==std::errc{} && result.ptr==str.end() ? n : -1;
}

int run(char** argv) {
    const int which=number(argv[3]), steps=number(argv[4]);
    if (which<0 || which>1 || steps<1 || steps>10000) return 1;
    std::ifstream in(argv[1],std::ios::binary);
    int32_t d[5];
    if (!in.read(reinterpret_cast<char*>(d),sizeof(d))) return 1;
    int nx=d[0],ny=d[1],nz=d[2],src=d[3+which];
    constexpr int maxCells=350000000;
    if (nx<=40 || ny<=40 || nz<=40 || nx>maxCells/ny || nx*ny>maxCells/nz) return 1;
    const int s=nx*ny, vol=s*nz;
    std::vector<uint8_t> solid(vol);
    if (src<=0 || src>=vol || !in.read(reinterpret_cast<char*>(solid.data()),vol) || solid[src]) return 1;
    if (src%nx==0 || src%nx==nx-1 || src%s<nx || src%s>=s-nx || src<s || src>=vol-s) return 1;
    for (int z=0;z<nz;++z) for (int y=0;y<ny;++y) {
        auto line=solid.data()+z*s+y*nx;
        if (line[0] || line[nx-1]) return 1;
        if (y==0 || y==ny-1 || z==0 || z==nz-1)
            if (std::any_of(line,line+nx,[](uint8_t m){return m!=0;})) return 1;
        for (int x=0;x<nx;++x) line[x]=line[x]!=0;
    }
    Surface surface(solid,nx,ny,nz);
    std::vector<uint8_t>().swap(solid);
    Buffer P(vol),Q(vol),field(s);
    std::vector<float> trace(s);
    std::vector<XState> xl((ny-2)*(nz-2)), xr(xl.size());
    FaceState yl(nx-2,nz-2,nx), yr(nx-2,nz-2,-nx);
    FaceState zl(nx-2,ny-2,s), zr(nx-2,ny-2,-s);
    const Coeff k, reversed(true);
    const Real self=2-6*a;
    const int strips=int(surface.strips.size());
    const int nw=int(surface.walls.size()), na=int(surface.air.size());
    std::ofstream out(argv[2],std::ios::binary|std::ios::trunc);
    if (!out) return 2;
    int error=0, unstable=0;
    auto t0=std::chrono::steady_clock::now();
    #pragma omp parallel
    {
        for (int t=0;t<steps;++t) {
            const Real* __restrict p=(t&1)?Q.data():P.data();
            Real* __restrict q=(t&1)?P.data():Q.data();
            const bool emit=(t%3==0), report=(t==59 || t==steps-1 || (t+1)%360==0);
            Real u=(t-Real(22))/Real(3.5), pulse=std::exp(-Real(.5)*u*u);
            // Only interior samples are written, so outer zero planes stay
            // at zero even where multiple absorbers overlap.
            #pragma omp for schedule(static)
            for (int z=1; z<nz-1; ++z) {
                for (int y=1; y<ny-1; ++y) {
                    int lo=z*s+y*nx+1;
                    #pragma omp simd
                    for (int i=lo;i<lo+nx-2;++i)
                        q[i]=self*p[i]-q[i]+a*((p[i+1]+p[i-1])+(p[i+nx]+p[i-nx])+(p[i+s]+p[i-s]));
                    int j=(z-1)*(ny-2)+y-1;
                    int hi=lo+nx-2-lanes;
                    xl[j].update<1>(p+lo,q+lo,k);
                    xr[j].update<-1>(p+hi,q+hi,reversed);
                }
                int lo=z*s+nx+1,hi=(z+1)*s-2*nx+1;
                yl.update(z-1,p+lo,q+lo,k);
                yr.update(z-1,p+hi,q+hi,k);
            }
            #pragma omp for schedule(static)
            for (int y=1; y<ny-1; ++y) {
                int lo=s+y*nx+1, hi=(nz-2)*s+y*nx+1;
                zl.update(y-1,p+lo,q+lo,k);
                zr.update(y-1,p+hi,q+hi,k);
            }
            #pragma omp single
            { q[src]+=pulse; }
            // One writer per cell. Preserve repeated additions on air cells
            // touching more than one wall, including the source itself.
            #pragma omp for schedule(static) nowait
            for (int i=0;i<nw;++i) q[surface.walls[i]]=0;
            #pragma omp for schedule(static)
            for (int i=0;i<na;++i) {
                const auto& e=surface.air[i];
                Real v=a*p[e.idx], value=q[e.idx];
                for (int j=0;j<e.count;++j) value+=v;
                q[e.idx]=value;
            }
            if (emit) {
                #pragma omp for schedule(static)
                for (int j=0;j<strips;++j) {
                    int lo=j*rows*nx, hi=std::min(s,lo+rows*nx);
                    std::fill(field.begin()+lo,field.begin()+hi,Real(0));
                    if (src%s>=lo && src%s<hi) field[src%s]=pulse;
                    for (const auto& e : surface.strips[j]) {
                        Real v=a*p[e.idx];
                        if (e.plus>=0) field[e.plus]+=v;
                        if (e.minus>=0) field[e.minus]-=v;
                    }
                    for (int i=lo;i<hi;++i) trace[i]=static_cast<float>(field[i]);
                }
                #pragma omp single
                {
                    out.write(reinterpret_cast<const char*>(trace.data()),s*sizeof(float));
                    if (!out) error=2;
                }
                if (error) break;
            }
            if (report) {
                #pragma omp for schedule(static) reduction(|:unstable)
                for (int i=0;i<vol;++i)
                    if (!(std::abs(q[i])<=Real(1000))) unstable|=4;
                #pragma omp single
                {
                    error|=unstable;
                    double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
                    std::cout<<"progress "<<100*(t+1)/steps<<"% "<<std::round(sec*10)*.1<<"s"<<std::endl;
                }
                if (error) break;
            }
        }
    }
    out.close();
    return out ? error : 2;
}
} // namespace

int main(int argc,char** argv) {
    if (argc!=5) return 1;
    try { return run(argv); }
    catch (...) { return 5; }
}
