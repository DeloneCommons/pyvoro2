// Focused direct-native probe for chr1shr/voro 61099f682c6672a275b6be7de5923f2a1a7bf05e.
// Compile only the modern upstream src/ implementation, never legacy 2d/src/.
#include "voro++.hh"
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
using namespace voro;

static int geometry_cases=0, boundary_cases=0, assertions=0;
static long double max_abs_measure_error=0;
static constexpr double radius=0.25;
static void require(bool ok,const std::string &why) {
    ++assertions;
    if(!ok) throw std::runtime_error(why);
}
static bool same_bits(double a,double b) {return std::memcmp(&a,&b,sizeof(double))==0;}

template<int D,bool Power> struct Backend;
template<bool Power> struct Backend<2,Power> {
    using Container=typename std::conditional<Power,container_poly_2d,container_2d>::type;
    using Cell=voronoicell_2d;
    static std::unique_ptr<Container> create(int mask) {
        return std::unique_ptr<Container>(new Container(-1,1,-1,1,1,1,mask&1,mask&2,8));
    }
    static void put(Container &c,int id,const std::array<double,3> &p) {
        if constexpr(Power) c.put(id,p[0],p[1],radius);
        else c.put(id,p[0],p[1]);
    }
    static bool find(Container &c,const std::array<double,3> &p,int &id) {
        double x,y; return c.find_voronoi_cell(p[0],p[1],x,y,id);
    }
    static double measure(Cell &cell) {return cell.area();}
};
template<bool Power> struct Backend<3,Power> {
    using Container=typename std::conditional<Power,container_poly_3d,container_3d>::type;
    using Cell=voronoicell_3d;
    static std::unique_ptr<Container> create(int mask) {
        return std::unique_ptr<Container>(new Container(-1,1,-1,1,-1,1,1,1,1,mask&1,mask&2,mask&4,8));
    }
    static void put(Container &c,int id,const std::array<double,3> &p) {
        if constexpr(Power) c.put(id,p[0],p[1],p[2],radius);
        else c.put(id,p[0],p[1],p[2]);
    }
    static bool find(Container &c,const std::array<double,3> &p,int &id) {
        double x,y,z; return c.find_voronoi_cell(p[0],p[1],p[2],x,y,z,id);
    }
    static double measure(Cell &cell) {return cell.volume();}
};
template<int D,bool Power> void check_record(typename Backend<D,Power>::Container &c,
        int q,int id,const std::array<double,3> &expected) {
    require(c.id[0][q]==id,"stored ID differs");
    for(int j=0;j<D;++j) require(same_bits(c.p[0][(D+Power)*q+j],expected[j]),"stored coordinate moved");
    if constexpr(Power) require(same_bits(c.p[0][(D+Power)*q+D],radius),"stored radius changed");
}
static void check_measure(double observed,long double expected) {
    long double e=std::abs(static_cast<long double>(observed)-expected);
    if(e>max_abs_measure_error) max_abs_measure_error=e;
    require(expected>0,"oracle is not positive");
    require(std::isfinite(observed)&&observed>0,"native measure is not positive");
    // Independent per-cell analytic comparisons; sum-of-volumes is insufficient.
    require(e<=64*std::numeric_limits<double>::epsilon()*8,"individual analytic measure mismatch");
}
template<int D,bool Power> void geometry_case(int mask,int axis,double t,const char *variant) {
    using B=Backend<D,Power>;
    auto c=B::create(mask);
    std::array<double,3> zero={0,0,0},site={0,0,0},query={0,0,0};
    site[axis]=t;query[axis]=0.75;
    B::put(*c,11,zero);B::put(*c,37,site);
    require(c->total_particles()==2,"primary population != 2 before computation");
    require(c->co[0]==2,"one-block population != 2");
    check_record<D,Power>(*c,0,11,zero);check_record<D,Power>(*c,1,37,site);
    typename B::Cell cell0,cell1;
    require(c->compute_cell(cell0,0,0),"zero site failed compute_cell");
    require(c->compute_cell(cell1,0,1),"positive site failed compute_cell");
    double v0=B::measure(cell0),v1=B::measure(cell1);
    long double scale=std::ldexp(1.0L,D-1);
    long double e0=(1+static_cast<long double>(t)/2)*scale;
    long double e1=(1-static_cast<long double>(t)/2)*scale;
    check_measure(v0,e0);check_measure(v1,e1);
    int owner=-1;
    require(B::find(*c,query,owner)&&owner==37,"owner at axis coordinate .75 != t site");
    int self_owner=-1;
    bool self_found=B::find(*c,site,self_owner);
    const bool rounded_index_outside=((t+1)*0.5>=1);
    // Explicitly retain the separate query-remap limitation as observed evidence.
    require(self_found!=rounded_index_outside,"unexpected query-remap behavior");
    if(self_found) require(self_owner==37,"self query found wrong site");
    require(c->total_particles()==2,"primary count changed after compute/find");
    check_record<D,Power>(*c,0,11,zero);check_record<D,Power>(*c,1,37,site);

    // An independent ghost query: use a fresh, normally augmented container.
    // Do not use upstream's specialized temporary-ghost implementation.
    auto augmented=B::create(mask);
    B::put(*augmented,11,zero);B::put(*augmented,37,site);B::put(*augmented,73,query);
    require(augmented->total_particles()==3,"augmented primary population != 3");
    check_record<D,Power>(*augmented,0,11,zero);check_record<D,Power>(*augmented,1,37,site);
    check_record<D,Power>(*augmented,2,73,query);
    typename B::Cell ghost;
    require(augmented->compute_cell(ghost,0,2),"ghost failed compute_cell");
    double vg=B::measure(ghost);
    long double eg=static_cast<long double>(t)*std::ldexp(1.0L,D-2);
    check_measure(vg,eg);
    std::cout<<"geometry,"<<D<<','<<Power<<','<<mask<<','<<axis<<','<<variant<<','<<t
             <<",2,1,"<<v0<<','<<v1<<','<<owner<<",3,"<<vg<<','<<self_found<<'\n';
    ++geometry_cases;
}
template<int D,bool Power> void boundary_case(int mask,int axis,double x,const char *variant,bool admitted) {
    using B=Backend<D,Power>;
    auto c=B::create(mask);
    std::array<double,3> zero={0,0,0},site={0,0,0};site[axis]=x;
    B::put(*c,11,zero);B::put(*c,37,site);
    require(c->total_particles()==(admitted?2:1),"boundary population disagrees with closed-wall convention");
    check_record<D,Power>(*c,0,11,zero);
    if(admitted) check_record<D,Power>(*c,1,37,site);
    std::cout<<"boundary,"<<D<<','<<Power<<','<<mask<<','<<axis<<','<<variant<<','<<x<<','
             <<c->total_particles()<<",1,,,,,,\n";
    ++boundary_cases;
}
template<int D,bool Power> void suite() {
    const double t=std::nextafter(1.0,0.0);
    for(int mask=0;mask<(1<<D);++mask) for(int axis=0;axis<D;++axis) {
        if(mask&(1<<axis)) continue; // selected correction concerns inactive axes only
        geometry_case<D,Power>(mask,axis,t,"nextafter_upper");
        geometry_case<D,Power>(mask,axis,std::nextafter(t,0.0),"second_predecessor");
        geometry_case<D,Power>(mask,axis,0.875,"ordinary");
        boundary_case<D,Power>(mask,axis,1.0,"closed_upper",true);
        boundary_case<D,Power>(mask,axis,std::nextafter(1.0,2.0),"above_upper",false);
        boundary_case<D,Power>(mask,axis,-1.0,"closed_lower",true);
        boundary_case<D,Power>(mask,axis,std::nextafter(-1.0,-2.0),"below_lower",false);
    }
}
int main() {
    try {
        std::cout<<std::setprecision(17);
        std::cout<<"kind,dimension,power,periodic_mask,axis,variant,coordinate,population,stored_unchanged,measure_zero,measure_t,owner_at_075,ghost_population,ghost_measure,query_at_site_found\n";
        suite<2,false>();suite<2,true>();suite<3,false>();suite<3,true>();
        std::cerr<<std::setprecision(20)<<"PASS geometry_cases="<<geometry_cases<<" boundary_cases="<<boundary_cases
                 <<" assertions="<<assertions<<" max_abs_measure_error="<<max_abs_measure_error<<'\n';
        return 0;
    } catch(const std::exception &e) {std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}
}
