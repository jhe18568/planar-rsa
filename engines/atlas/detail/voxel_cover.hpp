#pragma once

// Bound motion over a voxel and prove coverage by one or more placed particles.

#include "cell_list.hpp"
#include "task.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <vector>

namespace nonconvex_rsa {

inline double fill_delta_safe_array(
    const UnionShape& sh,
    double hx, double hy, double ht,
    std::vector<double>& out_delta,
    std::vector<double>& out_cluster_min, double center_guard = 0.0
) {
    const size_t m = sh.prims.size();
    out_delta.resize(m);
    double h_xy = std::hypot(hx, hy);
    h_xy += roundoff(h_xy) + center_guard;
    // On [0,pi/2], the Taylor polynomial ending at x^9 is an upper
    // bound on sin(x). At larger widths the chord never exceeds 2R.
    const double x=0.5*ht, x2=x*x;
    double chord=2.0;
    if (x < HALF_PI) {
        chord=2*x*(1+x2*(-1.0/6+x2*(1.0/120+x2*(-1.0/5040+x2/362880))));
        chord+=roundoff(chord);
    }
    for (size_t k = 0; k < m; ++k) {
        const double raw=h_xy+sh.prims[sh.cluster_order[k]].r_core*chord;
        out_delta[k]=raw+roundoff(raw)+sh.geom_guard;
    }
    if (sh.use_clusters) {
        const size_t G = sh.clusters.size();
        out_cluster_min.resize(G);
        for (size_t g = 0; g < G; ++g) {
            const auto& cl = sh.clusters[g];
            double mn = out_delta[cl.start];
            for (size_t t = 1; t < cl.count; ++t) {
                if (out_delta[cl.start + t] < mn) mn = out_delta[cl.start + t];
            }
            out_cluster_min[g] = mn;
        }
    } else {
        out_cluster_min.clear();
    }
    if (sh.extreme_scale) return -1.0;
    double col_in_elim = 2.0 * sh.r_in - h_xy - sh.geom_guard;
    return (col_in_elim > 0.0) ? (col_in_elim * col_in_elim) : -1.0;
}

inline bool check_voxel_killed_by_list(
    const UnionShape& sh,
    const TorusCellList& grid,
    const std::vector<PlacedParticle>& placed,
    const std::vector<int>& nbs,
    const RotatedTemplate& probe_tpl,
    double xc, double yc,
    const double* delta_safe_arr,
    const double* cluster_min_delta,
    double col_in_elim2,
    int& hint_killer,
    int min_pid = 0
) noexcept {
    if (grid.use_grid) {
        if (hint_killer >= min_pid && hint_killer < static_cast<int>(placed.size())) {
            const auto& p = placed[hint_killer];
            double dx = grid.min_img(p.x, xc);
            double dy = grid.min_img(p.y, yc);
            if (particle_eliminates_voxel(sh, probe_tpl, p, {{dx,dy}, {xc,yc}, &p, grid.L}, delta_safe_arr, cluster_min_delta, col_in_elim2)) {
                return true;
            }
        }
        for (int pid : nbs) {
            if (pid < min_pid || pid == hint_killer) continue;
            const auto& p = placed[pid];
            double dx = grid.min_img(p.x, xc);
            double dy = grid.min_img(p.y, yc);
            if (particle_eliminates_voxel(sh, probe_tpl, p, {{dx,dy}, {xc,yc}, &p, grid.L}, delta_safe_arr, cluster_min_delta, col_in_elim2)) {
                hint_killer = pid;
                return true;
            }
        }
        return false;
    } else {
        for (int pid : nbs) {
            if (pid < min_pid) continue;
            const auto& p = placed[pid];
            for (int sx = -grid.periodic_lim; sx <= grid.periodic_lim; ++sx) {
                for (int sy = -grid.periodic_lim; sy <= grid.periodic_lim; ++sy) {
                    double dx = grid.image_delta(p.x, xc, sx);
                    double dy = grid.image_delta(p.y, yc, sy);
                    if (particle_eliminates_voxel(sh, probe_tpl, p, {{dx,dy}, {xc,yc}, &p, grid.L}, delta_safe_arr, cluster_min_delta, col_in_elim2)) {
                        hint_killer = pid;
                        return true;
                    }
                }
            }
        }
        return false;
    }
}

// Independently enclose sin/cos of a represented angle. At |t|<=7/8
// the first omitted term after k=11 is <1/24!. Each term uses <=34
// long-double rounding steps including the recurrence, then <=12 additions
// with sum of absolute terms <2. Initial component error <100u_L.
// Three doublings give error <= 4E+8u_L per step, hence <6700u_L.
// For a 64-bit significand this is <2 binary64 epsilons. Allow one more
// epsilon for conversion, then require the supplied rotation within 8 eps.
inline bool cover_rotation_bound(double angle,const PlacedParticle* pose=nullptr) {
    if constexpr (std::numeric_limits<long double>::digits<64) return false;
    if (!(std::abs(angle)<=7)) return false;
    struct Entry { uint64_t bits=0; double c=0,s=0; bool set=false,libm_ok=false; };
    static thread_local std::array<Entry,1024> cache{};
    const auto bits=std::bit_cast<uint64_t>(angle);
    auto& e=cache[(bits^(bits>>17)^(bits>>37))&(cache.size()-1)];
    constexpr double eps=8*std::numeric_limits<double>::epsilon();
    if (!e.set || e.bits!=bits) {
        const long double t=static_cast<long double>(angle)/8, xx=-t*t;
        long double ct=1,st=t,c=ct,s=st;
        for (int k=1;k<=11;++k) {
            ct*=xx/((2*k-1)*(2*k)); st*=xx/((2*k)*(2*k+1));
            c+=ct; s+=st;
        }
        for (int k=0;k<3;++k) {
            const long double next_s=2*s*c;
            c=c*c-s*s; s=next_s;
        }
        e.bits=bits; e.set=true; e.c=static_cast<double>(c); e.s=static_cast<double>(s);
        e.libm_ok=std::abs(e.c-std::cos(angle))<=eps && std::abs(e.s-std::sin(angle))<=eps;
    }
    return pose ? (std::abs(e.c-pose->ct)<=eps && std::abs(e.s-pose->st)<=eps) : e.libm_ok;
}

// A strict affine lower bound m + n·z for one support margin, with normalized
// translation and angle z in [-1,1]^3. All facets of one owner must be positive.
struct CoverPlane {
    std::array<double,3> n;
    double m;
};
struct CoverOwner {
    std::array<CoverPlane,4> cuts;
    int count=0;
};

// For a particular choice of one failed facet per owner, a nonnegative
// combination that is positive on the entire box contradicts simultaneous
// failure. Only the final inequality certifies coverage: the cofactor weights
// below are merely floating-point suggestions and need not be accurate null
// vectors. A failed search always keeps the voxel.
inline bool positive_combination(const CoverPlane* const* p, const double* weights,int k) {
    const double sign=weights[0]>=0 ? 1 : -1;
    double m=0, x=0,y=0,t=0, scale=0;
    for (int i=0;i<k;++i) {
        const double w=sign*weights[i];
        if (!(w>=0)) return false;
        m+=w*p[i]->m; x+=w*p[i]->n[0]; y+=w*p[i]->n[1]; t+=w*p[i]->n[2];
        scale+=w; // Each normalized |n_j| <= 1 and |m| <= 4.
    }
    // k<=4 multiplies and additions per output: gamma_8<9u. The
    // componentwise absolute sum is <=7*sum(w), and the final L1
    // comparison adds at most 4u*sum(w). 8*256u exceeds this budget,
    // including the error in the computed scale and subnormal products.
    return m>std::abs(x)+std::abs(y)+std::abs(t)+roundoff(8*scale);
}

inline double det3(const CoverPlane& a,const CoverPlane& b,const CoverPlane& c) {
    return a.n[0]*(b.n[1]*c.n[2]-b.n[2]*c.n[1])+
           a.n[1]*(b.n[2]*c.n[0]-b.n[0]*c.n[2])+
           a.n[2]*(b.n[0]*c.n[1]-b.n[1]*c.n[0]);
}

inline bool cover_contradiction(const CoverPlane* const* selected,int depth) {
    const auto* d=selected[depth-1];
    for (int i=0;i+1<depth;++i) {
        const auto* a=selected[i];
        const CoverPlane* p2[]={a,d};
        for (int h=0;h<3;++h) {
            const double w[]={d->n[h],-a->n[h]};
            if (positive_combination(p2,w,2)) return true;
        }
        for (int j=i+1;j+1<depth;++j) {
            const auto* b=selected[j];
            const CoverPlane* p3[]={a,b,d};
            for (int u=0;u<3;++u) {
                const int v=(u+1)%3;
                const double w[]={b->n[u]*d->n[v]-b->n[v]*d->n[u],
                                  d->n[u]*a->n[v]-d->n[v]*a->n[u],
                                  a->n[u]*b->n[v]-a->n[v]*b->n[u]};
                if (positive_combination(p3,w,3)) return true;
            }
            for (int l=j+1;l+1<depth;++l) {
                const auto* c=selected[l];
                const CoverPlane* p4[]={a,b,c,d};
                const double w[]={det3(*b,*c,*d),-det3(*a,*c,*d),
                                  det3(*a,*b,*d),-det3(*a,*b,*c)};
                if (positive_combination(p4,w,4)) return true;
            }
        }
    }
    return false;
}

inline bool all_failures_excluded(const CoverOwner* owners,int n,int i,
                                  const CoverPlane** chosen,int& budget) {
    if (i==n || --budget<0) return false;
    for (int k=0;k<owners[i].count;++k) {
        chosen[i]=&owners[i].cuts[k];
        if (!cover_contradiction(chosen,i+1) &&
            !all_failures_excluded(owners,n,i+1,chosen,budget)) return false;
    }
    return true;
}

// Add one sufficient open halfspace. An empty list after successful
// insertion means every facet of this owner holds on the whole box.
inline bool add_cover_plane(CoverOwner& owner,double m,double x,double y,double z) {
    const double range=std::abs(x)+std::abs(y)+std::abs(z);
    if (!std::isfinite(m) || !std::isfinite(range)) return false;
    if (m>range) return true;
    if (!(m+range>0) || owner.count==static_cast<int>(owner.cuts.size())) return false;
    const double scale=std::max({std::abs(x),std::abs(y),std::abs(z)});
    if (!(scale>0)) return false;
    owner.cuts[owner.count++]={{x/scale,y/scale,z/scale},m/scale-roundoff(8.0)};
    return true;
}

// Forbidden relative translations form B + (-R_theta A) + disk(ra+rb).
// Replace the rounding disk by an inscribed diamond whose tip lies on the
// weakest core normal. Its facets and the edges of A and B give the COMPLETE
// normal list of this smaller Minkowski polygon, including at rounded corners.
// For each normal choose support vertices at the voxel midpoint. Keeping those
// vertices yields a lower bound even when the maximizing vertex changes.
inline bool polygon_cover_owner(const UnionShape& sh,
                                const RotPrimMeta& a,const Vec2* va,const Vec2* na,
                                const RotPrimMeta& b,const Vec2* vb,const Vec2* nb,
                                Vec2 shift,double hx,double hy,double ht,double center_guard,
                                CoverOwner& owner) {
    struct Facet { Vec2 n; double m,slope; bool rotates; };
    std::array<Facet,2*MAX_POLY_VERTS+4> facets;
    int count=0;
    Vec2 weakest{};
    double minimum=std::numeric_limits<double>::infinity();
    auto add=[&](Vec2 n,Vec2 pa,Vec2 pb,bool rotates) {
        const Vec2 target=shift+pb;
        const double m=dot(n,target-pa);
        // n(theta)·(-R_theta pa) is constant on a rotating probe facet.
        const double slope=rotates ? cross(n,target) : -cross(pa,n);
        facets[count++]={n,m,slope,rotates};
        if (m<minimum) { minimum=m; weakest=n; }
    };
    for (int i=0;i<a.nv;++i) {
        const Vec2 n{-na[i].x,-na[i].y};
        add(n,va[i],support_pt(vb,b.nv,n),true);
    }
    for (int i=0;i<b.nv;++i) {
        const Vec2 n=nb[i];
        add(n,support_pt(va,a.nv,{-n.x,-n.y}),vb[i],false);
    }
    const double rad=std::max(0.0,(a.r+b.r)-roundoff(a.r+b.r));
    const double tilt=ht*(std::abs(shift.x)+std::abs(shift.y)+2*sh.r_max+hx+hy);
    if (minimum+rad+hx+hy+tilt<0) return false; // Omitting an owner is always safe.
    Vec2 tip{},side{};
    if (rad>0) {
        const double nn=norm2(weakest);
        if (!(nn>0.99 && nn<1.01)) return false;
        tip=(rad/norm(weakest))*weakest;
        side={-tip.y,tip.x};
        // The two diagonals bound the diamond. Use unit normal directions;
        // the scale of tip is already smaller than the represented radius.
        constexpr double c=std::numbers::sqrt2_v<double>/2;
        const Vec2 u=(1/norm(weakest))*weakest;
        const Vec2 n0{c*(u.x-u.y),c*(u.x+u.y)}, n1{-n0.y,n0.x};
        for (Vec2 n : {n0,n1,Vec2{-n0.x,-n0.y},Vec2{-n1.x,-n1.y}})
            add(n,support_pt(va,a.nv,{-n.x,-n.y}),support_pt(vb,b.nv,n),false);
    }
    // Taylor's remainder for any rotated vector v is <= |v|*ht^2/2.
    // A rotating normal against variable translation costs an additional
    // ht*(hx+hy). The extra guard covers transformed vertices, normalized
    // normals, rounded center subtraction and summation at the represented scale.
    const double spatial=hx+hy;
    const double limit=std::abs(shift.x)+std::abs(shift.y)+2*sh.r_max;
    // Stored normals rotate the original (untranslated) body edges. This
    // avoids using normals of differences between nearly coincident rounded
    // world vertices. The ideal convex body and the stored vertex hull have
    // Hausdorff discrepancy <=32 eps * r_max by the checked trig bound,
    // two multiply-adds per vertex, and the same bound for every support.
    // A support evaluation is a maximum, so its error is independent of
    // vertex count. 8*256u covers rotation, normal and support errors plus
    // evaluation of the linear coefficients and Taylor remainder.
    const double slack=0.5*ht*ht*limit+ht*spatial+center_guard+
                       roundoff(8*(limit+spatial+center_guard)*(1+ht)*(1+ht));
    owner.count=0;
    for (int i=0;i<count;++i) {
        const auto& f=facets[i];
        const double t=dot(f.n,tip), v=dot(f.n,side);
        const Vec2 q=std::abs(t)>=std::abs(v) ? (t>=0 ? tip : -1.0*tip) :
                                                (v>=0 ? side : -1.0*side);
        const double m=f.m+dot(f.n,q)-slack;
        const double x=-f.n.x*hx, y=-f.n.y*hy;
        const double z=ht*(f.slope+(f.rotates ? cross(f.n,q) : 0.0));
        if (!add_cover_plane(owner,m,x,y,z)) return false;
    }
    return true;
}

struct CoverCore {
    const Vec2* vertices;
    int nv;
    Vec2 center;
    double bound,r;
};

inline CoverCore cover_core(const UnionShape& sh,const RotatedTemplate& tpl,size_t i,Vec2* buffer) {
    if (sh.all_disks) {
        buffer[0]={tpl.rx[i],tpl.ry[i]};
        return {buffer,1,buffer[0],sh.d_r[i],sh.d_r[i]};
    }
    if (sh.all_capsules) {
        const auto& k=tpl.caps[i];
        buffer[0]=k.v0; buffer[1]=k.v1;
        return {buffer,sh.c_is_disk[i]?1:2,k.bc,sh.c_br[i],sh.c_r[i]};
    }
    const auto& k=tpl.meta[i];
    return {tpl.verts.data()+k.v_off,k.nv,k.bc,k.br,k.r};
}

inline Vec2 projected_material_point(Vec2 point,Vec2 start,Vec2 end) {
    const Vec2 e=end-start;
    const double ee=norm2(e);
    const double t=ee>0 ? std::clamp(dot(point-start,e)/ee,0.0,1.0) : 0;
    // Whatever the quality of the projected parameter, a clamped convex
    // combination is an actual material point up to interpolation roundoff.
    return start+t*e;
}

// Choose material points of disk/segment/convex cores. Endpoints, projected
// edges and interior segment crossings are only witness proposals. The proof
// uses membership in the convex cores, irrespective of nearest-point accuracy.
inline bool material_ball_owner(const UnionShape& sh,const CoverCore& a,const CoverCore& b,
                                Vec2 shift,double hx,double hy,double ht,double guard,CoverOwner& owner) {
    const double r=a.r+b.r;
    if (!(r>0.0)) return false;
    Vec2 pa=a.vertices[0],pb=b.vertices[0];
    double best=norm2(shift+pb-pa);
    auto try_points=[&](Vec2 ap,Vec2 bp) {
        const double d2=norm2(shift+bp-ap);
        if (d2<best) { best=d2; pa=ap; pb=bp; }
    };
    const int ea=a.nv>2 ? a.nv : 1, eb=b.nv>2 ? b.nv : 1;
    if (a.nv+b.nv>2) for (int i=0;i<ea;++i) for (int j=0;j<eb;++j) {
        const Vec2 a0=a.vertices[i], a1=a.vertices[(i+1)%a.nv];
        const Vec2 b0=b.vertices[j], b1=b.vertices[(j+1)%b.nv];
        if (b.nv>1) {
            try_points(a0,projected_material_point(a0-shift,b0,b1));
            if (a.nv==2) try_points(a1,projected_material_point(a1-shift,b0,b1));
        }
        if (a.nv>1) {
            try_points(projected_material_point(shift+b0,a0,a1),b0);
            if (b.nv==2) try_points(projected_material_point(shift+b1,a0,a1),b1);
        }
        if (a.nv>1 && b.nv>1) {
            const Vec2 da=a1-a0, db=b1-b0, v=shift+b0-a0;
            const double det=cross(da,db);
            if (det!=0) {
                const double t=cross(v,db)/det, u=cross(v,da)/det;
                if (t>=0 && t<=1 && u>=0 && u<=1) try_points(a0+t*da,b0+u*db);
            }
        }
    }
    const Vec2 d=(shift+pb)-pa;
    const double lever=norm(pa), step=std::hypot(hx,hy)+ht*lever;
    const double L=std::abs(shift.x)+std::abs(shift.y)+4*sh.r_max+step;
    // For z=(dx,dy) and angle increment t, write
    // d_true = d - z - t*J*pa + e, with |e| <= ht²|pa|/2 + guard.
    // The guard also charges the interpolation and trig errors of both
    // material points. Shrink R first, then lower-bound R²-|d-z-tJpa|²
    // by its affine part minus the upper bound on |z+tJpa|².
    const double inner=r-0.5*ht*ht*lever-guard-roundoff(8*L*(1+ht)*(1+ht));
    if (!(inner>0)) return false;
    const double m=inner*inner-norm2(d)-step*step-roundoff(16*L*L);
    owner.count=0;
    return add_cover_plane(owner,m,2*d.x*hx,2*d.y*hy,2*cross(pa,d)*ht);
}

inline bool multi_owner_covers_voxel(const UnionShape& sh,const TorusCellList& grid,
                                    const std::vector<PlacedParticle>& placed,const std::vector<int>& nbs,
                                    const RotatedTemplate& probe,const Voxel& v,
                                    double hx,double hy,double ht,double center_guard) {
    if (sh.extreme_scale || !grid.use_grid) return false;
    if (!(hx>=0 && hy>=0 && ht>=0 && center_guard>=0 &&
          std::isfinite(hx+hy+ht+center_guard))) return false;
    if (!sh.is_centered_disk && !cover_rotation_bound(v.tc)) return false;
    std::array<CoverOwner,7> owners;
    int n=0, attempts=0;
    const size_t m=sh.prims.size(), groups=sh.use_clusters ? sh.clusters.size() : 1;
    const double sweep=hx+hy+ht*sh.r_core_max+center_guard;
    for (int pid:nbs) {
        const auto& b=placed[pid];
        if (!sh.is_centered_disk && !cover_rotation_bound(b.theta,&b)) continue;
        const Vec2 shift{grid.min_img(b.x,v.xc),grid.min_img(b.y,v.yc)};
        for (size_t g=0;g<groups;++g) for (size_t h=0;h<groups;++h) {
            size_t a0=0,a1=m,b0=0,b1=m;
            if (sh.use_clusters) {
                const auto& ca=sh.clusters[g]; const auto& cb=sh.clusters[h];
                const double reach=ca.R+cb.R+sweep;
                if (norm2(shift+b.rot_tpl.cl_c[h]-probe.cl_c[g])>reach*reach) continue;
                a0=ca.start; a1=a0+ca.count; b0=cb.start; b1=b0+cb.count;
            }
            for (size_t i=a0;i<a1;++i) {
                Vec2 abuf[2];
                const auto ca=cover_core(sh,probe,i,abuf);
                for (size_t j=b0;j<b1;++j) {
                    Vec2 bbuf[2];
                    const auto cb=cover_core(sh,b.rot_tpl,j,bbuf);
                    const double reach=ca.bound+cb.bound+sweep;
                    if (norm2(shift+cb.center-ca.center)>reach*reach) continue;
                    if (++attempts>128) goto finish;
                    CoverOwner owner{};
                    bool possible;
                    if (ca.nv>2 && cb.nv>2) {
                        const auto& ma=probe.meta[i]; const auto& mb=b.rot_tpl.meta[j];
                        possible=polygon_cover_owner(sh,ma,ca.vertices,probe.norms.data()+ma.n_off,
                            mb,cb.vertices,b.rot_tpl.norms.data()+mb.n_off,shift,hx,hy,ht,center_guard,owner);
                    } else {
                        possible=material_ball_owner(sh,ca,cb,shift,hx,hy,ht,center_guard,owner);
                    }
                    if (!possible) continue;
                    if (owner.count==0) return true;
                    owners[n++]=owner;
                    if (n==static_cast<int>(owners.size())) goto finish;
                }
            }
        }
    }
finish:
    if (n<2) return false;
    const CoverPlane* chosen[7];
    int budget=128;
    return all_failures_excluded(owners.data(),n,0,chosen,budget);
}

// For a fixed primitive pair and periodic image, translations with PD > d
// form the interior of a convex configuration obstacle eroded by B_d. If
// this set contains all four rectangle corners, it contains their convex
// hull. Rotation of the probe core then costs at most R_core * min(ht,2).
// The primitive pair and image must stay the same over all four tests.
inline bool corner_owner_covers(const UnionShape& sh, const TorusCellList& grid,
                                const std::vector<PlacedParticle>& placed, const std::vector<int>& nbs,
                                const RotatedTemplate& probe, const Voxel& v,
                                double hx, double hy, double ht, double center_guard) {
    if (!(hx >= 0 && hy >= 0 && ht >= 0 && center_guard >= 0)) return false;
    const double inf = std::numeric_limits<double>::infinity();
    const double x[] = {std::nextafter(v.xc-hx, -inf), std::nextafter(v.xc+hx, inf)};
    const double y[] = {std::nextafter(v.yc-hy, -inf), std::nextafter(v.yc+hy, inf)};
    if (!std::isfinite(x[0]) || !std::isfinite(x[1]) ||
        !std::isfinite(y[0]) || !std::isfinite(y[1])) return false;
    const size_t m = sh.prims.size();
    const double ht_clamped = std::min(ht, 2.0);
    double delta_buf[16];
    std::vector<double> delta_vec;
    double* prim_delta = delta_buf;
    if (m > 16) { delta_vec.resize(m); prim_delta = delta_vec.data(); }
    for (size_t i = 0; i < m; ++i) {
        const double sweep = sh.prims[sh.cluster_order[i]].r_core * ht_clamped;
        const double d = sweep + center_guard + sh.geom_guard;
        prim_delta[i] = d + roundoff(d);
    }
    const bool use_cl = (sh.use_clusters && !sh.extreme_scale);

    for (int pid : nbs) {
        const auto& p = placed[pid];
        const auto& b = p.rot_tpl;
        auto nearest = [&](double a) { return a > grid.half_L ? -1 : a < -grid.half_L ? 1 : 0; };
        const int ix = nearest(p.x-v.xc), iy = nearest(p.y-v.yc);
        const int lim = grid.periodic_lim;
        for (int sx = grid.use_grid ? ix : -lim; sx <= (grid.use_grid ? ix : lim); ++sx) {
            for (int sy = grid.use_grid ? iy : -lim; sy <= (grid.use_grid ? iy : lim); ++sy) {
                std::array<PoseShift, 4> corners;
                int k = 0;
                for (double xc : x) for (double yc : y)
                    corners[k++] = {{grid.image_delta(p.x, xc, sx), grid.image_delta(p.y, yc, sy)},
                                    {xc, yc}, &p, grid.L};
                auto pair_covers = [&](size_t i, size_t j, double delta) {
                    auto covered = [&](const PoseShift& shift) {
                        if (sh.all_disks) {
                            const Vec2 a0{probe.rx[i], probe.ry[i]}, b0{b.rx[j], b.ry[j]};
                            if (sh.extreme_scale)
                                return exact_disk_gt(a0,b0,shift,sh.d_r[i],sh.d_r[j],delta);
                            return disk_gt(a0,b0,shift,sh.d_r[i],sh.d_r[j],delta,sh.squared_guard);
                        }
                        if (sh.all_capsules) {
                            const auto& a0 = probe.caps[i];
                            const auto& b0 = b.caps[j];
                            if (sh.extreme_scale) {
                                const Vec2 va[]{a0.v0,a0.v1}, vb[]{b0.v0,b0.v1};
                                return exact_core_gt(va,sh.c_is_disk[i]?1:2,vb,sh.c_is_disk[j]?1:2,
                                                     shift,sh.c_r[i],sh.c_r[j],delta);
                            }
                            return cap_gt(a0,b0,sh.c_is_disk[i],sh.c_is_disk[j],sh.c_r[i],sh.c_r[j],
                                          sh.c_br[i],sh.c_br[j],shift,delta,sh.geom_guard,sh.squared_guard);
                        }
                        const auto& ma = probe.meta[i];
                        const auto& mb = b.meta[j];
                        const auto *va = probe.verts.data()+ma.v_off, *vb = b.verts.data()+mb.v_off;
                        if (sh.extreme_scale)
                            return exact_core_gt(va,ma.nv,vb,mb.nv,shift,ma.r,mb.r,delta);
                        return prim_pd_gt(ma,va,probe.norms.data()+ma.n_off,mb,vb,b.norms.data()+mb.n_off,
                                          shift,delta,sh.geom_guard,sh.squared_guard);
                    };
                    return std::all_of(corners.begin(), corners.end(), covered);
                };
                if (use_cl) {
                    const size_t G = sh.clusters.size();
                    for (size_t gA = 0; gA < G; ++gA) {
                        const auto& clA = sh.clusters[gA];
                        const double rA = clA.R;
                        const Vec2 cA = probe.cl_c[gA];
                        for (size_t gB = 0; gB < G; ++gB) {
                            const auto& clB = sh.clusters[gB];
                            const double cR = rA + clB.R;
                            const double cdx = (b.cl_c[gB].x + corners[0].x) - cA.x;
                            const double cdy = (b.cl_c[gB].y + corners[0].y) - cA.y;
                            if (cdx * cdx + cdy * cdy >= cR * cR) continue;
                            const size_t a1 = clA.start + clA.count;
                            const size_t b1 = clB.start + clB.count;
                            for (size_t i = clA.start; i < a1; ++i) {
                                const double delta = prim_delta[i];
                                if (!std::isfinite(delta)) continue;
                                for (size_t j = clB.start; j < b1; ++j) {
                                    if (pair_covers(i, j, delta)) return true;
                                }
                            }
                        }
                    }
                } else {
                    for (size_t i = 0; i < m; ++i) {
                        const double delta = prim_delta[i];
                        if (!std::isfinite(delta)) continue;
                        for (size_t j = 0; j < m; ++j) {
                            if (pair_covers(i, j, delta)) return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}

} // namespace nonconvex_rsa
