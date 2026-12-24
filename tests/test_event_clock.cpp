// The uniform variate can be exactly zero. Never commit a proposal at that time.
#include "engines/atlas/atlas.hpp"
using namespace nonconvex_rsa;

int main() {
    double t = 1.0;
    if (advance_event_time(t, 0., 1.) || advance_event_time(t, .5, 0.) ||
        advance_event_time(t, .5, 1.e300) || advance_event_time(t, .5, 1.e-310) ||
        t != 1.0 || !advance_event_time(t, .5, 1.) || t != 1.0 + std::log(2.0)) return 1;

    constexpr uint64_t zero = 0ULL - 2 * 0x9e3779b97f4a7c15ULL;
    constexpr uint64_t seed = zero ^ 0x517CC1B727220A95ULL;
    if (Rng64(zero).uniform01() != 0.) return 2;
    UnionShape disk;
    disk.id = "disk";
    Primitive c;
    c.kind = PrimKind::Disk;
    c.r = .5;
    c.nv = 1;
    c.v[0] = {0., 0.};
    disk.prims = {c};
    disk.compile(false);
    auto stopped = [](const SimResult& r) {
        return r.endpoint_status == "unresolved_event_time" &&
               !r.prefill_proposals && !r.prefill_accepted && !r.voxel_proposals &&
               !r.final_accepted && r.arrival_taus.empty() && r.final_coverage == 0.;
    };
    for (double cut : {0., 1.}) {
        for (auto arm : {"standard", "global", "indexed", "single_owner"}) {
            SimTask task;
            task.L = 8.;
            task.seed = seed;
            task.tau_prefill = cut;
            task.dump_poses = true;
            task.voxel_strategy = parse_voxel_strategy(arm);
            if (!stopped(run_single_task(disk, task))) return 3;
            task.voxel_finish = false;
            if (!stopped(run_single_task(disk, task))) return 4;
        }
        RacemicTask mix;
        mix.L = 8.;
        mix.seed = seed;
        mix.tau_prefill = cut;
        mix.dump_poses = true;
        if (!stopped(run_racemic_task(disk, disk, mix))) return 5;
        if (cut == 0.) {
            mix.seed = zero ^ 0x243F6A8885A308D3ULL;
            if (!stopped(run_racemic_task(disk, disk, mix))) return 6;
        }
    }
    std::cout << "Atlas event clock PASS\n";
}
