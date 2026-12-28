#pragma once

// Thin compatibility header forwarding into the 3-layer core (engines/rf/*).
// Layer 1 (Physics):       ../rf/physics.hpp
// Layer 2 (Acceleration):  ../rf/spatial_index.hpp, ../rf/multi_owner_cover.hpp, ../rf/envelope_engine.hpp
// Layer 3 (Geometry):      ../rf/geometry_adapters.hpp

#include "../rf/envelope_engine.hpp"
#include "../rf/geometry_adapters.hpp"
#include "../rf/physics.hpp"

namespace general_rf {

using PairVerdict = rf::PairVerdict;
using PairAuditResult = rf::PairAuditResult;
using GeneralConfig = rf::SolverConfig;
using GeneralEvent = rf::StepEvent;
using GeneralResult = rf::SolverResult;
using Pose3 = rf::Pose3;
using ShapeDefAdapter = rf::ShapeDefAdapter;
using UnionShapeAdapter = rf::UnionShapeAdapter;
using PolarFourierAdapter = rf::PolarFourierAdapter;

template <class Adapter>
using GeneralRfSolver = rf::AdaptiveEnvelopeSolver<Adapter>;

} // namespace general_rf
