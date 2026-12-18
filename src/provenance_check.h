#pragma once

#include <mc_control/mc_global_controller.h>
#include <set>
#include <string>
#include <vector>
#include "export_types.h"

namespace residual_policy
{
    // Compares the running controller against the base_controller_provenance a checkpoint
    // was trained with: controller and robot, installed configs, PD gains and binaries.
    struct ProvenanceReport
    {
            std::vector<std::string> mismatches; // refuse to arm
            std::vector<std::string> allowed;    // differ, but named in allowed_differences

            bool ok() const
            {
                return mismatches.empty();
            }
    };

    // allowed holds file roles (pd_gains, controller_config_2, ...), paths, controller_library, or
    // controller_binary, which waives every check on the controller's binaries.
    ProvenanceReport check_provenance(
        const Provenance &provenance, mc_control::MCGlobalController &gc, const std::set<std::string> &allowed);
} // namespace residual_policy
