// Checks RL-QP's ONNX inference and the residual map against the exporter's recorded trace.
#include <cstdio>
#include <mc_rtc/Configuration.h>
#include <mc_rtc/logging.h>
#include "exported.h"
#include "onnx_policy.h"
#include "position_residual.h"

namespace
{
    constexpr double action_tolerance   = 1e-5;
    constexpr double residual_tolerance = 1e-6;

    Eigen::VectorXd row(const mc_rtc::Configuration &rows, std::size_t i)
    {
        const std::vector<double> v = rows[i];
        return Eigen::Map<const Eigen::VectorXd>(v.data(), static_cast<Eigen::Index>(v.size()));
    }
} // namespace

int main(int argc, char **argv)
{
    namespace exported = residual_policy::exported;
    if (argc != 2)
    {
        std::fprintf(stderr, "usage: %s trace.json\n", argv[0]);
        return 2;
    }

    residual_policy::OnnxPolicy policy(
        std::string{RESIDUAL_POLICY_EXPORT_DIR} + "/" + exported::model_file,
        exported::model_sha256,
        exported::observation_dim(),
        {exported::residual.joints.begin(), exported::residual.joints.end()});
    const mc_rtc::Configuration trace(argv[1]);

    const auto observations = trace("observations");
    const auto actions      = trace("actions");
    const auto requested    = trace("requested_residual");

    double          action_error = 0.0, residual_error = 0.0;
    Eigen::VectorXd mapped(static_cast<Eigen::Index>(exported::residual_dim));
    for (std::size_t i = 0; i < observations.size(); ++i)
    {
        const auto runner_action = row(actions, i);
        action_error =
            std::max(action_error, (policy.evaluate(row(observations, i)) - runner_action).cwiseAbs().maxCoeff());

        // The trace's residual came from the runner's action, so map that one.
        residual_policy::map_action(exported::residual, runner_action, mapped);
        residual_error = std::max(residual_error, (mapped - row(requested, i)).cwiseAbs().maxCoeff());
    }

    std::printf(
        "%zu steps, %zu -> %zu: max |ONNX - runner| %.3g, |residual| %.3g\n",
        observations.size(),
        exported::observation_dim(),
        exported::residual_dim,
        action_error,
        residual_error);

    const bool ok = observations.size() > 0 && action_error < action_tolerance && residual_error < residual_tolerance;
    if (!ok) mc_rtc::log::error("policy parity failed");
    return ok ? 0 : 1;
}
