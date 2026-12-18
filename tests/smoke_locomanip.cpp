// Runs the base controller under mc_rtc's Ticker, alone and with ResidualPolicy, and compares.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mc_control/MCController.h>
#include <mc_control/Ticker.h>
#include <optional>
#include <string>
#include <vector>
#include "exported.h"

namespace
{
    constexpr double max_anchor_jump = 0.05; // LocomanipController's maxAnchorFrameDiscontinuity
    constexpr double gravity         = 9.81;

    int fail(const std::string &message)
    {
        std::fprintf(stderr, "FAIL: %s\n", message.c_str());
        return 1;
    }

    // The Ticker only simulates encoders and the FloatingBase sensor. Feed the IMUs from the
    // output robot as a kinematic simulation would: orientation, angular velocity, gravity.
    void simulate_imus(mc_control::MCGlobalController &gc)
    {
        for (const auto &robot : gc.controller().outputRobots())
        {
            mc_control::MCGlobalController::QuaternionMap orientations;
            std::map<std::string, Eigen::Vector3d>        angular, linear;
            for (const auto &sensor : robot.bodySensors())
            {
                if (sensor.name() == "FloatingBase") continue;
                const auto X_0_s = sensor.X_b_s() * robot.bodyPosW(sensor.parentBody());
                orientations.emplace(sensor.name(), Eigen::Quaterniond{X_0_s.rotation()});
                angular.emplace(sensor.name(), (sensor.X_b_s() * robot.bodyVelB(sensor.parentBody())).angular());
                linear.emplace(sensor.name(), X_0_s.rotation() * Eigen::Vector3d{0.0, 0.0, gravity});
            }
            gc.setSensorOrientations(robot.name(), orientations);
            gc.setSensorAngularVelocities(robot.name(), angular);
            gc.setSensorLinearAccelerations(robot.name(), linear);
        }
    }

    // Largest |q| difference on the residual joints between the controller's robot and mc_rtc's
    // output robot. command_robot: control writes the residual into the former only.
    double command_gap(mc_control::MCController &controller)
    {
        const auto &control = controller.robot();
        const auto &output  = controller.outputRobot();
        double      gap     = 0.0;
        for (const auto *joint : residual_policy::exported::residual.joints)
        {
            gap = std::max(gap,
                           std::abs(control.mbc().q[control.jointIndexByName(joint)][0]
                                    - output.mbc().q[output.jointIndexByName(joint)][0]));
        }
        return gap;
    }

    std::vector<double> output_q(mc_control::MCGlobalController &gc)
    {
        std::vector<double> out;
        for (const auto &joint : gc.controller().outputRobot().mbc().q)
            out.insert(out.end(), joint.begin(), joint.end());
        return out;
    }

    // KinematicInertial's anchor-jump rule, on the control and the real robot.
    struct AnchorWatch
    {
            std::optional<Eigen::Vector3d> control, real;
            int                            jumps = 0;

            void update(mc_control::MCController &controller)
            {
                const auto key = "KinematicAnchorFrame::" + controller.robot().name();
                if (!controller.datastore().has(key)) return;
                auto step = [&](const mc_rbdyn::Robot &robot, std::optional<Eigen::Vector3d> &previous)
                {
                    const Eigen::Vector3d p = controller.datastore().call<sva::PTransformd>(key, robot).translation();
                    if (previous && (p - *previous).norm() > max_anchor_jump) ++jumps;
                    previous = p;
                };
                step(controller.robot(), control);
                step(controller.realRobot(), real);
            }
    };

    struct Run
    {
            std::vector<std::vector<double>> outputs;
            int                              anchor_jumps = 0;
            double                           max_command_gap = 0.0;
    };

    // check(step, controller) runs after every step; a non-empty answer fails the run.
    template <typename Check>
    std::optional<std::string> run(const std::string &configuration, long steps, Run &out, Check check)
    {
        mc_control::Ticker::Configuration config;
        config.mc_rtc_configuration = configuration;
        config.no_sync              = true;
        mc_control::Ticker ticker(config);
        auto              &gc = ticker.controller();

        AnchorWatch anchors;
        const long  reset_at = steps / 8;
        for (long i = 0; i < steps; ++i)
        {
            simulate_imus(gc);
            if (!ticker.step()) return "controller stopped at step " + std::to_string(i);
            out.outputs.push_back(output_q(gc));
            out.max_command_gap = std::max(out.max_command_gap, command_gap(gc.controller()));
            if (i == reset_at + 1) anchors = {};
            anchors.update(gc.controller());
            if (auto error = check(i, gc.controller())) return error;
            // The reset rebuilds the controller, as mc_mjlab's episode resets do.
            if (i == reset_at) ticker.reset();
        }
        out.anchor_jumps = anchors.jumps;
        return std::nullopt;
    }
} // namespace

int main(int argc, char **argv)
{
    if (argc != 5)
    {
        std::fprintf(stderr, "usage: %s plugin.yaml base.yaml shadow|armed|control|refused steps\n", argv[0]);
        return 2;
    }
    const std::string mode  = argv[3];
    const long        steps = std::atol(argv[4]);
    if (mode != "shadow" && mode != "armed" && mode != "control" && mode != "refused")
        return fail("mode must be shadow, armed, control or refused");
    // armed and control both auto-arm; control writes into the controller's robot.
    const bool arming = mode == "armed" || mode == "control";
    const long reset_at = steps / 8;

    Run base;
    if (auto error =
            run(argv[2], steps, base, [](long, mc_control::MCController &) { return std::optional<std::string>{}; }))
        return fail("base alone: " + *error);
    if (base.anchor_jumps > 0)
        return fail("the base alone jumped its anchor frame " + std::to_string(base.anchor_jumps) + " times");

    const double dt       = 0.002;
    double       last     = 0.0;
    double       max_rise = 0.0;
    long         armed_at = -1;
    std::string  status;
    Run          with;
    auto         check = [&](long i, mc_control::MCController &controller) -> std::optional<std::string>
    {
        auto &ds = controller.datastore();
        if (!ds.has("ResidualPolicy::Status")) return "the plugin did not load";
        status                 = ds.call<std::string>("ResidualPolicy::Status");
        const double authority = ds.call<double>("ResidualPolicy::Authority");
        const bool   armed     = ds.call<bool>("ResidualPolicy::Armed");
        if (status.rfind("inert", 0) == 0 || status.rfind("unbound", 0) == 0) return "plugin " + status;
        if (status.rfind("latched", 0) == 0 || status.rfind("cut", 0) == 0)
            return "step " + std::to_string(i) + ": " + status;
        if (!arming && (armed || authority != 0.0)) return "armed at step " + std::to_string(i) + " in " + mode;
        if (mode == "refused" && status.find("arming refused") == std::string::npos)
            return "the identity check passed with an unrecorded controller config: " + status;
        if (mode == "refused" && i == 10 && ds.call<bool>("ResidualPolicy::Arm")) return "Arm succeeded on a mismatch";
        // The reset rebinds at zero authority; one ramp step may follow in the same tick.
        if (i == reset_at + 1 && authority > dt / 2.0 + 1e-12) return "authority survived the reset";
        if (i > reset_at + 1) max_rise = std::max(max_rise, authority - last);
        if (armed && armed_at < 0 && i > reset_at) armed_at = i;
        last = authority;
        if (i == steps - 1)
        {
            // One residual slider per joint; serializing the GUI runs every getter.
            auto &gui = *controller.gui();
            for (const auto *joint : residual_policy::exported::residual.joints)
                if (!gui.hasElement({"Plugins", "ResidualPolicy", "Residual"}, joint))
                    return std::string{"no residual slider for "} + joint;
            std::vector<char> buffer;
            if (gui.update(buffer) == 0) return "the GUI did not serialize";
        }
        return std::nullopt;
    };
    if (auto error = run(argv[1], steps, with, check)) return fail(*error);

    long first_difference = -1;
    for (std::size_t i = 0; i < with.outputs.size() && first_difference < 0; ++i)
    {
        if (with.outputs[i] != base.outputs[i]) first_difference = static_cast<long>(i);
    }
    std::printf(
        "%s: %ld steps, status \"%s\", authority %.3f, armed at %ld, max rise %.2g/step, outputs differ from step %ld, "
        "anchor jumps %d, control-output gap %.3g rad\n",
        mode.c_str(),
        steps,
        status.c_str(),
        last,
        armed_at,
        max_rise,
        first_difference,
        with.anchor_jumps,
        with.max_command_gap);

    if (with.anchor_jumps > 0) return fail("the anchor frame jumped with the plugin");
    if (!arming)
    {
        if (first_difference >= 0) return fail("shadow changed the output at step " + std::to_string(first_difference));
        return 0;
    }
    if (armed_at < 0 || last < 1.0) return fail("auto_arm never reached full authority");
    if (max_rise > dt / 2.0 + 1e-12) return fail("authority rose faster than the 2 s ramp");
    if (mode == "control")
    {
        // The Ticker simulates the sensors from the output robot, so the base controller runs as
        // if alone exactly when the residual stays out of the output robot and out of the QP.
        // LocomanipController restores its QP joints itself at the start of run() whenever it
        // applied its torque feedforward, which would also undo the residual: this checks the
        // result, not the plugin's own restore in before().
        if (first_difference >= 0)
            return fail("commanding the control robot changed mc_rtc's output from step "
                        + std::to_string(first_difference) + ": the QP integrated the residual");
        if (!(with.max_command_gap > 0.0)) return fail("the residual never reached the controller's robot");
        return 0;
    }
    if (first_difference < 0) return fail("the armed residual never reached the output");
    return 0;
}
