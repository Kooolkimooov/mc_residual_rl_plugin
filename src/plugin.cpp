#include "plugin.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <mc_control/GlobalPluginMacros.h>
#include <mc_control/MCController.h>
#include <mc_observers/ObserverPipeline.h>
#include <mc_rtc/gui/Button.h>
#include <mc_rtc/gui/Label.h>
#include <mc_rtc/gui/NumberSlider.h>
#include "exported.h"
#include "provenance_check.h"

namespace residual_policy
{
    namespace
    {
        const std::string name = "ResidualPolicy";

        std::vector<std::string> names(Span<const char *> items)
        {
            return {items.begin(), items.end()};
        }

        template <typename Fn> void replace_call(mc_rtc::DataStore &datastore, const std::string &key, Fn fn)
        {
            if (datastore.has(key)) datastore.remove(key);
            datastore.make_call(key, fn);
        }

        const char *to_string(CommandRobot robot)
        {
            return robot == CommandRobot::control ? "control" : "output";
        }

        std::string join(const std::vector<std::string> &items)
        {
            std::string out;
            for (const auto &item : items)
            {
                out += (out.empty() ? "" : "; ") + item;
            }
            return out;
        }
    } // namespace

    void ResidualPolicy::init(mc_control::MCGlobalController &gc, const mc_rtc::Configuration &config)
    {
        m_auto_arm                             = config("auto_arm", false);
        m_allow_degraded                       = config("allow_degraded", false);
        m_ramp_s                               = config("authority_ramp_s", 2.0);
        m_state_observer                       = config("state_observer", std::string{"KinematicInertial"});
        m_max_anchor_jump                      = config("max_anchor_jump", 0.05);
        const std::vector<std::string> allowed = config("allowed_differences", std::vector<std::string>{});
        m_allowed_differences                  = {allowed.begin(), allowed.end()};

        try
        {
            if (!(m_ramp_s > 0.0)) throw std::runtime_error("authority_ramp_s must be positive");
            if (!(m_max_anchor_jump > 0.0)) throw std::runtime_error("max_anchor_jump must be positive");
            const std::string command_robot = config("command_robot", std::string{"output"});
            if (command_robot == "output") m_command_robot = CommandRobot::output;
            else if (command_robot == "control") m_command_robot = CommandRobot::control;
            else throw std::runtime_error("command_robot must be output or control, not " + command_robot);
            m_filter_config = FilterConfig::load(config.has("filter") ? config("filter") : mc_rtc::Configuration{});

            // The layout is compiled in; only the model file is read, and it must hash as exported.
            m_policy = std::make_unique<OnnxPolicy>(
                std::string{RESIDUAL_POLICY_EXPORT_DIR} + "/" + exported::model_file,
                exported::model_sha256,
                exported::observation_dim(),
                names(exported::residual.joints));
            mc_rtc::log::success(
                "[{}] {} iteration {}: {} observations -> {} residual joints, {} filter, commands the {} robot",
                name,
                exported::task,
                exported::iteration,
                exported::observation_dim(),
                exported::residual_dim,
                to_string(m_filter_config->type),
                to_string(m_command_robot));
        }
        catch (const std::exception &error)
        {
            m_policy.reset();
            m_filter_config.reset();
            m_status = "inert: " + std::string{error.what()};
            mc_rtc::log::error("[{}] inert, the controller runs without a residual: {}", name, error.what());
        }
        bind(gc);
    }

    void ResidualPolicy::reset(mc_control::MCGlobalController &gc)
    {
        // A reset can rebuild or switch the controller: validate against the new one.
        bind(gc);
    }

    mc_control::GlobalPlugin::GlobalPluginConfiguration ResidualPolicy::configuration()
    {
        GlobalPluginConfiguration out;
        out.should_run_before = true; // undoes the control robot's residual, see CommandRobot
        out.should_run_after  = true;
        out.should_always_run = false;
        return out;
    }

    void ResidualPolicy::bind(mc_control::MCGlobalController &gc)
    {
        m_bound       = false;
        m_identity_ok = false;
        m_armed       = false;
        m_latched     = false;
        m_degraded    = false;
        m_estimate_ok = false;
        m_applying    = false;
        m_restore     = false; // the reset rebuilt the robot: nothing of ours is left in it
        m_pending_arm = m_auto_arm;
        m_tick        = 0;
        m_inferences  = 0;
        m_authority   = 0.0;
        m_previous_anchor.reset();
        m_previous_control_anchor.reset();
        m_previous_root.reset();
        m_input.kp.resize(0);
        m_input.kd.resize(0);
        m_observers.clear();
        m_anchor_frame = nullptr;

        if (m_policy)
        {
            try
            {
                auto &controller = gc.controller();

                const auto identity = check_provenance(exported::provenance, gc, m_allowed_differences);
                for (const auto &difference : identity.allowed)
                    mc_rtc::log::warning("[{}] allowed difference from training: {}", name, difference);
                m_identity_ok = identity.ok();
                m_identity    = m_identity_ok ? "matches training" : join(identity.mismatches);
                if (!m_identity_ok)
                    mc_rtc::log::error("[{}] differs from training, arming refused: {}", name, m_identity);

                const double ratio = exported::policy_dt / gc.timestep();
                m_ratio            = static_cast<std::size_t>(std::lround(ratio));
                if (m_ratio == 0 || std::abs(ratio - static_cast<double>(m_ratio)) > 1e-6)
                    throw std::runtime_error("policy period is not a multiple of the controller timestep");

                const auto joints = names(exported::residual.joints);
                m_observation =
                    std::make_unique<ObservationBuilder>(Span<Term>{exported::terms}, exported::root_body, controller);
                if (static_cast<std::size_t>(m_observation->dim()) != exported::observation_dim())
                    throw std::logic_error("the observation builder disagrees with the export's dimension");
                auto &commanded = command_robot(controller);
                m_residual      = std::make_unique<PositionResidual>(exported::residual, commanded);
                m_filter        = make_safety_filter(*m_filter_config, commanded, joints, gc.timestep());

                const auto &real = controller.realRobot();
                if (!real.hasBody(exported::root_body))
                    throw std::runtime_error(std::string{"the real robot has no body "} + exported::root_body);
                m_root      = real.bodyIndexByName(exported::root_body);
                m_ramp_step = gc.timestep() / m_ramp_s;
                if (exported::maximum_base_tilt_deg)
                    m_min_upright = std::cos(*exported::maximum_base_tilt_deg * M_PI / 180.0);
                m_gains_key = controller.robot().name() + "::GetPDGains";

                // The observers whose health gates the estimate, found once.
                for (const auto &pipeline : controller.observerPipelines())
                {
                    for (const auto &observer : pipeline.observers())
                    {
                        if (observer.observer().type() == m_state_observer)
                            m_observers.push_back({&pipeline, &observer});
                    }
                }
                if (m_observers.empty())
                    throw std::runtime_error("no observer pipeline runs a " + m_state_observer + " observer");

                // The controller's anchor frame, copied so after() never looks the key up.
                const auto anchor_key = "KinematicAnchorFrame::" + controller.robot().name();
                if (controller.datastore().has(anchor_key))
                    m_anchor_frame = controller.datastore().get<AnchorFrame>(anchor_key);
                else
                    mc_rtc::log::warning("[{}] no {}: anchor jumps go unwatched", name, anchor_key);

                const auto &ref_order = real.module().ref_joint_order();
                m_ref_indices.clear();
                m_real_indices.clear();
                for (const auto &joint : joints)
                {
                    const auto it = std::find(ref_order.begin(), ref_order.end(), joint);
                    if (it == ref_order.end() || !real.hasJoint(joint))
                        throw std::runtime_error("the real robot has no joint " + joint);
                    m_ref_indices.push_back(static_cast<std::size_t>(it - ref_order.begin()));
                    m_real_indices.push_back(real.jointIndexByName(joint));
                }

                const auto n      = static_cast<Eigen::Index>(joints.size());
                m_observation_log = Eigen::VectorXd::Zero(m_observation->dim());
                m_action          = Eigen::VectorXd::Zero(n);
                m_q_base          = Eigen::VectorXd::Zero(n);
                m_command         = Eigen::VectorXd::Zero(n);
                m_executed        = Eigen::VectorXd::Zero(n);
                m_input.q_base    = Eigen::VectorXd::Zero(n);
                m_input.q_des     = Eigen::VectorXd::Zero(n);
                m_input.qd_cmd    = Eigen::VectorXd::Zero(n);
                m_input.q         = Eigen::VectorXd::Zero(n);
                m_input.qd        = Eigen::VectorXd::Zero(n);
                m_bound           = true;
                m_status          = m_identity_ok ? "shadow" : "shadow, arming refused: " + m_identity;
            }
            catch (const std::exception &error)
            {
                m_status = "unbound: " + std::string{error.what()};
                mc_rtc::log::error("[{}] cannot run on this controller: {}", name, error.what());
            }
        }
        register_interfaces(gc);
    }

    void ResidualPolicy::before(mc_control::MCGlobalController &gc)
    {
        if (m_bound && m_observation) m_observation->sample_imu();

        // Future input residuals could use before() to add a learned correction to a
        // nominal reference (e.g. desired velocity) before the controller solves its QP.
        // Start from the fresh reference each tick and skip the joint correction in after()
        // for that mode. The current policies were trained on joint position outputs.

        // Put the base joints back before the controller runs from its robot. A controller
        // switch, which mc_rtc runs before this, starts the next controller from the commanded
        // joints, residual included.
        if (!m_restore) return;
        m_restore = false;
        m_residual->write(gc.controller().robot(), m_q_base);
    }

    void ResidualPolicy::after(mc_control::MCGlobalController &gc)
    {
        if (!m_bound) return;
        auto &controller = gc.controller();
        try
        {
            const bool estimate = estimate_valid(controller);
            if (!estimate && (m_armed || m_authority > 0.0)) cut("the state estimate failed or jumped", false);
            m_estimate_ok = estimate;
            if (estimate && !within_operating_limits(controller)) cut("the root left training's fall limits", true);

            auto &commanded = command_robot(controller);
            m_residual->read(commanded, m_q_base);
            if (m_tick++ % m_ratio == 0 && estimate && !m_latched) infer(controller);
            if (m_pending_arm && !m_armed && !m_latched) arm();

            m_authority += std::clamp((m_armed ? 1.0 : 0.0) - m_authority, -m_ramp_step, m_ramp_step);
            m_applying = m_authority > 0.0;

            // In shadow the full residual goes through the filter, for the log only.
            fill_filter_input(controller);
            m_input.q_des       = m_q_base + (m_applying ? m_authority : 1.0) * m_residual->requested();
            const auto &command = m_filter->filter(m_input, m_applying);
            const auto &report  = m_filter->report();
            m_command           = command;
            if (report.failed) cut(report.failure, false);

            if (m_applying)
            {
                m_residual->write(commanded, m_command);
                m_restore  = m_command_robot == CommandRobot::control;
                // The policy's next observation uses the joint offset after ramping and filtering.
                m_executed = m_command - m_q_base;
            }
            else
            {
                m_executed.setZero();
            }
        }
        catch (const std::exception &error)
        {
            cut(std::string{"error: "} + error.what(), true);
            m_executed.setZero();
        }
    }

    void ResidualPolicy::infer(mc_control::MCController &controller)
    {
        // mjlab's actions term is the previous executed residual.
        const auto &observation = m_observation->update(m_executed);
        m_observation_log       = observation;
        if (!observation.allFinite())
        {
            cut("non-finite observation", true);
            return;
        }

        const auto start = std::chrono::steady_clock::now();
        m_action         = m_policy->evaluate(observation);
        m_inference_us   = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        if (!m_action.allFinite())
        {
            cut("non-finite action", true);
            return;
        }
        ++m_inferences;

        m_degraded = m_observation->degraded();
        if (m_degraded && !m_allow_degraded)
        {
            // Ramp out holding the last request; the stand-in observation is not trusted.
            if (m_armed)
            {
                m_armed  = false;
                m_status = "ramping out, degraded inputs: " + join(m_observation->degraded_terms());
                mc_rtc::log::warning("[{}] {}", name, m_status);
            }
            return;
        }
        m_residual->request(m_action);
    }

    bool ResidualPolicy::arm()
    {
        std::string refused;
        if (!m_bound)
            refused = m_status;
        else if (!m_identity_ok)
            refused = "differs from training: " + m_identity;
        else if (m_latched)
            refused = "latched until reset";
        else if (m_inferences == 0)
            refused = "no inference yet";
        else if (!m_estimate_ok)
            refused = "the state estimate is not valid";
        else if (m_degraded && !m_allow_degraded)
            refused = "degraded inputs: " + join(m_observation->degraded_terms());
        else if (m_filter_config->torque_limit && m_input.kp.size() == 0)
            refused = "torque_limit is set but the drive's PD gains are unknown";

        if (!refused.empty())
        {
            // A pending auto-arm retries quietly every tick.
            if (!m_pending_arm) mc_rtc::log::error("[{}] not arming: {}", name, refused);
            return false;
        }
        if (!m_armed)
        {
            mc_rtc::log::warning("[{}] armed", name);
            m_observation->zero_heading();
        }
        m_armed  = true;
        m_status = "armed";
        return true;
    }

    void ResidualPolicy::disarm(const std::string &reason)
    {
        m_pending_arm = false;
        if (!m_armed) return;
        m_armed  = false;
        m_status = "ramping out (" + reason + ")";
        mc_rtc::log::warning("[{}] disarmed: {}", name, reason);
    }

    void ResidualPolicy::cut(const std::string &reason, bool latch)
    {
        const bool active = m_armed || m_authority > 0.0;
        m_armed           = false;
        m_authority       = 0.0;
        m_applying        = false;
        if (latch)
        {
            if (!m_latched) mc_rtc::log::error("[{}] cut and latched until reset: {}", name, reason);
            m_latched     = true;
            m_pending_arm = false;
            m_residual->reset();
            m_status = "latched (" + reason + ")";
        }
        else if (active)
        {
            mc_rtc::log::error("[{}] cut: {}", name, reason);
            m_status = "cut (" + reason + ")";
        }
    }

    bool ResidualPolicy::estimate_valid(mc_control::MCController &controller)
    {
        const bool healthy = std::any_of(
            m_observers.begin(),
            m_observers.end(),
            [](const WatchedObserver &w)
            {
                const auto &pipeline = *w.pipeline;
                return pipeline.runObservers() && pipeline.updateObservers() && pipeline.success() &&
                       w.observer->update() && w.observer->success();
            });

        // A pose estimate that moves further in one tick than the observer's anchor threshold
        // has jumped; KinematicInertial then also skips its velocity update.
        const auto &real   = controller.realRobot();
        const auto &root   = real.mbc().bodyPosW[m_root];
        bool        smooth = true;
        if (m_previous_root) smooth = (root.translation() - m_previous_root->translation()).norm() <= m_max_anchor_jump;
        m_previous_root = root;

        // The observer's own rule, on both robots: an anchor that moved further than the threshold.
        if (m_anchor_frame)
        {
            auto jumped = [this](const mc_rbdyn::Robot &robot, std::optional<sva::PTransformd> &previous)
            {
                const auto anchor = m_anchor_frame(robot);
                const bool out =
                    previous && (anchor.translation() - previous->translation()).norm() > m_max_anchor_jump;
                previous = anchor;
                return out;
            };
            const bool control  = jumped(controller.robot(), m_previous_control_anchor);
            const bool measured = jumped(real, m_previous_anchor);
            smooth              = smooth && !control && !measured;
        }
        return healthy && smooth && root.translation().allFinite();
    }

    bool ResidualPolicy::within_operating_limits(const mc_control::MCController &controller) const
    {
        const auto &root = controller.realRobot().mbc().bodyPosW[m_root];
        if (exported::minimum_root_height && !(root.translation().z() >= *exported::minimum_root_height)) return false;
        // sva rotations map world into body: (2, 2) is the cosine of the tilt from upright.
        return !exported::maximum_base_tilt_deg || root.rotation()(2, 2) >= m_min_upright;
    }

    void ResidualPolicy::fill_filter_input(mc_control::MCController &controller)
    {
        const auto &output  = command_robot(controller);
        const auto &real    = controller.realRobot();
        const auto  n       = m_q_base.size();
        const auto &enc     = real.encoderValues();
        const auto &enc_vel = real.encoderVelocities();
        const auto  ref_n   = real.module().ref_joint_order().size();

        m_input.output = &output;
        m_input.q_base = m_q_base;
        for (Eigen::Index i = 0; i < n; ++i)
        {
            const auto k      = static_cast<std::size_t>(i);
            m_input.qd_cmd[i] = output.mbc().alpha[m_residual->mbc_indices()[k]][0];
            m_input.q[i]      = enc.size() == ref_n ? enc[m_ref_indices[k]] : real.mbc().q[m_real_indices[k]][0];
            m_input.qd[i] =
                enc_vel.size() == ref_n ? enc_vel[m_ref_indices[k]] : real.mbc().alpha[m_real_indices[k]][0];
        }

        // The drive's gains, as mc_mujoco publishes them; queried until known, which arming waits for.
        if (!m_filter_config->torque_limit || m_input.kp.size() == n || !controller.datastore().has(m_gains_key))
            return;
        std::vector<double> kp, kd;
        if (!controller.datastore().call<bool>(m_gains_key, kp, kd) || kp.size() != ref_n || kd.size() != ref_n) return;
        m_input.kp.resize(n);
        m_input.kd.resize(n);
        for (Eigen::Index i = 0; i < n; ++i)
        {
            m_input.kp[i] = kp[m_ref_indices[static_cast<std::size_t>(i)]];
            m_input.kd[i] = kd[m_ref_indices[static_cast<std::size_t>(i)]];
        }
    }

    mc_rbdyn::Robot &ResidualPolicy::command_robot(mc_control::MCController &controller) const
    {
        return m_command_robot == CommandRobot::control ? controller.robot() : controller.outputRobot();
    }

    void ResidualPolicy::register_interfaces(mc_control::MCGlobalController &gc)
    {
        auto &controller = gc.controller();
        auto &datastore  = controller.datastore();
        replace_call(datastore, name + "::Arm", [this]() { return arm(); });
        replace_call(datastore, name + "::Disarm", [this]() { disarm("requested"); });
        replace_call(datastore, name + "::Armed", [this]() { return m_armed; });
        replace_call(datastore, name + "::Authority", [this]() { return m_authority; });
        replace_call(datastore, name + "::Status", [this]() { return m_status; });

        auto &logger = controller.logger();
        logger.removeLogEntries(this);
        logger.addLogEntry(name + "_status", this, [this]() -> const std::string & { return m_status; });
        logger.addLogEntry(name + "_authority", this, [this]() { return m_authority; });
        if (m_bound)
        {
            const auto &filter = *m_filter;
            logger.addLogEntry(name + "_inference_us", this, [this]() { return m_inference_us; });
            logger.addLogEntry(
                name + "_observation", this, [this]() -> const Eigen::VectorXd & { return m_observation_log; });
            logger.addLogEntry(name + "_action", this, [this]() -> const Eigen::VectorXd & { return m_action; });
            logger.addLogEntry(
                name + "_requested", this, [this]() -> const Eigen::VectorXd & { return m_residual->requested(); });
            logger.addLogEntry(name + "_command", this, [this]() -> const Eigen::VectorXd & { return m_command; });
            logger.addLogEntry(name + "_executed", this, [this]() -> const Eigen::VectorXd & { return m_executed; });
            logger.addLogEntry(
                name + "_filter_position_active", this, [&filter]() { return filter.report().position_active; });
            logger.addLogEntry(
                name + "_filter_torque_active", this, [&filter]() { return filter.report().torque_active; });
            logger.addLogEntry(
                name + "_filter_collision_active", this, [&filter]() { return filter.report().collision_active; });
            logger.addLogEntry(
                name + "_filter_min_distance", this, [&filter]() { return filter.report().min_distance; });
            logger.addLogEntry(
                name + "_filter_max_correction", this, [&filter]() { return filter.report().max_correction; });
        }

        auto gui = controller.gui();
        if (!gui) return;
        gui->removeCategory({"Plugins", name});
        gui->addElement(
            {"Plugins", name},
            mc_rtc::gui::Label("Status", [this]() { return m_status; }),
            mc_rtc::gui::Label("Training identity", [this]() { return m_identity; }),
            mc_rtc::gui::Label("Authority", [this]() { return std::to_string(m_authority); }),
            mc_rtc::gui::Label("Command robot", [this]() { return std::string{to_string(m_command_robot)}; }),
            mc_rtc::gui::Button("Arm", [this]() { arm(); }),
            mc_rtc::gui::Button("Disarm", [this]() { disarm("requested"); }));
        if (!m_bound) return;

        // The policy's residual per joint [rad], before authority and the filter, on a slider
        // spanning training's clip range. NumberSlider has no read-only form: the setter
        // ignores the value, so a dragged slider snaps back on the next GUI update.
        const auto &map = exported::residual;
        for (std::size_t i = 0; i < map.joints.size; ++i)
        {
            const auto index = static_cast<Eigen::Index>(i);
            gui->addElement(
                {"Plugins", name, "Residual"},
                mc_rtc::gui::NumberSlider(
                    map.joints[i],
                    [this, index]() { return m_residual->requested()(index); },
                    [](double) {},
                    map.clip_lower[i],
                    map.clip_upper[i]));
        }
    }
} // namespace residual_policy

EXPORT_MC_RTC_PLUGIN("ResidualPolicy", residual_policy::ResidualPolicy)
