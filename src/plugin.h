#pragma once

#include <functional>
#include <mc_control/GlobalPlugin.h>
#include <mc_observers/ObserverPipeline.h>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include "observation.h"
#include "onnx_policy.h"
#include "position_residual.h"
#include "safety_filter.h"

namespace residual_policy
{
    // The robot whose joints the interface sends to the drives, which the plugin writes into.
    enum class CommandRobot
    {
        // mc_rtc's output robot, past the converter, the module's post-processing and the
        // plugins: interfaces that read MCGlobalController::robot() (mc_mujoco).
        output,
        // The controller's own robot, before all of these: interfaces that read
        // controller().robot(). That robot is also the QP's state, so the plugin
        // puts the base joints back in before(), and the QP never integrates the residual.
        control,
    };

    // Runs one exported mc_mjlab residual policy on top of the unmodified base controller.
    // after() sees the robots once the controller has solved and been converted, the point
    // where mc_mjlab adds the residual; a safety filter bounds what is sent. The export is
    // compiled in (exported.h). bind() resolves every name and allocates every buffer, so
    // after() only reads state, infers, filters and writes.
    class ResidualPolicy : public mc_control::GlobalPlugin
    {
        public:
            void init(mc_control::MCGlobalController &gc, const mc_rtc::Configuration &config) override;
            void reset(mc_control::MCGlobalController &gc) override;
            void before(mc_control::MCGlobalController &gc) override;
            void                      after(mc_control::MCGlobalController &gc) override;
            GlobalPluginConfiguration configuration() override;

        private:
            void bind(mc_control::MCGlobalController &gc);
            void infer(mc_control::MCController &controller);
            bool arm();
            void disarm(const std::string &reason);
            void cut(const std::string &reason, bool latch);
            bool estimate_valid(mc_control::MCController &controller);
            bool within_operating_limits(const mc_control::MCController &controller) const;
            void fill_filter_input(mc_control::MCController &controller);
            void register_interfaces(mc_control::MCGlobalController &gc);
            mc_rbdyn::Robot &command_robot(mc_control::MCController &controller) const;

            // Configuration
            bool                        m_auto_arm        = false;
            bool                        m_allow_degraded  = false;
            double                      m_ramp_s          = 2.0;
            std::string                 m_state_observer  = "KinematicInertial";
            double                      m_max_anchor_jump = 0.05;
            CommandRobot                m_command_robot   = CommandRobot::output;
            std::set<std::string>       m_allowed_differences;
            std::optional<FilterConfig> m_filter_config; // set by init

            // Loaded once
            std::unique_ptr<OnnxPolicy> m_policy;

            // Bound to the running controller, rebuilt on reset
            std::unique_ptr<ObservationBuilder> m_observation;
            std::unique_ptr<PositionResidual>   m_residual;
            std::unique_ptr<SafetyFilter>       m_filter;
            std::vector<std::size_t>            m_ref_indices; // residual joints in refJointOrder
            std::vector<unsigned int>           m_real_indices;
            FilterInput                         m_input;

            // Resolved at bind
            using AnchorFrame = std::function<sva::PTransformd(const mc_rbdyn::Robot &)>;
            struct WatchedObserver
            {
                    const mc_observers::ObserverPipeline                   *pipeline;
                    const mc_observers::ObserverPipeline::PipelineObserver *observer;
            };
            std::vector<WatchedObserver> m_observers;
            AnchorFrame                  m_anchor_frame; // empty when the controller registers none
            unsigned int                 m_root        = 0;
            double                       m_ramp_step   = 0.0;
            double                       m_min_upright = -1.0; // cos of training's tilt limit
            std::string                  m_gains_key;

            std::string m_status       = "not initialized";
            std::string m_identity     = "unchecked";
            bool        m_bound        = false;
            bool        m_identity_ok  = false;
            bool        m_armed        = false;
            bool        m_pending_arm  = false;
            bool        m_latched      = false;
            bool        m_degraded     = false;
            bool        m_estimate_ok  = false;
            bool        m_applying     = false;
            bool        m_restore      = false; // the control robot carries a residual to undo
            std::size_t m_ratio        = 1;
            std::size_t m_tick         = 0;
            std::size_t m_inferences   = 0;
            double      m_authority    = 0.0;
            double      m_inference_us = 0.0;

            std::optional<sva::PTransformd> m_previous_anchor, m_previous_control_anchor;
            std::optional<sva::PTransformd> m_previous_root;

            Eigen::VectorXd m_observation_log;
            Eigen::VectorXd m_action;
            Eigen::VectorXd m_q_base;
            Eigen::VectorXd m_command;
            Eigen::VectorXd m_executed; // q_cmd - q_base as sent; zero when nothing is sent
    };
} // namespace residual_policy
