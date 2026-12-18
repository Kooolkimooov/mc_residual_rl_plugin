#pragma once

#include <Eigen/Core>
#include <limits>
#include <mc_rbdyn/Collision.h>
#include <mc_rbdyn/Robot.h>
#include <mc_rtc/Configuration.h>
#include <memory>
#include <string>
#include <vector>

namespace residual_policy
{
    // The safety filter that bounds the residual: filter.type in the plugin config, required.
    enum class FilterType
    {
        // Stateless. base + residual bit for bit unless a limit binds, then the closest
        // command within the limits: one eigen-quadprog QP.
        closest_safe,
        // Stateful. A private robot copy tracks base + residual through mc_rtc's QP solver,
        // with its joint-limit dampers and self-collision constraints: smoothed and late.
        mc_rtc_qp,
    };

    const char *to_string(FilterType type);
    // A filter.type value; throws on anything else, the old names included.
    FilterType parse_filter_type(const std::string &value);

    struct FilterConfig
    {
            // No default: a filter is always chosen, in the config or by the caller.
            explicit FilterConfig(FilterType type) : type(type)
            {}

            FilterType type;
            double     position_margin  = 0.02;   // [rad] kept from each joint position bound
            bool       torque_limit     = false;  // bound kp(q_cmd - q) + kd(qd_cmd - qd) by the effort limits
            double     gamma            = 1.0;    // closest_safe: share of the collision margin closable per tick
            double     stiffness        = 9.0e4;  // mc_rtc_qp: posture stiffness, damping 2 sqrt(stiffness)
            double     weight           = 1000.0; // mc_rtc_qp: posture task weight
            double     velocity_percent = 1.0;    // mc_rtc_qp: share of the joint velocity limits
            // Self-collision pairs; empty means the robot module's minimal self-collision set.
            std::vector<mc_rbdyn::Collision> collisions;

            // Throws when type is missing or unknown, or a value is out of range.
            static FilterConfig load(const mc_rtc::Configuration &config);
    };

    // One tick's inputs, in residual-joint order.
    struct FilterInput
    {
            const mc_rbdyn::Robot *output = nullptr; // the command robot, holding the base command
            Eigen::VectorXd        q_base;           // base command
            Eigen::VectorXd        q_des;            // base command plus the authority-scaled residual
            Eigen::VectorXd        qd_cmd;           // commanded joint velocity
            Eigen::VectorXd        q, qd;            // measured joint position and velocity
            Eigen::VectorXd        kp, kd;           // drive gains; empty when unknown
    };

    struct FilterReport
    {
            int         position_active  = 0; // residual joints held at a position bound
            int         torque_active    = 0; // residual joints held at a torque bound
            int         collision_active = 0; // collision constraints at their bound
            double      min_distance     = std::numeric_limits<double>::infinity();
            double      max_correction   = 0.0; // max |q_cmd - q_des|
            bool        failed           = false;
            std::string failure;
    };

    // Per-joint interval on q_cmd from position and torque limits. Each limit is first
    // widened to contain q_base, so the filter only ever restricts the residual.
    class JointBox
    {
        public:
            JointBox(const mc_rbdyn::Robot &robot, const std::vector<std::string> &joints, const FilterConfig &config);

            void update(const FilterInput &in);
            // out = q clamped into the box; out may alias q.
            void clamp(const Eigen::VectorXd &q, Eigen::VectorXd &out, FilterReport &report) const;

            const Eigen::VectorXd &lower() const
            {
                return m_lower;
            }
            const Eigen::VectorXd &upper() const
            {
                return m_upper;
            }
            // True when the bound q sits on is the position bound rather than the torque bound.
            bool at_position_bound(Eigen::Index i, double q) const
            {
                return q <= m_position_lower[i] || q >= m_position_upper[i];
            }

        private:
            bool            m_torque_limit;
            Eigen::VectorXd m_q_min, m_q_max, m_tau_min, m_tau_max;
            Eigen::VectorXd m_lower, m_upper;
            Eigen::VectorXd m_position_lower, m_position_upper;
    };

    class SafetyFilter
    {
        public:
            virtual ~SafetyFilter() = default;

            // The command for this tick. When not applying (shadow, zero authority) the result
            // is only logged; a stateful filter re-seeds itself from the base command.
            virtual const Eigen::VectorXd &filter(const FilterInput &in, bool applying) = 0;

            const FilterReport &report() const
            {
                return m_report;
            }

        protected:
            FilterReport    m_report;
            Eigen::VectorXd m_command;
    };

    std::unique_ptr<SafetyFilter> make_safety_filter(
        const FilterConfig &config, const mc_rbdyn::Robot &output, const std::vector<std::string> &joints, double dt);

    std::unique_ptr<SafetyFilter> make_closest_safe_filter(
        const FilterConfig                     &config,
        const mc_rbdyn::Robot                  &output,
        const std::vector<std::string>         &joints,
        const std::vector<mc_rbdyn::Collision> &collisions);

    std::unique_ptr<SafetyFilter> make_mc_rtc_qp_filter(
        const FilterConfig                     &config,
        const mc_rbdyn::Robot                  &output,
        const std::vector<std::string>         &joints,
        const std::vector<mc_rbdyn::Collision> &collisions,
        double                                  dt);
} // namespace residual_policy
