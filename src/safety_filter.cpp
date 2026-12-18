#include "safety_filter.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace residual_policy
{
    namespace
    {
        double bound(const mc_rbdyn::RobotModule::bounds_t &bounds, std::size_t which, const std::string &joint)
        {
            const auto it = bounds.at(which).find(joint);
            if (it == bounds.at(which).end() || it->second.size() != 1)
                throw std::runtime_error("RobotModule has no 1-dof bound for " + joint);
            return it->second[0];
        }

        // Widen [lower, upper] to contain value: a limit the base already violates is not tightened further.
        void widen(double &lower, double &upper, double value)
        {
            lower = std::min(lower, value);
            upper = std::max(upper, value);
        }
    } // namespace

    const char *to_string(FilterType type)
    {
        switch (type)
        {
            case FilterType::closest_safe: return "closest_safe";
            case FilterType::mc_rtc_qp: return "mc_rtc_qp";
        }
        return "unknown";
    }

    FilterType parse_filter_type(const std::string &value)
    {
        for (const auto type : {FilterType::closest_safe, FilterType::mc_rtc_qp})
        {
            if (value == to_string(type)) return type;
        }
        throw std::runtime_error("filter.type must be closest_safe or mc_rtc_qp, not " + value);
    }

    FilterConfig FilterConfig::load(const mc_rtc::Configuration &config)
    {
        if (!config.has("type")) throw std::runtime_error("filter.type is required: closest_safe or mc_rtc_qp");
        FilterConfig out(parse_filter_type(config("type")));
        config("position_margin", out.position_margin);
        config("torque_limit", out.torque_limit);
        config("gamma", out.gamma);
        config("stiffness", out.stiffness);
        config("weight", out.weight);
        config("velocity_percent", out.velocity_percent);
        if (config.has("collisions"))
        {
            const auto list = config("collisions");
            for (std::size_t i = 0; i < list.size(); ++i)
            {
                const auto c = list[i];
                out.collisions.emplace_back(
                    static_cast<std::string>(c("body1")),
                    static_cast<std::string>(c("body2")),
                    static_cast<double>(c("iDist")),
                    static_cast<double>(c("sDist")),
                    c("damping", 0.0));
            }
        }

        if (!(out.position_margin >= 0.0)) throw std::runtime_error("filter position_margin must be >= 0");
        if (!(out.gamma > 0.0 && out.gamma <= 1.0)) throw std::runtime_error("filter gamma must be in (0, 1]");
        if (!(out.stiffness > 0.0) || !(out.weight > 0.0)) throw std::runtime_error("filter gains must be positive");
        if (!(out.velocity_percent > 0.0 && out.velocity_percent <= 1.0))
            throw std::runtime_error("filter velocity_percent must be in (0, 1]");
        for (const auto &c : out.collisions)
        {
            if (!(c.iDist > c.sDist && c.sDist >= 0.0))
                throw std::runtime_error("collision " + c.body1 + "/" + c.body2 + " needs iDist > sDist >= 0");
        }
        return out;
    }

    JointBox::JointBox(const mc_rbdyn::Robot &robot, const std::vector<std::string> &joints, const FilterConfig &config)
        : m_torque_limit(config.torque_limit)
    {
        const auto  n      = static_cast<Eigen::Index>(joints.size());
        const auto &bounds = robot.module().bounds();
        m_q_min.resize(n);
        m_q_max.resize(n);
        m_tau_min.resize(n);
        m_tau_max.resize(n);
        m_lower.resize(n);
        m_upper.resize(n);
        m_position_lower.resize(n);
        m_position_upper.resize(n);
        for (Eigen::Index i = 0; i < n; ++i)
        {
            const auto &joint = joints[static_cast<std::size_t>(i)];
            m_q_min[i]        = bound(bounds, 0, joint) + config.position_margin;
            m_q_max[i]        = bound(bounds, 1, joint) - config.position_margin;
            if (m_q_min[i] > m_q_max[i]) throw std::runtime_error("position_margin closes the range of " + joint);
            if (m_torque_limit)
            {
                m_tau_min[i] = bound(bounds, 4, joint);
                m_tau_max[i] = bound(bounds, 5, joint);
                if (!(m_tau_min[i] < 0.0 && m_tau_max[i] > 0.0))
                    throw std::runtime_error("RobotModule effort bounds of " + joint + " do not contain zero");
            }
        }
    }

    void JointBox::update(const FilterInput &in)
    {
        const auto n     = m_q_min.size();
        m_position_lower = m_q_min;
        m_position_upper = m_q_max;
        for (Eigen::Index i = 0; i < n; ++i)
        {
            widen(m_position_lower[i], m_position_upper[i], in.q_base[i]);
            m_lower[i] = m_position_lower[i];
            m_upper[i] = m_position_upper[i];
        }
        // Until the drive's gains are known only the position box applies; arming waits for them.
        if (!m_torque_limit || (in.kp.size() == 0 && in.kd.size() == 0)) return;
        if (in.kp.size() != n || in.kd.size() != n)
            throw std::runtime_error("PD gains do not match the residual joints");

        // mc_mujoco's position drive: tau = kp (q_cmd - q) + kd (qd_cmd - qd).
        for (Eigen::Index i = 0; i < n; ++i)
        {
            if (!(in.kp[i] > 0.0)) continue;
            const double damping = in.kd[i] * (in.qd_cmd[i] - in.qd[i]);
            double       lower   = in.q[i] + (m_tau_min[i] - damping) / in.kp[i];
            double       upper   = in.q[i] + (m_tau_max[i] - damping) / in.kp[i];
            widen(lower, upper, in.q_base[i]);
            m_lower[i] = std::max(m_lower[i], lower);
            m_upper[i] = std::min(m_upper[i], upper);
        }
    }

    void JointBox::clamp(const Eigen::VectorXd &q, Eigen::VectorXd &out, FilterReport &report) const
    {
        out.resize(q.size());
        for (Eigen::Index i = 0; i < q.size(); ++i)
        {
            const double clamped = std::min(std::max(q[i], m_lower[i]), m_upper[i]);
            if (clamped != q[i]) ++(at_position_bound(i, clamped) ? report.position_active : report.torque_active);
            out[i] = clamped;
        }
    }

    std::unique_ptr<SafetyFilter> make_safety_filter(
        const FilterConfig &config, const mc_rbdyn::Robot &output, const std::vector<std::string> &joints, double dt)
    {
        auto collisions = config.collisions.empty() ? output.module().minimalSelfCollisions() : config.collisions;
        for (const auto &c : collisions)
        {
            if (!output.hasConvex(c.body1) || !output.hasConvex(c.body2))
                throw std::runtime_error("no convex for collision " + c.body1 + "/" + c.body2);
        }
        switch (config.type)
        {
            case FilterType::closest_safe: return make_closest_safe_filter(config, output, joints, collisions);
            case FilterType::mc_rtc_qp: return make_mc_rtc_qp_filter(config, output, joints, collisions, dt);
        }
        throw std::logic_error("unknown filter type");
    }
} // namespace residual_policy
