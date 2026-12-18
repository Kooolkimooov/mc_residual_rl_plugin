#include "position_residual.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace residual_policy
{
    namespace
    {
        // Well above float32 rounding of a bound near pi, far below any real change.
        constexpr double bounds_tolerance = 1e-6;
    } // namespace

    void map_action(
        const ResidualMap &map, const Eigen::Ref<const Eigen::VectorXd> &action, Eigen::Ref<Eigen::VectorXd> out)
    {
        if (action.size() != out.size() || out.size() != static_cast<Eigen::Index>(map.joints.size))
            throw std::invalid_argument("action has the wrong size");
        out = (action.cwiseProduct(as_vector(map.scale)) + as_vector(map.offset))
                  .cwiseMax(as_vector(map.clip_lower))
                  .cwiseMin(as_vector(map.clip_upper));
    }

    PositionResidual::PositionResidual(const ResidualMap &map, const mc_rbdyn::Robot &robot) : m_map(map)
    {
        const auto &bounds = robot.module().bounds();
        for (std::size_t i = 0; i < map.joints.size; ++i)
        {
            const std::string joint = map.joints[i];
            // jointIndexByName on a missing joint terminates the process; probe first.
            if (!robot.hasJoint(joint)) throw std::runtime_error(robot.name() + " has no joint " + joint);

            const auto index = robot.jointIndexByName(joint);
            if (robot.mb().joint(static_cast<int>(index)).dof() != 1 || robot.mbc().q[index].size() != 1)
                throw std::runtime_error(joint + " is not a 1-dof joint");
            m_mbc_indices.push_back(index);

            const auto ql = bounds.at(0).find(joint);
            const auto qu = bounds.at(1).find(joint);
            if (ql == bounds.at(0).end() || qu == bounds.at(1).end())
                throw std::runtime_error("RobotModule has no position bounds for " + joint);
            if (std::abs(ql->second.at(0) - map.position_lower[i]) > bounds_tolerance ||
                std::abs(qu->second.at(0) - map.position_upper[i]) > bounds_tolerance)
                throw std::runtime_error("RobotModule position bounds of " + joint + " changed since training");
        }

        m_requested = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(map.joints.size));
    }

    void PositionResidual::request(const Eigen::Ref<const Eigen::VectorXd> &action)
    {
        map_action(m_map, action, m_requested);
    }

    void PositionResidual::reset()
    {
        m_requested.setZero();
    }

    void PositionResidual::read(const mc_rbdyn::Robot &robot, Eigen::VectorXd &q) const
    {
        q.resize(m_requested.size());
        for (Eigen::Index i = 0; i < m_requested.size(); ++i)
        {
            q[i] = robot.mbc().q[m_mbc_indices[static_cast<std::size_t>(i)]][0];
        }
    }

    void PositionResidual::write(mc_rbdyn::Robot &robot, const Eigen::VectorXd &q) const
    {
        for (Eigen::Index i = 0; i < m_requested.size(); ++i)
        {
            robot.mbc().q[m_mbc_indices[static_cast<std::size_t>(i)]][0] = q[i];
        }
    }

    const Eigen::VectorXd &PositionResidual::requested() const
    {
        return m_requested;
    }

    const std::vector<unsigned int> &PositionResidual::mbc_indices() const
    {
        return m_mbc_indices;
    }

    std::vector<std::string> PositionResidual::joints() const
    {
        return {m_map.joints.begin(), m_map.joints.end()};
    }
} // namespace residual_policy
