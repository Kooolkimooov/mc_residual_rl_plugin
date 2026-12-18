#pragma once

#include <Eigen/Core>
#include <mc_rbdyn/Robot.h>
#include <vector>
#include "export_types.h"

namespace residual_policy
{
    inline Eigen::Map<const Eigen::VectorXd> as_vector(Span<double> values)
    {
        return {values.data, static_cast<Eigen::Index>(values.size)};
    }

    // The actor output as a joint-position residual: scale, offset, clip, as mjlab applies it.
    void map_action(
        const ResidualMap &map, const Eigen::Ref<const Eigen::VectorXd> &action, Eigen::Ref<Eigen::VectorXd> out);

    // Maps the actor output to a residual and reads or writes the residual joints of a robot.
    class PositionResidual
    {
        public:
            // Checks the residual joints against the robot, including training's position bounds.
            PositionResidual(const ResidualMap &map, const mc_rbdyn::Robot &robot);

            void request(const Eigen::Ref<const Eigen::VectorXd> &action);
            void reset();

            void read(const mc_rbdyn::Robot &robot, Eigen::VectorXd &q) const;
            void write(mc_rbdyn::Robot &robot, const Eigen::VectorXd &q) const;

            const Eigen::VectorXd           &requested() const;
            const std::vector<unsigned int> &mbc_indices() const;
            std::vector<std::string>         joints() const;

        private:
            const ResidualMap        &m_map;
            std::vector<unsigned int> m_mbc_indices;
            Eigen::VectorXd           m_requested;
    };
} // namespace residual_policy
