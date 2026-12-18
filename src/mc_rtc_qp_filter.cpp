// mc_rtc_qp: stateful, RL-QP style. A private copy of the robot tracks q_des through mc_rtc's
// QP solver with joint-limit dampers and self-collision constraints. Residual steps arrive
// smoothed.
#include <RBDyn/FK.h>
#include <RBDyn/FV.h>
#include <RBDyn/MultiBodyConfig.h>
#include <mc_rbdyn/Robots.h>
#include <mc_rtc/gui/StateBuilder.h>
#include <mc_rtc/log/Logger.h>
#include <mc_solver/CollisionsConstraint.h>
#include <mc_solver/KinematicsConstraint.h>
#include <mc_solver/TasksQPSolver.h>
#include <mc_tasks/PostureTask.h>
#include <stdexcept>
#include "safety_filter.h"

namespace residual_policy
{
    namespace
    {
        // mc_rtc's usual joint-limit damper {interaction, safety, offset}.
        constexpr std::array<double, 3> joint_damper = {0.1, 0.01, 0.5};

        class McRtcQpFilter final : public SafetyFilter
        {
            public:
                McRtcQpFilter(
                    const FilterConfig                     &config,
                    const mc_rbdyn::Robot                  &output,
                    const std::vector<std::string>         &joints,
                    const std::vector<mc_rbdyn::Collision> &collisions,
                    double                                  dt)
                    : m_box(output, joints, config), m_robots(mc_rbdyn::Robots::make())
                {
                    m_robots->robotCopy(output, "residual_mc_rtc_qp");
                    const auto &mb = m_robots->robot().mb();
                    m_residual.assign(static_cast<std::size_t>(mb.nrJoints()), false);
                    for (const auto &joint : joints)
                    {
                        const auto index = static_cast<std::size_t>(mb.jointIndexByName(joint));
                        m_indices.push_back(index);
                        m_residual[index] = true;
                    }

                    m_solver = std::make_unique<mc_solver::TasksQPSolver>(m_robots, dt);
                    // Sizes Tasks' variables, which constraints need before they are added.
                    static_cast<mc_solver::QPSolver &>(*m_solver).setContacts({});
                    // mc_rtc's constraints register GUI and log entries unconditionally: give them
                    // private ones, never served or started.
                    m_solver->gui(std::make_shared<mc_rtc::gui::StateBuilder>());
                    m_solver->logger(std::make_shared<mc_rtc::Logger>(mc_rtc::Logger::Policy::NON_THREADED, "", ""));
                    m_kinematics = std::make_unique<mc_solver::KinematicsConstraint>(
                        *m_robots, 0, dt, joint_damper, config.velocity_percent);
                    m_collisions = std::make_unique<mc_solver::CollisionsConstraint>(*m_robots, 0, 0, dt);
                    m_solver->addConstraintSet(*m_kinematics);
                    m_solver->addConstraintSet(*m_collisions);
                    m_collisions->addCollisions(*m_solver, collisions);
                    m_posture = std::make_shared<mc_tasks::PostureTask>(*m_solver, 0, config.stiffness, config.weight);
                    m_solver->addTask(m_posture);
                    m_seeded = false;

                    m_target    = m_robots->robot().mbc().q;
                    m_ref_vel   = Eigen::VectorXd::Zero(mb.nrDof());
                    m_ref_accel = Eigen::VectorXd::Zero(mb.nrDof());
                    m_followed  = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(joints.size()));
                    m_command   = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(joints.size()));
                }

                const Eigen::VectorXd &filter(const FilterInput &in, bool applying) override
                {
                    m_report = {};
                    m_box.update(in);
                    if (!applying || !m_seeded) seed(*in.output);
                    if (!applying)
                    {
                        m_box.clamp(in.q_des, m_command, m_report);
                        return m_command;
                    }

                    auto       &robot = m_robots->robot();
                    auto       &mbc   = robot.mbc();
                    const auto &base  = in.output->mbc();
                    // Everything but the residual joints, the floating base included, follows the base command.
                    for (std::size_t j = 0; j < m_residual.size(); ++j)
                    {
                        if (m_residual[j]) continue;
                        mbc.q[j]     = base.q[j];
                        mbc.alpha[j] = base.alpha[j];
                    }
                    rbd::forwardKinematics(robot.mb(), mbc);
                    rbd::forwardVelocity(robot.mb(), mbc);

                    // Copies into buffers sized at construction; nothing here allocates.
                    m_target = base.q;
                    for (std::size_t i = 0; i < m_indices.size(); ++i)
                    {
                        m_target[m_indices[i]][0] = in.q_des[static_cast<Eigen::Index>(i)];
                    }
                    m_posture->posture(m_target);
                    rbd::paramToVector(base.alpha, m_ref_vel);
                    rbd::paramToVector(base.alphaD, m_ref_accel);
                    m_posture->refVel(m_ref_vel);
                    m_posture->refAccel(m_ref_accel);

                    const bool solved   = m_solver->run();
                    auto      &followed = m_followed;
                    for (std::size_t i = 0; i < m_indices.size(); ++i)
                    {
                        followed[static_cast<Eigen::Index>(i)] = mbc.q[m_indices[i]][0];
                    }
                    if (!solved || !followed.allFinite())
                    {
                        m_report.failed  = true;
                        m_report.failure = solved ? "mc_rtc_qp gave a non-finite command" : "mc_rtc_qp solver failed";
                        m_seeded         = false;
                        m_command        = in.q_base;
                        return m_command;
                    }
                    m_box.clamp(followed, m_command, m_report);
                    m_report.max_correction = (m_command - in.q_des).cwiseAbs().maxCoeff();
                    return m_command;
                }

            private:
                void seed(const mc_rbdyn::Robot &output)
                {
                    auto &robot        = m_robots->robot();
                    robot.mbc().q      = output.mbc().q;
                    robot.mbc().alpha  = output.mbc().alpha;
                    robot.mbc().alphaD = output.mbc().alphaD;
                    rbd::forwardKinematics(robot.mb(), robot.mbc());
                    rbd::forwardVelocity(robot.mb(), robot.mbc());
                    m_posture->reset();
                    m_seeded = true;
                }

                JointBox                                         m_box;
                mc_rbdyn::RobotsPtr                              m_robots;
                std::vector<std::size_t>                         m_indices;
                std::vector<bool>                                m_residual;
                std::unique_ptr<mc_solver::TasksQPSolver>        m_solver;
                std::unique_ptr<mc_solver::KinematicsConstraint> m_kinematics;
                std::unique_ptr<mc_solver::CollisionsConstraint> m_collisions;
                std::shared_ptr<mc_tasks::PostureTask>           m_posture;
                bool                                             m_seeded = false;
                std::vector<std::vector<double>>                 m_target;
                Eigen::VectorXd                                  m_ref_vel, m_ref_accel, m_followed;
        };
    } // namespace

    std::unique_ptr<SafetyFilter> make_mc_rtc_qp_filter(
        const FilterConfig                     &config,
        const mc_rbdyn::Robot                  &output,
        const std::vector<std::string>         &joints,
        const std::vector<mc_rbdyn::Collision> &collisions,
        double                                  dt)
    {
        return std::make_unique<McRtcQpFilter>(config, output, joints, collisions, dt);
    }
} // namespace residual_policy
