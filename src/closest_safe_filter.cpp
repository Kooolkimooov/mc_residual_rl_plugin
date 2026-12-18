// closest_safe: stateless. The closest command to q_des that keeps the joint box and the
// linearized self-collision distances; exactly q_des when nothing binds.
#include <RBDyn/FK.h>
#include <RBDyn/FV.h>
#include <RBDyn/Jacobian.h>
#include <eigen-quadprog/QuadProg.h>
#include <mc_rbdyn/Robots.h>
#include <mc_rbdyn/SCHAddon.h>
#include <sch/CD/CD_Pair.h>
#include <stdexcept>
#include "safety_filter.h"

namespace residual_policy
{
    namespace
    {
        // Slack below which a satisfied inequality counts as binding.
        constexpr double active_tolerance = 1e-9;

        struct Side
        {
                sch::S_Object   *convex = nullptr;
                unsigned int     body   = 0;
                sva::PTransformd body_to_convex;
                rbd::Jacobian    jacobian;
        };

        struct Pair
        {
                Side                          a, b;
                double                        interaction = 0.0;
                double                        safety      = 0.0;
                std::unique_ptr<sch::CD_Pair> pair;
        };

        class ClosestSafeFilter final : public SafetyFilter
        {
            public:
                ClosestSafeFilter(
                    const FilterConfig                     &config,
                    const mc_rbdyn::Robot                  &output,
                    const std::vector<std::string>         &joints,
                    const std::vector<mc_rbdyn::Collision> &collisions)
                    : m_box(output, joints, config), m_gamma(config.gamma), m_robots(mc_rbdyn::Robots::make())
                {
                    m_robots->robotCopy(output, "residual_closest_safe");
                    auto       &robot = m_robots->robot();
                    const auto &mb    = robot.mb();

                    for (const auto &joint : joints)
                    {
                        const auto index = mb.jointIndexByName(joint);
                        m_dofs.push_back(mb.jointPosInDof(index));
                    }

                    for (const auto &c : collisions)
                    {
                        Pair p;
                        p.a           = side(robot, c.body1);
                        p.b           = side(robot, c.body2);
                        p.interaction = c.iDist;
                        p.safety      = c.sDist;
                        p.pair        = std::make_unique<sch::CD_Pair>(p.a.convex, p.b.convex);
                        m_pairs.push_back(std::move(p));
                    }

                    const auto n    = static_cast<int>(joints.size());
                    const auto rows = 2 * n + static_cast<int>(m_pairs.size());
                    m_qp.problem(n, 0, rows);
                    m_Q        = Eigen::MatrixXd::Identity(n, n);
                    m_c        = Eigen::VectorXd::Zero(n);
                    m_Aeq      = Eigen::MatrixXd::Zero(0, n);
                    m_beq      = Eigen::VectorXd::Zero(0);
                    m_A        = Eigen::MatrixXd::Zero(rows, n);
                    m_b        = Eigen::VectorXd::Zero(rows);
                    m_full_row = Eigen::MatrixXd::Zero(1, mb.nrDof());
                    m_row_a    = Eigen::MatrixXd::Zero(1, mb.nrDof());
                    m_row_b    = Eigen::MatrixXd::Zero(1, mb.nrDof());
                    m_A.topRows(n).setIdentity();
                    m_A.middleRows(n, n) = -Eigen::MatrixXd::Identity(n, n);
                    m_residual           = Eigen::VectorXd::Zero(n);
                    m_gradient           = Eigen::VectorXd::Zero(n);
                    m_dq                 = Eigen::VectorXd::Zero(n);
                    m_slack              = Eigen::VectorXd::Zero(rows);
                    m_command            = Eigen::VectorXd::Zero(n);
                }

                const Eigen::VectorXd &filter(const FilterInput &in, bool) override
                {
                    m_report = {};
                    m_box.update(in);
                    const auto   n        = in.q_base.size();
                    const auto  &residual = m_residual;
                    bool         feasible = true;
                    Eigen::Index row      = 2 * n;
                    m_residual            = in.q_des - in.q_base;

                    m_b.head(n)       = m_box.upper() - in.q_base;
                    m_b.segment(n, n) = in.q_base - m_box.lower();
                    feasible          = (residual.array() <= m_b.head(n).array()).all() &&
                                        (-residual.array() <= m_b.segment(n, n).array()).all();

                    update_geometry(*in.output);
                    for (auto &p : m_pairs)
                    {
                        double distance = 0.0;
                        gradient(p, distance);
                        m_report.min_distance = std::min(m_report.min_distance, distance);

                        // Keep d + g.dq >= s + (1 - gamma)(d - s), s = min(sDist, d): never closer than the base.
                        const double safety    = std::min(p.safety, distance);
                        const double allowed   = m_gamma * (distance - safety);
                        const double predicted = m_gradient.dot(residual);
                        const bool   monitored = distance < p.interaction || distance + predicted < p.interaction;
                        if (monitored)
                        {
                            m_A.row(row) = -m_gradient.transpose();
                            m_b[row]     = allowed;
                            if (-predicted > allowed) feasible = false;
                        }
                        else
                        {
                            m_A.row(row).setZero();
                            m_b[row] = 1.0;
                        }
                        ++row;
                    }

                    if (feasible)
                    {
                        m_command = in.q_des;
                        return m_command;
                    }

                    m_c = -residual;
                    if (!m_qp.solve(m_Q, m_c, m_Aeq, m_beq, m_A, m_b) || !m_qp.result().allFinite())
                    {
                        m_report.failed  = true;
                        m_report.failure = "closest_safe QP failed with code " + std::to_string(m_qp.fail());
                        m_command        = in.q_base;
                        return m_command;
                    }

                    const auto &dq    = m_dq;
                    const auto &slack = m_slack;
                    m_dq              = m_qp.result();
                    m_slack           = m_b;
                    m_slack.noalias() -= m_A * m_dq;
                    for (Eigen::Index i = 0; i < n; ++i)
                    {
                        const bool at_upper = slack[i] < active_tolerance;
                        if (!at_upper && slack[n + i] >= active_tolerance) continue;
                        const double bound = at_upper ? m_box.upper()[i] : m_box.lower()[i];
                        ++(m_box.at_position_bound(i, bound) ? m_report.position_active : m_report.torque_active);
                    }
                    for (Eigen::Index r = 2 * n; r < m_b.size(); ++r)
                    {
                        if (!m_A.row(r).isZero(0.0) && slack[r] < active_tolerance) ++m_report.collision_active;
                    }
                    m_command               = in.q_base + dq;
                    m_report.max_correction = (m_command - in.q_des).cwiseAbs().maxCoeff();
                    return m_command;
                }

            private:
                static Side side(mc_rbdyn::Robot &robot, const std::string &convex)
                {
                    auto &[body, object] = robot.convex(convex);
                    Side out;
                    out.convex         = object.get();
                    out.body           = robot.bodyIndexByName(body);
                    out.body_to_convex = robot.collisionTransform(convex);
                    out.jacobian       = rbd::Jacobian(robot.mb(), body);
                    return out;
                }

                void update_geometry(const mc_rbdyn::Robot &output)
                {
                    auto &robot       = m_robots->robot();
                    robot.mbc().q     = output.mbc().q;
                    robot.mbc().alpha = output.mbc().alpha;
                    rbd::forwardKinematics(robot.mb(), robot.mbc());
                    rbd::forwardVelocity(robot.mb(), robot.mbc());
                    for (auto &p : m_pairs)
                    {
                        for (auto *s : {&p.a, &p.b})
                        {
                            sch::mc_rbdyn::transform(*s->convex, s->body_to_convex * robot.mbc().bodyPosW[s->body]);
                        }
                    }
                }

                // Signed distance of the pair and its gradient over the residual joints.
                void gradient(Pair &p, double &distance)
                {
                    auto       &robot = m_robots->robot();
                    const auto &mb    = robot.mb();
                    const auto &mbc   = robot.mbc();

                    sch::Point3  pa, pb;
                    const double squared = p.pair->getClosestPoints(pa, pb);
                    distance             = squared >= 0.0 ? std::sqrt(squared) : -std::sqrt(-squared);
                    const Eigen::Vector3d a(pa[0], pa[1], pa[2]);
                    const Eigen::Vector3d b(pb[0], pb[1], pb[2]);
                    const Eigen::Vector3d normal = (a - b) / (distance != 0.0 ? distance : sch::epsilon);

                    // d(distance)/dq = n . (J_a - J_b) at the witness points.
                    m_row_a.setZero();
                    m_row_b.setZero();
                    for (auto [s, point, out] : {std::tuple{&p.a, a, &m_row_a}, std::tuple{&p.b, b, &m_row_b}})
                    {
                        const auto local = (sva::PTransformd(point) * mbc.bodyPosW[s->body].inv()).translation();
                        s->jacobian.point(local);
                        const auto &jac                    = s->jacobian.jacobian(mb, mbc);
                        const auto  dof                    = s->jacobian.dof();
                        m_full_row.leftCols(dof).noalias() = normal.transpose() * jac.block(3, 0, 3, dof);
                        s->jacobian.fullJacobian(mb, m_full_row.leftCols(dof), *out);
                    }
                    for (std::size_t i = 0; i < m_dofs.size(); ++i)
                    {
                        m_gradient[static_cast<Eigen::Index>(i)] = m_row_a(0, m_dofs[i]) - m_row_b(0, m_dofs[i]);
                    }
                }

                JointBox             m_box;
                double               m_gamma;
                mc_rbdyn::RobotsPtr  m_robots;
                std::vector<int>     m_dofs;
                std::vector<Pair>    m_pairs;
                Eigen::QuadProgDense m_qp;
                Eigen::MatrixXd      m_Q, m_Aeq, m_A;
                Eigen::VectorXd      m_c, m_beq, m_b, m_gradient, m_residual, m_dq, m_slack;
                Eigen::MatrixXd      m_full_row, m_row_a, m_row_b;
        };
    } // namespace

    std::unique_ptr<SafetyFilter> make_closest_safe_filter(
        const FilterConfig                     &config,
        const mc_rbdyn::Robot                  &output,
        const std::vector<std::string>         &joints,
        const std::vector<mc_rbdyn::Collision> &collisions)
    {
        return std::make_unique<ClosestSafeFilter>(config, output, joints, collisions);
    }
} // namespace residual_policy
