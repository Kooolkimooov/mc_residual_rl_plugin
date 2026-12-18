// Safety filter mechanics on the G1 module, for both filter types: no controller, no export.
#include <RBDyn/FK.h>
#include <RBDyn/FV.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mc_rbdyn/RobotLoader.h>
#include <mc_rbdyn/Robots.h>
#include <mc_rbdyn/SCHAddon.h>
#include <optional>
#include <sch/CD/CD_Pair.h>
#include <stdexcept>
#include "safety_filter.h"

namespace
{
    using residual_policy::FilterConfig;
    using residual_policy::FilterInput;
    using residual_policy::FilterType;

    constexpr double dt        = 0.002;
    constexpr double residual  = 0.09; // the largest clip of the G1 export
    constexpr double tolerance = 2e-3; // [m] linearization error allowed under sDist

    int failures = 0;

    void check(bool ok, const std::string &what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        failures += ok ? 0 : 1;
    }

    struct G1
    {
            mc_rbdyn::RobotsPtr       robots;
            std::vector<std::string>  joints;
            std::vector<unsigned int> indices;
            Eigen::VectorXd           lower, upper, effort;

            G1()
            {
                auto module = mc_rbdyn::RobotLoader::get_robot_module("LMC/G1");
                robots      = mc_rbdyn::loadRobot(*module);
                auto &r     = robot();
                for (const auto &joint : r.module().ref_joint_order())
                {
                    if (!r.hasJoint(joint) || r.mb().joint(static_cast<int>(r.jointIndexByName(joint))).dof() != 1)
                        continue;
                    joints.push_back(joint);
                    indices.push_back(r.jointIndexByName(joint));
                }
                const auto n      = static_cast<Eigen::Index>(joints.size());
                const auto bounds = r.module().bounds();
                lower.resize(n);
                upper.resize(n);
                effort.resize(n);
                for (Eigen::Index i = 0; i < n; ++i)
                {
                    const auto &joint = joints[static_cast<std::size_t>(i)];
                    lower[i]          = bounds[0].at(joint)[0];
                    upper[i]          = bounds[1].at(joint)[0];
                    effort[i]         = bounds[5].at(joint)[0];
                }
                set(stance(), Eigen::VectorXd::Zero(n));
            }

            mc_rbdyn::Robot &robot()
            {
                return robots->robot();
            }

            Eigen::VectorXd stance()
            {
                Eigen::VectorXd q(static_cast<Eigen::Index>(joints.size()));
                for (std::size_t i = 0; i < joints.size(); ++i)
                {
                    q[static_cast<Eigen::Index>(i)] = robot().module().stance().at(joints[i])[0];
                }
                return q;
            }

            void set(const Eigen::VectorXd &q, const Eigen::VectorXd &qd)
            {
                auto &r = robot();
                for (std::size_t i = 0; i < indices.size(); ++i)
                {
                    r.mbc().q[indices[i]][0]     = q[static_cast<Eigen::Index>(i)];
                    r.mbc().alpha[indices[i]][0] = qd[static_cast<Eigen::Index>(i)];
                }
                rbd::forwardKinematics(r.mb(), r.mbc());
                rbd::forwardVelocity(r.mb(), r.mbc());
            }

            // Signed distance of a pair, computed apart from the filters' own robot copies.
            double distance(const mc_rbdyn::Collision &c)
            {
                auto &r = robot();
                for (const auto &name : {c.body1, c.body2})
                {
                    auto &[body, object] = r.convex(name);
                    sch::mc_rbdyn::transform(*object, r.collisionTransform(name) * r.bodyPosW(body));
                }
                sch::CD_Pair pair(r.convex(c.body1).second.get(), r.convex(c.body2).second.get());
                const double squared = pair.getDistance();
                return squared >= 0.0 ? std::sqrt(squared) : -std::sqrt(-squared);
            }

            double distance_at(const Eigen::VectorXd &q, const mc_rbdyn::Collision &c)
            {
                const Eigen::VectorXd base = read();
                set(q, Eigen::VectorXd::Zero(q.size()));
                const double d = distance(c);
                set(base, Eigen::VectorXd::Zero(q.size()));
                return d;
            }

            Eigen::VectorXd read()
            {
                Eigen::VectorXd q(static_cast<Eigen::Index>(indices.size()));
                for (std::size_t i = 0; i < indices.size(); ++i)
                {
                    q[static_cast<Eigen::Index>(i)] = robot().mbc().q[indices[i]][0];
                }
                return q;
            }

            FilterInput input(const Eigen::VectorXd &q_base, const Eigen::VectorXd &q_des)
            {
                FilterInput in;
                in.output = &robot();
                in.q_base = q_base;
                in.q_des  = q_des;
                in.qd_cmd = Eigen::VectorXd::Zero(q_base.size());
                in.q      = q_base;
                in.qd     = Eigen::VectorXd::Zero(q_base.size());
                return in;
            }
    };

    Eigen::Index joint(const G1 &g1, const std::string &name)
    {
        const auto it = std::find(g1.joints.begin(), g1.joints.end(), name);
        if (it == g1.joints.end()) throw std::runtime_error("G1 has no joint " + name);
        return static_cast<Eigen::Index>(it - g1.joints.begin());
    }

    FilterConfig config(FilterType type)
    {
        return FilterConfig(type);
    }

    // Finite-difference gradient of a pair's distance over the residual joints.
    Eigen::VectorXd distance_gradient(G1 &g1, const Eigen::VectorXd &q, const mc_rbdyn::Collision &c)
    {
        constexpr double h = 1e-5;
        Eigen::VectorXd  out(q.size());
        for (Eigen::Index i = 0; i < q.size(); ++i)
        {
            Eigen::VectorXd plus = q, minus = q;
            plus[i] += h;
            minus[i] -= h;
            out[i] = (g1.distance_at(plus, c) - g1.distance_at(minus, c)) / (2 * h);
        }
        return out;
    }

    struct CollisionCase
    {
            mc_rbdyn::Collision pair;
            Eigen::VectorXd     q_base, q_des;
    };

    // A base pose just outside sDist of one pair, and a clip-sized residual pushing into it.
    std::optional<CollisionCase> collision_case(G1 &g1, const FilterConfig &cfg)
    {
        const Eigen::VectorXd low  = g1.lower.array() + cfg.position_margin + 0.05;
        const Eigen::VectorXd high = g1.upper.array() - cfg.position_margin - 0.05;
        for (const auto &c : g1.robot().module().minimalSelfCollisions())
        {
            Eigen::VectorXd q = g1.stance();
            for (int step = 0; step < 400; ++step)
            {
                const double d = g1.distance_at(q, c);
                if (d < c.sDist + 0.004 && d > c.sDist)
                {
                    const Eigen::VectorXd gradient = distance_gradient(g1, q, c);
                    Eigen::VectorXd       push     = -residual * gradient.cwiseSign();
                    push                           = (q + push).cwiseMax(low).cwiseMin(high) - q;
                    if (g1.distance_at(q + push, c) < c.sDist - 3 * tolerance) return CollisionCase{c, q, q + push};
                    break;
                }
                const Eigen::VectorXd gradient = distance_gradient(g1, q, c);
                if (gradient.norm() < 1e-6) break;
                const double length = std::clamp(0.5 * (d - c.sDist), 0.0005, 0.02);
                q                   = (q - length * gradient / gradient.squaredNorm()).cwiseMax(low).cwiseMin(high);
            }
        }
        return std::nullopt;
    }

    void test_filter(FilterType type)
    {
        G1                    g1;
        const auto            cfg   = config(type);
        auto                  f     = residual_policy::make_safety_filter(cfg, g1.robot(), g1.joints, dt);
        const Eigen::VectorXd q0    = g1.stance();
        const auto            n     = q0.size();
        const auto            label = [&](const std::string &what)
        { return std::string{residual_policy::to_string(type)} + ": " + what; };
        auto run = [&](const FilterInput &in, int ticks)
        {
            Eigen::VectorXd out;
            for (int k = 0; k < ticks; ++k) out = f->filter(in, true);
            return out;
        };

        // Passthrough at the stance.
        {
            Eigen::VectorXd r = Eigen::VectorXd::Zero(n);
            r.head(6).setConstant(0.02);
            const auto in  = g1.input(q0, q0 + r);
            const auto out = run(in, type == FilterType::mc_rtc_qp ? 1000 : 1);
            if (type == FilterType::closest_safe)
                check(out == in.q_des && f->report().max_correction == 0.0, label("passthrough is exact"));
            else
                check((out - in.q_des).cwiseAbs().maxCoeff() < 1e-4, label("converges onto a constant target"));
            check(!f->report().failed, label("passthrough solves"));
        }

        // Follows a base ramp fed forward through the output robot's velocity.
        if (type == FilterType::mc_rtc_qp)
        {
            Eigen::VectorXd v = Eigen::VectorXd::Zero(n);
            v.head(3).setConstant(0.2);
            Eigen::VectorXd r     = Eigen::VectorXd::Constant(n, 0.01);
            double          error = 0.0;
            for (int k = 0; k < 1000; ++k)
            {
                const Eigen::VectorXd q_base = q0 + v * (k * dt);
                g1.set(q_base, v);
                const auto out = f->filter(g1.input(q_base, q_base + r), true);
                if (k > 500) error = std::max(error, (out - q_base - r).cwiseAbs().maxCoeff());
            }
            g1.set(q0, Eigen::VectorXd::Zero(n));
            check(error < 1e-3, label("tracks a moving base, max error " + std::to_string(error)));
            f->filter(g1.input(q0, q0), false);
        }

        // Position box, at the margin.
        {
            const Eigen::Index i      = joint(g1, "left_ankle_roll_joint");
            const double       bound  = g1.upper[i] - cfg.position_margin;
            Eigen::VectorXd    q_base = q0;
            q_base[i]                 = bound - 0.01;
            g1.set(q_base, Eigen::VectorXd::Zero(n));
            Eigen::VectorXd q_des = q_base;
            q_des[i] += 0.05;
            f->filter(g1.input(q_base, q_base), false);
            const auto out = run(g1.input(q_base, q_des), type == FilterType::mc_rtc_qp ? 500 : 1);
            if (type == FilterType::closest_safe)
                check(
                    std::abs(out[i] - bound) < 1e-9 && f->report().position_active == 1 &&
                        f->report().collision_active == 0,
                    label("stops at the margin"));
            else
                check(out[i] <= bound + 1e-12, label("stays inside the margin"));
        }

        // Never fight the base: past the bound, only the residual is held back.
        {
            const Eigen::Index i      = joint(g1, "left_ankle_roll_joint");
            Eigen::VectorXd    q_base = q0;
            q_base[i]                 = g1.upper[i] + 0.01;
            g1.set(q_base, Eigen::VectorXd::Zero(n));
            f->filter(g1.input(q_base, q_base), false);
            Eigen::VectorXd out_push = q_base, in_push = q_base;
            out_push[i] += 0.05;
            in_push[i] -= 0.05;
            const auto out = f->filter(g1.input(q_base, out_push), true);
            check(out[i] <= q_base[i] + 1e-12, label("does not push further past a bound the base exceeds"));
            if (type == FilterType::closest_safe)
            {
                const auto back = f->filter(g1.input(q_base, in_push), true);
                check(back[i] == in_push[i], label("lets the residual move back inside"));
            }
            g1.set(q0, Eigen::VectorXd::Zero(n));
            f->filter(g1.input(q0, q0), false);
        }

        // Torque box through the drive's PD law, on the left leg.
        {
            auto tcfg          = cfg;
            tcfg.torque_limit  = true;
            auto            tf = residual_policy::make_safety_filter(tcfg, g1.robot(), g1.joints, dt);
            Eigen::VectorXd r  = Eigen::VectorXd::Zero(n);
            r.head(6).setConstant(residual);
            auto       in   = g1.input(q0, q0 + r);
            const auto bare = tf->filter(in, false);
            check(bare == in.q_des, label("no gains yet: position box only"));

            in.kp                     = Eigen::VectorXd::Constant(n, 2000.0);
            in.kd                     = Eigen::VectorXd::Constant(n, 5.0);
            const Eigen::VectorXd cap = in.q + g1.effort.cwiseQuotient(in.kp);
            Eigen::VectorXd       out = tf->filter(in, true);
            for (int k = 1; type == FilterType::mc_rtc_qp && k < 500; ++k) out = tf->filter(in, true);
            check((out.array() <= cap.array() + 1e-12).all(), label("bounds kp (q_cmd - q) by the effort limit"));
            check(type == FilterType::mc_rtc_qp || tf->report().torque_active > 0, label("reports the torque bound"));
        }

        // Self-collision: a residual pushing into a pair near sDist.
        if (const auto c = collision_case(g1, cfg))
        {
            g1.set(c->q_base, Eigen::VectorXd::Zero(n));
            f->filter(g1.input(c->q_base, c->q_base), false);
            const double raw     = g1.distance_at(c->q_des, c->pair);
            double       closest = std::numeric_limits<double>::infinity();
            const int    ticks   = type == FilterType::mc_rtc_qp ? 1000 : 1;
            for (int k = 0; k < ticks; ++k)
            {
                const auto out = f->filter(g1.input(c->q_base, c->q_des), true);
                closest        = std::min(closest, g1.distance_at(out, c->pair));
            }
            check(
                closest >= c->pair.sDist - tolerance,
                label(
                    c->pair.body1 + "/" + c->pair.body2 + ": raw residual reaches " + std::to_string(raw) +
                    " m, filtered " + std::to_string(closest) + " m, sDist " + std::to_string(c->pair.sDist)));
            if (type == FilterType::closest_safe)
                check(f->report().collision_active > 0, label("reports the collision row"));
            g1.set(q0, Eigen::VectorXd::Zero(n));
            f->filter(g1.input(q0, q0), false);
        }
        else
        {
            check(false, label("found no pose near a self-collision pair"));
        }

        // A solver failure sends the base command.
        {
            Eigen::VectorXd q_des = q0;
            q_des[0]              = std::numeric_limits<double>::quiet_NaN();
            const auto out        = f->filter(g1.input(q0, q_des), true);
            check(out == q0 && f->report().failed, label("falls back to the base command when the QP fails"));
        }
    }
    // filter.type has no default: a missing, old or unknown value is refused.
    void test_config()
    {
        const auto refused = [](const std::string &yaml)
        {
            try
            {
                FilterConfig::load(mc_rtc::Configuration::fromYAMLData(yaml));
                return false;
            }
            catch (const std::exception &)
            {
                return true;
            }
        };
        check(refused("position_margin: 0.02"), "config: a missing filter.type is refused");
        check(refused("type: projection") && refused("type: follower"), "config: the old names are refused");
        check(refused("type: unknown"), "config: an unknown filter.type is refused");
        for (const auto type : {FilterType::closest_safe, FilterType::mc_rtc_qp})
        {
            const auto yaml = std::string{"type: "} + residual_policy::to_string(type);
            check(FilterConfig::load(mc_rtc::Configuration::fromYAMLData(yaml)).type == type, "config: parses " + yaml);
        }
    }
} // namespace

int main()
{
    test_config();
    for (const auto type : {FilterType::closest_safe, FilterType::mc_rtc_qp}) test_filter(type);
    std::printf("%d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
