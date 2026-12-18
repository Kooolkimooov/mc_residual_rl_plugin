#include "observation.h"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <mc_control/MCController.h>
#include <mc_rbdyn/rpy_utils.h>
#include <mc_rtc/logging.h>
#include <stdexcept>

namespace residual_policy
{
    namespace
    {
        // Reads a refJointOrder vector at the term's joints, or the measured robot's
        // mbc when the interface does not provide that vector.
        bool read_joints(
            const std::vector<double>              &values,
            const std::vector<std::vector<double>> &fallback,
            const std::vector<std::size_t>         &ref_indices,
            const std::vector<unsigned int>        &mbc_indices,
            std::size_t                             ref_size,
            Eigen::VectorXd                        &out)
        {
            const bool available = values.size() == ref_size;
            for (std::size_t i = 0; i < ref_indices.size(); ++i)
            {
                out[static_cast<Eigen::Index>(i)] = available ? values[ref_indices[i]] : fallback[mbc_indices[i]][0];
            }
            return available;
        }

        Eigen::VectorXd vector(Span<double> values)
        {
            return Eigen::Map<const Eigen::VectorXd>(values.data, static_cast<Eigen::Index>(values.size));
        }

        // MuJoCo gives the site's rotation into the body; sva stores its inverse.
        sva::PTransformd site_transform(const Site &site)
        {
            const auto        &q = site.quaternion_wxyz;
            const auto        &p = site.position;
            Eigen::Quaterniond body_from_site(q[0], q[1], q[2], q[3]);
            return {body_from_site.normalized().toRotationMatrix().transpose(), Eigen::Vector3d(p[0], p[1], p[2])};
        }
    } // namespace

    ObservationBuilder::ObservationBuilder(
        Span<Term> terms, const std::string &root_body, mc_control::MCController &controller)
        : m_real(controller.realRobot()), m_control(controller.robot())
    {
        const auto &ref_order = m_real.module().ref_joint_order();
        m_ref_size            = ref_order.size();

        if (!m_real.hasBody(root_body)) throw std::runtime_error("robot has no root body " + root_body);
        m_root = m_real.bodyIndexByName(root_body);
        if (m_real.mb().body(0).name() != root_body)
            mc_rtc::log::warning(
                "[ResidualPolicy] mjlab root {} is not mc_rtc's floating base {}",
                root_body,
                m_real.mb().body(0).name());

        std::size_t dim = 0;
        for (const auto &term : terms)
        {
            Slot slot;
            slot.spec = &term;

            for (const char *joint : term.joints)
            {
                const auto it = std::find(ref_order.begin(), ref_order.end(), joint);
                // jointIndexByName on a missing joint terminates the process; probe first.
                if (it == ref_order.end() || !m_real.hasJoint(joint))
                    throw std::runtime_error(std::string{"term "} + term.name + ": robot has no joint " + joint);
                slot.ref_indices.push_back(static_cast<std::size_t>(it - ref_order.begin()));
                slot.mbc_indices.push_back(m_real.jointIndexByName(joint));
            }

            // The datastore calls, copied once: update() never looks a key up.
            for (const char *key : term.datastore)
            {
                if (!controller.datastore().has(key))
                    throw std::runtime_error(std::string{"term "} + term.name + ": datastore has no " + key);
                slot.scalars.push_back(controller.datastore().get<std::function<double()>>(key));
            }

            if (term.body != nullptr)
            {
                if (!m_real.hasBody(term.body))
                    throw std::runtime_error(std::string{"term "} + term.name + ": robot has no body " + term.body);
                slot.body         = m_real.bodyIndexByName(term.body);
                slot.body_to_site = site_transform(term.site);
            }

            m_uses_imu |= term.source == Source::imu_angular_velocity || term.source == Source::imu_heading_change;

            if (term.source == Source::joint_torque_fraction)
                slot.inverse_limit = vector(term.values).cwiseInverse();
            else if (term.values.size > 0)
                slot.offset = vector(term.values);

            slot.frame = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(term.frame_dim));
            slot.ring.assign(term.history, slot.frame);
            dim += term.history * term.frame_dim;
            m_slots.push_back(std::move(slot));
        }

        m_output = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(dim));

        // mjlab's root angular velocity is the root body's: the IMU must ride on it.
        if (!m_uses_imu) return;
        if (m_real.bodySensors().empty()) throw std::runtime_error("the IMU terms need a body sensor");
        const auto &imu = m_real.bodySensor();
        if (imu.parentBody() != root_body)
            throw std::runtime_error("body sensor " + imu.name() + " is on " + imu.parentBody() + ", not " + root_body);
        // sva rotations map the parent body's coordinates into the sensor's.
        m_imu_to_root = imu.X_b_s().rotation().transpose();
    }

    void ObservationBuilder::sample_imu()
    {
        if (!m_uses_imu) return;
        m_imu_yaw = mc_rbdyn::rpyFromQuat(m_real.bodySensor().orientation()).z();
        if (!m_heading_reference) m_heading_reference = m_imu_yaw;
    }

    void ObservationBuilder::zero_heading()
    {
        if (m_heading_reference) m_heading_reference = m_imu_yaw;
    }

    const Eigen::VectorXd &ObservationBuilder::update(const Eigen::VectorXd &previous_residual)
    {
        Eigen::Index offset = 0;
        for (auto &slot : m_slots)
        {
            compute(slot, previous_residual);
            push(slot);

            const auto h = slot.ring.size();
            const auto d = slot.frame.size();
            for (std::size_t k = 0; k < h; ++k)
            {
                m_output.segment(offset, d) = slot.ring[(slot.next + k) % h];
                offset += d;
            }
        }
        return m_output;
    }

    Eigen::Index ObservationBuilder::dim() const
    {
        return m_output.size();
    }

    bool ObservationBuilder::degraded() const
    {
        return std::any_of(m_slots.begin(), m_slots.end(), [](const Slot &s) { return s.degraded; });
    }

    std::vector<std::string> ObservationBuilder::degraded_terms() const
    {
        std::vector<std::string> names;
        for (const auto &slot : m_slots)
        {
            if (slot.degraded) names.emplace_back(slot.spec->name);
        }
        return names;
    }

    // One case per Source, no default: -Werror=switch turns a source without a case into a
    // build error.
    void ObservationBuilder::compute(Slot &slot, const Eigen::VectorXd &previous_residual)
    {
        const auto &mbc = m_real.mbc();
        // sva rotations map world coordinates into the body's.
        const auto &root_pose = mbc.bodyPosW[m_root];
        const auto &root_vel  = mbc.bodyVelB[m_root];
        auto       &frame     = slot.frame;
        slot.degraded         = false;

        switch (slot.spec->source)
        {
            case Source::real_root_lin_vel_b: frame = root_vel.linear(); break;
            case Source::real_root_ang_vel_b: frame = root_vel.angular(); break;
            case Source::real_root_projected_gravity:
                frame = root_pose.rotation() * Eigen::Vector3d(0.0, 0.0, -1.0);
                break;
            case Source::real_root_height: frame[0] = root_pose.translation().z(); break;
            case Source::real_root_vertical_velocity:
                frame[0] = (root_pose.rotation().transpose() * root_vel.linear()).z();
                break;
            case Source::encoder_pos_rel:
            case Source::encoder_vel_rel:
            {
                const bool  position = slot.spec->source == Source::encoder_pos_rel;
                const auto &values   = position ? m_real.encoderValues() : m_real.encoderVelocities();
                const auto &fallback = position ? mbc.q : mbc.alpha;
                slot.degraded = !read_joints(values, fallback, slot.ref_indices, slot.mbc_indices, m_ref_size, frame);
                if (slot.offset.size() > 0) frame -= slot.offset;
                break;
            }
            case Source::joint_torque_fraction:
            {
                const auto &tau = m_real.jointTorques();
                slot.degraded   = tau.size() != m_ref_size;
                for (std::size_t i = 0; i < slot.ref_indices.size(); ++i)
                {
                    const auto e = static_cast<Eigen::Index>(i);
                    frame[e]     = slot.degraded ? 0.0 : tau[slot.ref_indices[i]] * slot.inverse_limit[e];
                }
                break;
            }
            case Source::executed_residual:
                if (previous_residual.size() != frame.size())
                    throw std::logic_error("previous residual has the wrong size");
                frame = previous_residual;
                break;
            // The QP's robot: the output robot's CoM velocity always reads zero.
            case Source::control_com_velocity: frame = m_control.comVelocity(); break;
            case Source::datastore_scalars:
                for (std::size_t i = 0; i < slot.scalars.size(); ++i)
                {
                    frame[static_cast<Eigen::Index>(i)] = slot.scalars[i]();
                }
                break;
            case Source::real_site_lin_vel: frame = (slot.body_to_site * mbc.bodyVelB[slot.body]).linear(); break;
            case Source::imu_angular_velocity: frame = m_imu_to_root * m_real.bodySensor().angularVelocity(); break;
            // Unsampled until the first before(); training's heading starts at zero too.
            case Source::imu_heading_change:
                slot.degraded = !m_heading_reference;
                frame[0] = m_heading_reference ? std::remainder(m_imu_yaw - *m_heading_reference, 2.0 * M_PI) : 0.0;
                break;
        }
    }

    void ObservationBuilder::push(Slot &slot)
    {
        if (slot.pushes == 0)
        {
            std::fill(slot.ring.begin(), slot.ring.end(), slot.frame);
            slot.next = 0;
        }
        else
        {
            slot.ring[slot.next] = slot.frame;
            slot.next            = (slot.next + 1) % slot.ring.size();
        }
        ++slot.pushes;
    }
} // namespace residual_policy
