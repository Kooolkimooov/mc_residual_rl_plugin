#pragma once

#include <Eigen/Core>
#include <SpaceVecAlg/SpaceVecAlg>
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include "export_types.h"

namespace mc_control
{
    struct MCController;
}

namespace mc_rbdyn
{
    struct Robot;
}

namespace residual_policy
{
    // The actor observation rebuilt from mc_rtc state, term by term, with mjlab's
    // history layout: each term's frames oldest first, backfilled on the first push.
    // Construction resolves every name (joints, bodies, datastore calls) and allocates
    // every buffer; update() only reads state and copies.
    class ObservationBuilder
    {
        public:
            ObservationBuilder(Span<Term> terms, const std::string &root_body, mc_control::MCController &controller);

            const Eigen::VectorXd &update(const Eigen::VectorXd &previous_residual);
            // Reads the IMU attitude as the interface wrote it: call from before(), since the
            // Attitude observer overwrites it with its gyro-integrated, drifting estimate.
            void sample_imu();
            // Makes the current IMU yaw the heading imu_heading_change is measured from.
            void zero_heading();

            Eigen::Index dim() const;
            // True when the last update filled a term from a stand-in, e.g. missing torque sensors.
            bool                     degraded() const;
            std::vector<std::string> degraded_terms() const;

        private:
            struct Slot
            {
                    const Term                          *spec = nullptr;
                    std::vector<std::size_t>             ref_indices; // in refJointOrder
                    std::vector<unsigned int>            mbc_indices; // in the real robot's mbc
                    Eigen::VectorXd                      offset;      // joint defaults
                    Eigen::VectorXd                      inverse_limit;
                    std::vector<std::function<double()>> scalars;
                    unsigned int                         body         = 0;
                    sva::PTransformd                     body_to_site = sva::PTransformd::Identity();
                    Eigen::VectorXd                      frame;
                    std::vector<Eigen::VectorXd>         ring;
                    std::size_t                          next     = 0;
                    std::size_t                          pushes   = 0;
                    bool                                 degraded = false;
            };

            void compute(Slot &slot, const Eigen::VectorXd &previous_residual);
            void push(Slot &slot);

            const mc_rbdyn::Robot &m_real;
            const mc_rbdyn::Robot &m_control;
            unsigned int           m_root     = 0;
            bool                   m_uses_imu = false;
            Eigen::Matrix3d        m_imu_to_root = Eigen::Matrix3d::Identity();
            double                 m_imu_yaw     = 0.0;
            std::optional<double>  m_heading_reference;
            std::size_t            m_ref_size = 0;
            std::vector<Slot>      m_slots;
            Eigen::VectorXd        m_output;
    };
} // namespace residual_policy
