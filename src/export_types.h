#pragma once

// The vocabulary of the deploy.h header mc_mjlab's scripts/export_policy.py writes next to
// each export. The header is constexpr data only; exported.h checks it at compile time.

#include <array>
#include <cstddef>
#include <optional>

namespace residual_policy
{
    // A view of a constexpr array, usable in constant expressions (C++17 has no std::span).
    template <typename T> struct Span
    {
            const T    *data = nullptr;
            std::size_t size = 0;

            constexpr Span() = default;
            template <std::size_t N> constexpr Span(const T (&array)[N]) : data(array), size(N)
            {}

            constexpr const T &operator[](std::size_t i) const
            {
                return data[i];
            }
            constexpr const T *begin() const
            {
                return data;
            }
            constexpr const T *end() const
            {
                return data + size;
            }
    };

    // Where the plugin reads each observation term from. A source the C++ does not
    // implement is a compile error in the header; one without a compute case is a
    // -Werror=switch error in observation.cpp.
    enum class Source
    {
        real_root_lin_vel_b,
        real_root_ang_vel_b,
        real_root_projected_gravity,
        real_root_height,
        real_root_vertical_velocity,
        encoder_pos_rel,
        encoder_vel_rel,
        joint_torque_fraction,
        executed_residual,
        control_com_velocity,
        datastore_scalars,
        real_site_lin_vel,
        imu_angular_velocity,
        imu_heading_change,
    };

    // Values per frame a source produces; 0 means one per listed joint or datastore key.
    constexpr std::size_t fixed_width(Source source)
    {
        switch (source)
        {
            case Source::real_root_lin_vel_b:
            case Source::real_root_ang_vel_b:
            case Source::real_root_projected_gravity:
            case Source::control_com_velocity:
            case Source::real_site_lin_vel:
            case Source::imu_angular_velocity: return 3;
            case Source::real_root_height:
            case Source::real_root_vertical_velocity:
            case Source::imu_heading_change: return 1;
            case Source::encoder_pos_rel:
            case Source::encoder_vel_rel:
            case Source::joint_torque_fraction:
            case Source::executed_residual:
            case Source::datastore_scalars: return 0;
        }
        return 0;
    }

    // A MuJoCo site in its parent body, quaternion wxyz.
    struct Site
    {
            std::array<double, 3> position{};
            std::array<double, 4> quaternion_wxyz{1.0, 0.0, 0.0, 0.0};
    };

    struct Term
    {
            const char        *name;
            Source             source;
            std::size_t        history;
            std::size_t        frame_dim;
            Span<const char *> joints;    // joint terms, in column order
            Span<double>       values;    // joint defaults, or effort limits for joint_torque_fraction
            Span<const char *> datastore; // datastore_scalars keys
            const char        *body;      // real_site_lin_vel parent body
            Site               site;
    };

    enum class ResidualMode
    {
        joint_position,
    };

    struct ResidualMap
    {
            ResidualMode       mode;
            Span<const char *> joints;
            Span<double>       scale, offset, clip_lower, clip_upper, position_lower, position_upper;
    };

    struct ProvenanceFile
    {
            const char *role;
            const char *source;
            bool        present;
            const char *sha256; // empty when absent
    };

    struct ProvenanceArtifact
    {
            const char *source;
            const char *sha256;
    };

    // The base controller training ran against: mc_mjlab's base_controller_provenance.
    struct Provenance
    {
            const char              *controller_name;
            const char              *robot_module;
            std::optional<double>    timestep; // the project mc_rtc.yaml's Timestep
            Span<ProvenanceFile>     files;
            Span<ProvenanceArtifact> artifacts;
    };

    constexpr bool same(const char *a, const char *b)
    {
        if (a == nullptr || b == nullptr) return a == b;
        for (; *a != '\0' && *a == *b; ++a, ++b)
        {
        }
        return *a == *b;
    }
} // namespace residual_policy
