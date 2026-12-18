#pragma once

// The export this plugin is built for, checked at compile time. deploy.h is written by
// mc_mjlab's scripts/export_policy.py; CMake puts the export directory on the include path
// and refuses a deploy.h that does not match its deploy.json.

#include <cstddef>
#include <iterator>
#include <utility>
#include "deploy.h"
#include "export_types.h"

namespace residual_policy::exported
{
    // The deploy.h layout this code reads.
    inline constexpr int supported_format = 4;
    static_assert(format_version == supported_format, "deploy.h was written for another plugin version");
    static_assert(policy_dt > 0.0, "the policy period must be positive");

    constexpr std::size_t observation_dim()
    {
        std::size_t dim = 0;
        for (const auto &term : terms)
        {
            dim += term.history * term.frame_dim;
        }
        return dim;
    }

    inline constexpr std::size_t residual_dim = residual.joints.size;

    namespace check
    {
        constexpr bool same_names(Span<const char *> a, Span<const char *> b)
        {
            if (a.size != b.size) return false;
            for (std::size_t i = 0; i < a.size; ++i)
            {
                if (!same(a[i], b[i])) return false;
            }
            return true;
        }

        constexpr bool unique_names(Span<const char *> names)
        {
            for (std::size_t i = 0; i < names.size; ++i)
            {
                for (std::size_t j = i + 1; j < names.size; ++j)
                {
                    if (same(names[i], names[j])) return false;
                }
            }
            return true;
        }

        constexpr bool all_positive(Span<double> values)
        {
            for (const double v : values)
            {
                if (!(v > 0.0)) return false;
            }
            return true;
        }

        constexpr bool all_zero(Span<double> values)
        {
            for (const double v : values)
            {
                if (v != 0.0) return false;
            }
            return true;
        }

        constexpr bool ordered(Span<double> lower, Span<double> upper)
        {
            for (std::size_t i = 0; i < lower.size; ++i)
            {
                if (!(lower[i] <= upper[i])) return false;
            }
            return true;
        }

        constexpr bool joint_source(Source source)
        {
            return fixed_width(source) == 0 && source != Source::datastore_scalars;
        }

        constexpr std::size_t produced_width(const Term &term)
        {
            if (fixed_width(term.source) != 0) return fixed_width(term.source);
            return term.source == Source::datastore_scalars ? term.datastore.size : term.joints.size;
        }

        // One instantiation per term, so a failure names the term's index (CheckTerm<i>).
        template <std::size_t I> struct CheckTerm
        {
                static constexpr const Term &term = terms[I];
                static_assert(term.history >= 1, "an observation term needs a history of at least 1");
                static_assert(term.frame_dim >= 1, "an observation term is empty");
                static_assert(
                    term.frame_dim == produced_width(term),
                    "an observation term's frame_dim differs from what its source computes");
                static_assert(
                    joint_source(term.source) == (term.joints.size > 0),
                    "joints are listed for joint sources, and only for them");
                static_assert(
                    (term.source == Source::datastore_scalars) == (term.datastore.size > 0),
                    "datastore keys are listed for datastore_scalars, and only for it");
                static_assert(
                    term.values.size == 0 || term.values.size == term.joints.size,
                    "an observation term has the wrong number of joint values");
                static_assert(
                    term.source != Source::joint_torque_fraction ||
                        (term.values.size == term.joints.size && all_positive(term.values)),
                    "joint_torque_fraction needs one positive effort limit per joint");
                static_assert(
                    term.source != Source::executed_residual || same_names(term.joints, residual.joints),
                    "executed_residual must list the residual joints in action order");
                static_assert(
                    (term.source == Source::real_site_lin_vel) == (term.body != nullptr),
                    "real_site_lin_vel needs a site parent body, and only it has one");
                static_assert(
                    term.site.quaternion_wxyz[0] != 0.0 || term.site.quaternion_wxyz[1] != 0.0 ||
                        term.site.quaternion_wxyz[2] != 0.0 || term.site.quaternion_wxyz[3] != 0.0,
                    "a site quaternion is zero");
                static constexpr bool ok = true;
        };

        template <std::size_t... I> constexpr bool terms_ok(std::index_sequence<I...>)
        {
            return (CheckTerm<I>::ok && ...);
        }

        static_assert(std::size(terms) > 0, "the export has no observation terms");
        static_assert(terms_ok(std::make_index_sequence<std::size(terms)>{}));

        static_assert(residual.mode == ResidualMode::joint_position);
        static_assert(residual_dim > 0, "the export has no residual joints");
        static_assert(unique_names(residual.joints), "a residual joint is listed twice");
        static_assert(
            residual.scale.size == residual_dim && residual.offset.size == residual_dim &&
                residual.clip_lower.size == residual_dim && residual.clip_upper.size == residual_dim &&
                residual.position_lower.size == residual_dim && residual.position_upper.size == residual_dim,
            "a residual array differs in length from the residual joints");
        // RL-QP's inference wrapper answers a failure with a zero action. A zero offset makes
        // that a zero residual instead of a silent constant one.
        static_assert(all_zero(residual.offset), "residual offsets must be zero");
        static_assert(ordered(residual.clip_lower, residual.clip_upper), "a residual clip is inverted");
        static_assert(
            ordered(residual.position_lower, residual.position_upper), "a residual position bound is inverted");
    } // namespace check
} // namespace residual_policy::exported
