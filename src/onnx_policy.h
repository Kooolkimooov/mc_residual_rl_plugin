#pragma once

#include <Eigen/Core>
#include <memory>
#include <string>
#include <vector>

class RLPolicyInterface;

namespace residual_policy
{
    // RL-QP's RLPolicyInterface, unmodified, bound to one hashed model file.
    class OnnxPolicy
    {
        public:
            OnnxPolicy(
                const std::string              &path,
                const std::string              &sha256,
                std::size_t                     inputs,
                const std::vector<std::string> &joints);
            ~OnnxPolicy();

            Eigen::VectorXd evaluate(const Eigen::VectorXd &observation);

        private:
            std::unique_ptr<RLPolicyInterface> m_model;
    };
} // namespace residual_policy
