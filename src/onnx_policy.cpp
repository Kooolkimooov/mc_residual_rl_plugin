#include "onnx_policy.h"
#include <policy/RLPolicyInterface.h>
#include <sstream>
#include <stdexcept>
#include "sha256.h"

namespace residual_policy
{
    namespace
    {
        std::vector<std::string> split(const std::string &list)
        {
            std::vector<std::string> out;
            std::stringstream        stream(list);
            for (std::string item; std::getline(stream, item, ',');)
            {
                out.push_back(item);
            }
            return out;
        }
    } // namespace

    OnnxPolicy::OnnxPolicy(
        const std::string &path, const std::string &sha256, std::size_t inputs, const std::vector<std::string> &joints)
    {
        const auto digest = sha256_file(path);
        if (!digest) throw std::runtime_error("cannot read the policy model " + path);
        if (*digest != sha256) throw std::runtime_error(path + " is not the model this plugin was built for");

        const auto metadata = RLPolicyInterface::readMetadata(path);
        const auto names    = metadata.find("joint_names");
        if (names == metadata.end() || split(names->second) != joints)
            throw std::runtime_error("the model's joint_names differ from the export's residual joints");

        m_model = std::make_unique<RLPolicyInterface>(path);
        if (!m_model->isLoaded()) throw std::runtime_error("RL-QP could not load " + path);
        if (static_cast<std::size_t>(m_model->getObservationSize()) != inputs ||
            static_cast<std::size_t>(m_model->getActionSize()) != joints.size())
            throw std::runtime_error("the model's dimensions differ from the export");
    }

    OnnxPolicy::~OnnxPolicy() = default;

    // RL-QP logs an inference error and returns zeros; with zero offsets that is a zero residual.
    Eigen::VectorXd OnnxPolicy::evaluate(const Eigen::VectorXd &observation)
    {
        return m_model->predict(observation);
    }
} // namespace residual_policy
