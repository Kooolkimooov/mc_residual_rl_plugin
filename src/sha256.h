#pragma once

#include <optional>
#include <string>

namespace residual_policy
{
    // Lowercase hex digest of a file's bytes, or nothing if it cannot be read.
    std::optional<std::string> sha256_file(const std::string &path);
} // namespace residual_policy
