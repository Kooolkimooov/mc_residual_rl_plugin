#include "sha256.h"
#include <array>
#include <fstream>
#include <memory>
#include <openssl/evp.h>

namespace residual_policy
{
    std::optional<std::string> sha256_file(const std::string &path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file) return std::nullopt;

        const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(EVP_MD_CTX_new(), EVP_MD_CTX_free);
        if (!context || EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) != 1) return std::nullopt;

        std::array<char, 1 << 16> buffer{};
        while (file)
        {
            file.read(buffer.data(), buffer.size());
            const auto read = file.gcount();
            if (read > 0 && EVP_DigestUpdate(context.get(), buffer.data(), static_cast<std::size_t>(read)) != 1)
                return std::nullopt;
        }
        if (file.bad()) return std::nullopt;

        std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
        unsigned int                               length = 0;
        if (EVP_DigestFinal_ex(context.get(), digest.data(), &length) != 1) return std::nullopt;

        static constexpr char hex[] = "0123456789abcdef";
        std::string           out;
        out.reserve(2 * length);
        for (unsigned int i = 0; i < length; ++i)
        {
            out.push_back(hex[digest[i] >> 4]);
            out.push_back(hex[digest[i] & 0x0f]);
        }
        return out;
    }
} // namespace residual_policy
