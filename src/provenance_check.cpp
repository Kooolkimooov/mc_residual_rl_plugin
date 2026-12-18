#include "provenance_check.h"
#include <dlfcn.h>
#include <filesystem>
#include <mc_rtc/path.h>
#include "sha256.h"

namespace residual_policy
{
    namespace
    {
        std::string canonical(const std::string &path)
        {
            std::error_code error;
            const auto      out = std::filesystem::canonical(path, error);
            return error ? path : out.string();
        }

        // The shared object holding the controller's vtable, i.e. its class code.
        std::string controller_library(const mc_control::MCController &controller)
        {
            const void *vtable = *reinterpret_cast<const void *const *>(&controller);
            Dl_info     info{};
            if (dladdr(vtable, &info) == 0 || info.dli_fname == nullptr) return {};
            return canonical(info.dli_fname);
        }

        // Of a controller's per-robot files only the main robot's is loaded (and counts).
        bool other_robot_config(
            const std::filesystem::path &source, const std::string &controller, const std::string &module)
        {
            return source.parent_path().filename() == controller && source.stem() != module;
        }
    } // namespace

    ProvenanceReport check_provenance(
        const Provenance &provenance, mc_control::MCGlobalController &gc, const std::set<std::string> &allowed)
    {
        ProvenanceReport out;
        auto             flag = [&](const std::string &key, const std::string &what)
        { (allowed.count(key) ? out.allowed : out.mismatches).push_back(what); };

        const std::string controller = provenance.controller_name;
        const std::string module     = provenance.robot_module;
        if (gc.current_controller() != controller)
            out.mismatches.push_back("enabled controller " + gc.current_controller() + ", trained with " + controller);
        if (gc.controller().robot().module().name != module)
            out.mismatches.push_back(
                "main robot module " + gc.controller().robot().module().name + ", trained with " + module);

        // The process mc_rtc.yaml differs per deployment by design; only its Timestep must
        // match, and the exporter read that one out already.
        if (provenance.timestep && *provenance.timestep != gc.timestep())
            out.mismatches.push_back(
                "Timestep " + std::to_string(gc.timestep()) + ", trained with " + std::to_string(*provenance.timestep));

        for (const auto &file : provenance.files)
        {
            const std::string role   = file.role;
            const std::string source = file.source;
            if (role == "project_mc_rtc" || role == "user_mc_rtc") continue;
            if (other_robot_config(source, controller, module)) continue;

            const auto digest = sha256_file(source);
            if (!file.present)
            {
                if (digest) flag(role, role + " " + source + " exists, it did not at training");
                continue;
            }
            if (!digest)
                flag(role, role + " " + source + " is missing");
            else if (*digest != file.sha256)
                flag(role, role + " " + source + " changed since training");
        }

        // mc_rtc also reads <path>/etc/<controller>.yaml (and the per-robot file) from every
        // ControllerModulePaths entry: any such file training did not record is a difference.
        std::set<std::string> recorded_files;
        for (const auto &file : provenance.files)
        {
            recorded_files.insert(canonical(file.source));
        }
        std::vector<std::filesystem::path> searched;
        for (const auto &directory : gc.configuration().controller_module_paths)
        {
            searched.push_back(std::filesystem::path(directory) / "etc" / controller);
            searched.push_back(std::filesystem::path(directory) / controller / module);
        }
        const std::filesystem::path user = mc_rtc::user_config_directory_path("controllers");
        searched.push_back(user / controller);
        searched.push_back(user / controller / module);
        for (const auto &stem : searched)
        {
            for (const char *extension : {".conf", ".yaml", ".yml"})
            {
                auto candidate = stem;
                candidate += extension;
                if (std::filesystem::exists(candidate) && !recorded_files.count(canonical(candidate.string())))
                    flag(candidate.string(), "unrecorded controller config " + candidate.string());
            }
        }

        // The binary checks. A rebuild elsewhere has other paths and bytes, so they refuse every
        // deployment off the training machine; controller_binary waives all of them until mc_mjlab
        // records a controller identity that survives a rebuild.
        const bool waived      = allowed.count("controller_binary") > 0;
        auto       flag_binary = [&](const std::string &key, const std::string &what)
        { (waived || allowed.count(key) ? out.allowed : out.mismatches).push_back(what); };

        const auto running  = controller_library(gc.controller());
        bool       recorded = false;
        for (const auto &artifact : provenance.artifacts)
        {
            const std::string source = artifact.source;
            const auto        digest = sha256_file(source);
            if (!digest)
                flag_binary(source, "artifact " + source + " is missing");
            else if (*digest != artifact.sha256)
                flag_binary(source, "artifact " + source + " changed since training");
            recorded = recorded || canonical(source) == running;
        }
        if (!recorded)
            flag_binary(
                "controller_library",
                "the running controller's code is in " +
                    (running.empty() ? std::string{"an unknown object"} : running) + ", not a recorded artifact");
        return out;
    }
} // namespace residual_policy
