// The identity check on the running base controller (mc_rtc's Ticker), against the export's
// provenance and forged variants of it: allowed_differences: [controller_binary] waives every
// check on the controller's binaries, and nothing else.
#include <cstdio>
#include <filesystem>
#include <mc_control/Ticker.h>
#include <string>
#include <vector>
#include "exported.h"
#include "provenance_check.h"

namespace
{
    using namespace residual_policy;

    int failures = 0;

    std::string join(const std::vector<std::string> &items)
    {
        std::string out;
        for (const auto &item : items) out += (out.empty() ? "" : "; ") + item;
        return out;
    }

    bool mentions(const std::vector<std::string> &items, const std::string &text)
    {
        for (const auto &item : items)
            if (item.find(text) != std::string::npos) return true;
        return false;
    }

    void expect(bool ok, const std::string &what, const ProvenanceReport &report)
    {
        if (ok) return;
        std::fprintf(stderr,
                     "FAIL: %s\n  mismatches: %s\n  allowed: %s\n",
                     what.c_str(),
                     join(report.mismatches).c_str(),
                     join(report.allowed).c_str());
        ++failures;
    }

    template <typename T> Span<T> span(const std::vector<T> &items)
    {
        Span<T> out;
        out.data = items.data();
        out.size = items.size();
        return out;
    }
} // namespace

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        std::fprintf(stderr, "usage: %s base.yaml\n", argv[0]);
        return 2;
    }
    mc_control::Ticker::Configuration config;
    config.mc_rtc_configuration = argv[1];
    config.no_sync              = true;
    mc_control::Ticker ticker(config);
    auto              &gc       = ticker.controller();
    const auto        &recorded = exported::provenance;
    const std::set<std::string> none, binary{"controller_binary"};

    // The stack as recorded: this machine built the training binaries.
    const auto as_recorded = check_provenance(recorded, gc, none);
    expect(as_recorded.ok(), "the recorded stack is refused", as_recorded);

    // Every binary changed since training, as a rebuild would.
    std::vector<ProvenanceArtifact> rebuilt(recorded.artifacts.begin(), recorded.artifacts.end());
    const std::string               zeros(64, '0');
    for (auto &artifact : rebuilt) artifact.sha256 = zeros.c_str();
    auto forged      = recorded;
    forged.artifacts = span(rebuilt);
    auto report      = check_provenance(forged, gc, none);
    expect(!report.ok() && mentions(report.mismatches, "changed since training"),
           "a changed binary is accepted",
           report);
    report = check_provenance(forged, gc, binary);
    expect(report.ok() && mentions(report.allowed, "changed since training"),
           "controller_binary does not waive a changed binary",
           report);

    // Binaries recorded at another path, as on another machine: missing, and the running
    // controller's code is in none of them.
    std::vector<std::string> elsewhere;
    for (const auto &artifact : recorded.artifacts)
        elsewhere.push_back("/elsewhere/" + std::filesystem::path(artifact.source).filename().string());
    std::vector<ProvenanceArtifact> moved(recorded.artifacts.begin(), recorded.artifacts.end());
    for (std::size_t i = 0; i < moved.size(); ++i) moved[i].source = elsewhere[i].c_str();
    forged.artifacts = span(moved);
    report           = check_provenance(forged, gc, none);
    expect(!report.ok() && mentions(report.mismatches, "is missing")
               && mentions(report.mismatches, "not a recorded artifact"),
           "binaries at another path are accepted",
           report);
    report = check_provenance(forged, gc, binary);
    expect(report.ok() && mentions(report.allowed, "not a recorded artifact"),
           "controller_binary does not waive binaries at another path",
           report);

    // controller_binary leaves the config files checked: the controller's own etc config changed.
    std::vector<ProvenanceFile> files(recorded.files.begin(), recorded.files.end());
    const std::string           etc_config = "/etc/" + std::string{recorded.controller_name} + ".yaml";
    bool                        forged_one = false;
    for (auto &file : files)
    {
        const std::string source = file.source;
        if (file.present && source.size() > etc_config.size()
            && source.compare(source.size() - etc_config.size(), etc_config.size(), etc_config) == 0)
        {
            file.sha256 = zeros.c_str();
            forged_one  = true;
        }
    }
    if (!forged_one)
    {
        std::fprintf(stderr, "FAIL: the provenance records no %s\n", etc_config.c_str());
        return 1;
    }
    forged       = recorded;
    forged.files = span(files);
    report       = check_provenance(forged, gc, binary);
    expect(!report.ok() && mentions(report.mismatches, "changed since training"),
           "controller_binary waives a changed controller config",
           report);

    if (failures == 0) std::printf("controller_binary waives the binary checks, and only those\n");
    return failures == 0 ? 0 : 1;
}
