// Presses a GUI button of the running mc_rtc controller and reports what it did, for interfaces
// without a GUI client (MCControlG1):
//
//   gui_button [-s socket] Plugins/ResidualPolicy Arm
//
// socket is the GUI server's IPC socket prefix (GUIServer: IPC: Socket), /tmp/mc_rtc by default.
// The tool first waits for the controller's published GUI state, so it can tell "no controller is
// serving its GUI" from "the button is missing". It then sends the request and prints the labels
// of the button's category from the state half a second later. What the button did beyond its
// labels (a refusal to arm, say) is logged by the controller, not here.
#include <mc_rtc/Configuration.h>
#include <mc_rtc/gui/elements.h>

#include <nanomsg/nn.h>
#include <nanomsg/pipeline.h>
#include <nanomsg/pubsub.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    using Clock = std::chrono::steady_clock;

    // GUI state: [version, data, root category, ...]. A category is
    // [name, widget..., [subcategory...]] and a widget is [name, type, stack id, value...].
    std::optional<mc_rtc::Configuration> find_category(const mc_rtc::Configuration &state,
                                                       const std::vector<std::string> &path)
    {
        if (state.size() < 3) return std::nullopt;
        mc_rtc::Configuration category = state[2];
        for (const auto &name : path)
        {
            if (category.size() < 2) return std::nullopt;
            const auto children = category[category.size() - 1];
            bool       found    = false;
            for (std::size_t i = 0; i < children.size() && !found; ++i)
            {
                if (static_cast<std::string>(children[i][0]) == name)
                {
                    category = children[i];
                    found    = true;
                }
            }
            if (!found) return std::nullopt;
        }
        return category;
    }

    struct Widget
    {
        std::string           name;
        mc_rtc::gui::Elements type;
        std::string           text;  // a label's value
    };

    std::vector<Widget> widgets(const mc_rtc::Configuration &category)
    {
        std::vector<Widget> out;
        for (std::size_t i = 1; i + 1 < category.size(); ++i)
        {
            const auto  w    = category[i];
            const auto  type = static_cast<mc_rtc::gui::Elements>(static_cast<int>(w[1]));
            std::string text;
            if (type == mc_rtc::gui::Elements::Label) text = std::string{w.at(3, w[3].dump())};
            out.push_back({w[0], type, text});
        }
        return out;
    }

    // Receives GUI states until the deadline, or until the queue is empty once one has arrived
    // when until_deadline is false. Returns the newest.
    std::optional<mc_rtc::Configuration> receive_state(int sub, Clock::time_point deadline, bool until_deadline)
    {
        std::optional<mc_rtc::Configuration> state;
        while (Clock::now() < deadline)
        {
            void     *buf = nullptr;
            const int n   = nn_recv(sub, &buf, NN_MSG, NN_DONTWAIT);
            if (n > 0)
            {
                state = mc_rtc::Configuration::fromMessagePack(static_cast<const char *>(buf), n);
                nn_freemsg(buf);
                continue;
            }
            if (state && !until_deadline) break;
            nn_pollfd  pfd{sub, NN_POLLIN, 0};
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
            nn_poll(&pfd, 1, static_cast<int>(std::max<long>(1, left.count())));
        }
        return state;
    }

    void print_labels(const char *when, const mc_rtc::Configuration &category)
    {
        for (const auto &w : widgets(category))
            if (w.type == mc_rtc::gui::Elements::Label)
                std::printf("  %-6s %s: %s\n", when, w.name.c_str(), w.text.c_str());
    }
}  // namespace

int main(int argc, char **argv)
{
    std::string socket = "/tmp/mc_rtc";
    int         first  = 1;
    if (argc == 5 && std::strcmp(argv[1], "-s") == 0)
    {
        socket = argv[2];
        first  = 3;
    }
    if (argc - first != 2)
    {
        std::fprintf(stderr, "usage: %s [-s socket] Category/Subcategory Button\n", argv[0]);
        return 2;
    }
    const std::string        path_arg = argv[first];
    const std::string        button   = argv[first + 1];
    std::vector<std::string> path;
    std::stringstream        ss(path_arg);
    for (std::string part; std::getline(ss, part, '/');) path.push_back(part);

    const std::string pub_uri = "ipc://" + socket + "_pub.ipc";
    const std::string rep_uri = "ipc://" + socket + "_rep.ipc";
    const int         sub     = nn_socket(AF_SP, NN_SUB);
    const int         push    = nn_socket(AF_SP, NN_PUSH);
    const int         no_max  = -1;
    const int         send_ms = 1000;
    if (sub < 0 || push < 0 || nn_setsockopt(sub, NN_SUB, NN_SUB_SUBSCRIBE, "", 0) < 0
        || nn_setsockopt(sub, NN_SOL_SOCKET, NN_RCVMAXSIZE, &no_max, sizeof(no_max)) < 0
        || nn_setsockopt(push, NN_SOL_SOCKET, NN_SNDTIMEO, &send_ms, sizeof(send_ms)) < 0
        || nn_connect(sub, pub_uri.c_str()) < 0 || nn_connect(push, rep_uri.c_str()) < 0)
    {
        std::fprintf(stderr, "gui_button: nanomsg: %s\n", nn_strerror(nn_errno()));
        return 1;
    }

    const auto before = receive_state(sub, Clock::now() + std::chrono::seconds(3), false);
    if (!before)
    {
        std::fprintf(stderr,
                     "gui_button: no GUI state on %s in 3 s: no controller is serving its GUI there.\n"
                     "MCControlG1 serves it only while the controller runs, from \"Running Controller\" until\n"
                     "it switches to damping.\n",
                     pub_uri.c_str());
        return 1;
    }
    const auto category = find_category(*before, path);
    if (!category)
    {
        std::fprintf(stderr, "gui_button: the controller's GUI has no category %s\n", path_arg.c_str());
        return 1;
    }
    const auto in_category = widgets(*category);
    if (std::none_of(in_category.begin(), in_category.end(), [&](const Widget &w)
                     { return w.name == button && w.type == mc_rtc::gui::Elements::Button; }))
    {
        std::fprintf(stderr, "gui_button: %s has no button %s; it has:", path_arg.c_str(), button.c_str());
        for (const auto &w : in_category) std::fprintf(stderr, " %s", w.name.c_str());
        std::fprintf(stderr, "\n");
        return 1;
    }
    print_labels("before", *category);

    // The request format of mc_control::ControllerClient::send_request.
    mc_rtc::Configuration request;
    request.add("category", path);
    request.add("name", button);
    request.add("data", mc_rtc::Configuration{});
    const std::string out = request.dump();
    if (nn_send(push, out.c_str(), out.size() + 1, 0) < 0)
    {
        std::fprintf(stderr, "gui_button: sending to %s: %s\n", rep_uri.c_str(), nn_strerror(nn_errno()));
        return 1;
    }
    std::printf("pressed %s/%s\n", path_arg.c_str(), button.c_str());

    // The server handles requests at its next tick and publishes every GUIServer Timestep (50 ms by
    // default), so the newest state after half a second follows the press.
    const auto after = receive_state(sub, Clock::now() + std::chrono::milliseconds(500), true);
    if (const auto c = after ? find_category(*after, path) : std::nullopt) print_labels("after", *c);
    else std::printf("  no GUI state after the press: the controller stopped serving its GUI\n");
    nn_close(sub);
    nn_close(push);
    return 0;
}
