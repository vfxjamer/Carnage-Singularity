// buta-ppo/src/vis/visualizer_main.cpp
#include "ws_server.hpp"

#include "action/default_action.hpp"
#include "buta_ppo/ffi.h"
#include "env/rocketsim_env.hpp"
#include "external/bots.hpp"
#include "obs/default_obs.hpp"
#include "platform/process.hpp"
#include "platform/timing.hpp"
#include "rl/actor_critic.hpp"
#include "state/setters.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace ffi = buta_ppo::ffi;
using namespace buta_ppo;

namespace {

std::atomic<bool> g_stop_vis{false};

std::string read_text_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string load_visualizer_html(const char* argv0) {
    const std::vector<fs::path> candidates = {
        fs::current_path() / "visualizer" / "index.html",
        fs::path(argv0).parent_path() / "visualizer" / "index.html",
        fs::path(argv0).parent_path().parent_path() / "visualizer" / "index.html",
    };
    for (const auto& p : candidates) {
        if (fs::is_regular_file(p)) {
            std::string html = read_text_file(p);
            if (!html.empty()) return html;
        }
    }
    return "<html><body style='background:#070a10;color:#fff;font-family:sans-serif;padding:32px;'>"
           "<h2>visualizer/index.html not found</h2>"
           "<p>Run buta_vis from the repository root directory.</p></body></html>";
}

std::string resolve_model_path(const std::string& input) {
    if (input.empty()) return {};
    const fs::path p(input);
    if (fs::is_regular_file(p)) return p.string();
    if (fs::is_regular_file(p / "model.pt")) return (p / "model.pt").string();

    if (fs::is_directory(p)) {
        const std::regex pat("^carnage_buta_(\\d+)$");
        int64_t best_step = -1;
        fs::path best_model;
        for (const auto& entry : fs::directory_iterator(p)) {
            if (!entry.is_directory()) continue;
            const std::string name = entry.path().filename().string();
            std::smatch m;
            if (std::regex_match(name, m, pat)) {
                const fs::path mp = entry.path() / "model.pt";
                if (fs::is_regular_file(mp)) {
                    const int64_t step = std::stoll(m[1].str());
                    if (step > best_step) {
                        best_step = step;
                        best_model = mp;
                    }
                }
            }
        }
        if (!best_model.empty()) return best_model.string();
    }
    return {};
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

std::optional<std::string> extract_json_string(const std::string& json, const std::string& key) {
    const std::string pat = "\"" + key + "\"\\s*:\\s*\"([^\"]*)\"";
    std::smatch m;
    const std::regex re(pat);
    if (std::regex_search(json, m, re)) return m[1].str();
    return std::nullopt;
}

std::optional<double> extract_json_number(const std::string& json, const std::string& key) {
    const std::string pat = "\"" + key + "\"\\s*:\\s*([-0-9.eE+]+)";
    std::smatch m;
    const std::regex re(pat);
    if (std::regex_search(json, m, re)) {
        try { return std::stod(m[1].str()); } catch (...) {}
    }
    return std::nullopt;
}

std::optional<bool> extract_json_bool(const std::string& json, const std::string& key) {
    const std::string pat = "\"" + key + "\"\\s*:\\s*(true|false)";
    std::smatch m;
    const std::regex re(pat);
    if (std::regex_search(json, m, re)) return (m[1].str() == "true");
    return std::nullopt;
}

struct VisSession {
    std::string mode = "1v1";     // 1v1 | 2v2 | 3v3
    std::string opp = "self";     // self | nexto | idle
    std::string setter = "mix";   // mix | kickoff | random_ground | random_air
    bool stochastic = false;
    bool paused = false;
    double speed = 1.0;

    int score_blue = 0;
    int score_orange = 0;
    int goal_pause_ticks = 0;
    std::string last_goal_team;

    rl::ModelConfig model_cfg{};
    rl::ActorCritic policy{nullptr};
    std::string model_status = "No checkpoint loaded (random weights)";

    std::shared_ptr<external::ExternalBot> nexto_bot;
    std::string nexto_path = "src/external/nexto/nexto-model.pt";

    std::unique_ptr<obs::DefaultObs> obs_builder;
    action::DefaultAction action_parser;

    std::unique_ptr<state::StateSetter> setter_kickoff;
    std::unique_ptr<state::StateSetter> setter_ground;
    std::unique_ptr<state::StateSetter> setter_air;

    ffi::ArenaPtr arena;
    ffi::ArenaPtr snapshot_arena;
    ffi::ArenaState arena_state{};
    std::vector<env::AgentMeta> agents;
    std::vector<std::unique_ptr<external::ExternalController>> controllers;
    std::vector<ffi::CarControls> current_controls;
    std::vector<float> current_values;
    bool kickoff_pause = false;

    std::mt19937 rng{std::random_device{}()};
    std::mt19937 replay_rng;

    bool load_checkpoint(const std::string& path_or_dir) {
        const std::string resolved = resolve_model_path(path_or_dir);
        if (resolved.empty()) {
            model_status = "Not found: " + path_or_dir;
            return false;
        }
        try {
            rl::ModelConfig cfg;
            if (const auto saved_cfg = rl::read_model_config(resolved)) {
                cfg = *saved_cfg;
            } else {
                cfg.network.use_tcern = false;
                cfg.network.obs_size = 319;
                cfg.network.action_size = 90;
                cfg.network.shared_layers = {1280, 1280, 1024};
                cfg.network.actor_layers = {768, 512};
                cfg.network.critic_layers = {1024, 768};
                cfg.network.use_layer_norm = true;
                cfg.max_players_per_team = 3;
                cfg.ticks_per_step = 8;
            }

            rl::ActorCritic net(cfg.network);
            net->to(torch::kCPU);
            net->eval();
            net->load_weights(resolved);

            model_cfg = cfg;
            policy = net;
            obs_builder = std::make_unique<obs::DefaultObs>(
                static_cast<size_t>(cfg.max_players_per_team),
                static_cast<uint8_t>(cfg.ticks_per_step)
            );
            model_status = "Loaded: " + resolved;
            std::cout << "[Vis] " << model_status << " (" << rl::describe_model_config(cfg) << ")\n";
            return true;
        } catch (const std::exception& e) {
            model_status = std::string("Load failed: ") + e.what();
            std::cerr << "[Vis WARN] " << model_status << "\n";
            return false;
        }
    }

    void ensure_default_policy() {
        if (policy.get() != nullptr) return;
        model_cfg.network.use_tcern = false;
        model_cfg.network.obs_size = 319;
        model_cfg.network.action_size = 90;
        model_cfg.network.shared_layers = {1280, 1280, 1024};
        model_cfg.network.actor_layers = {768, 512};
        model_cfg.network.critic_layers = {1024, 768};
        model_cfg.network.use_layer_norm = true;
        model_cfg.max_players_per_team = 3;
        model_cfg.ticks_per_step = 8;

        policy = rl::ActorCritic(model_cfg.network);
        policy->to(torch::kCPU);
        policy->eval();
        obs_builder = std::make_unique<obs::DefaultObs>(3, 8);
    }

    int team_size() const {
        if (mode == "2v2") return 2;
        if (mode == "3v3") return 3;
        return 1;
    }

    void rebuild_arena() {
        ensure_default_policy();
        arena = ffi::create_arena(0);
        agents.clear();
        controllers.clear();

        const int n = team_size();
        for (int i = 0; i < n; ++i) {
            const uint32_t cid = ffi::add_car(arena, ffi::Team::Blue);
            agents.push_back({cid, ffi::Team::Blue});
            controllers.push_back(nullptr);
        }

        if (opp == "nexto" && !nexto_bot && fs::is_regular_file(nexto_path)) {
            external::NextoOptions opts;
            opts.device = torch::kCPU;
            opts.beta = 1.0f;
            nexto_bot = external::create_nexto_bot(nexto_path, opts);
            std::cout << "[Vis] Loaded Nexto on CPU: " << nexto_path << "\n";
        }

        for (int i = 0; i < n; ++i) {
            const uint32_t cid = ffi::add_car(arena, ffi::Team::Orange);
            agents.push_back({cid, ffi::Team::Orange});
            if (opp == "nexto" && nexto_bot) {
                controllers.push_back(nexto_bot->make_controller(cid));
            } else {
                controllers.push_back(nullptr);
            }
        }

        current_controls.assign(agents.size(), ffi::CarControls{});
        current_values.assign(agents.size(), 0.0f);
        reset_episode(false);
    }

    void reset_episode(bool replay_same) {
        goal_pause_ticks = 0;
        last_goal_team.clear();

        if (replay_same && snapshot_arena) {
            ffi::copy_arena(arena, snapshot_arena);
            ffi::get_arena_state(arena, arena_state);
            rng = replay_rng;
        } else {
            replay_rng = rng;
            if (setter == "kickoff") {
                setter_kickoff->apply(arena, arena_state, agents, rng);
            } else if (setter == "random_ground") {
                setter_ground->apply(arena, arena_state, agents, rng);
            } else if (setter == "random_air") {
                setter_air->apply(arena, arena_state, agents, rng);
            } else {
                std::uniform_real_distribution<float> u(0.0f, 1.0f);
                const float r = u(rng);
                if (r < 0.10f) setter_kickoff->apply(arena, arena_state, agents, rng);
                else if (r < 0.55f) setter_ground->apply(arena, arena_state, agents, rng);
                else setter_air->apply(arena, arena_state, agents, rng);
            }
            ffi::settle_contacts(arena, arena_state);
            snapshot_arena = ffi::clone_arena(arena);
        }

        obs_builder->reset();
        obs_builder->team_indices_rand(agents);
        kickoff_pause = (arena_state.ball.phys.vel[0] == 0.0f && arena_state.ball.phys.vel[1] == 0.0f && arena_state.ball.phys.vel[2] == 0.0f);

        // Recreate external controllers on new episode.
        for (size_t i = 0; i < agents.size(); ++i) {
            if (agents[i].team == ffi::Team::Orange && opp == "nexto" && nexto_bot) {
                controllers[i] = nexto_bot->make_controller(agents[i].car_id);
            } else {
                controllers[i].reset();
            }
        }
        infer_policy_step();
    }

    void infer_policy_step() {
        const size_t obs_dim = obs_builder->get_obs_size();
        const size_t act_dim = action_parser.get_action_space_size();

        std::vector<size_t> policy_indices;
        for (size_t i = 0; i < agents.size(); ++i) {
            if (agents[i].team == ffi::Team::Orange && (opp == "nexto" || opp == "idle")) {
                if (opp == "idle") current_controls[i] = ffi::CarControls{};
                continue;
            }
            policy_indices.push_back(i);
        }

        if (policy_indices.empty()) return;

        const int64_t b = static_cast<int64_t>(policy_indices.size());
        torch::Tensor obs_t = torch::empty({b, static_cast<int64_t>(obs_dim)}, torch::kFloat32);
        torch::Tensor masks_t = torch::empty({b, static_cast<int64_t>(act_dim)}, torch::kFloat32);

        for (int64_t row = 0; row < b; ++row) {
            const size_t idx = policy_indices[static_cast<size_t>(row)];
            obs_builder->build_obs(arena_state, agents, static_cast<uint32_t>(idx), obs_t.data_ptr<float>() + row * obs_dim);
            action_parser.get_action_mask(arena_state.cars[agents[idx].car_id], masks_t.data_ptr<float>() + row * act_dim);
        }

        torch::NoGradGuard no_grad;
        auto [logits, values] = policy->forward(obs_t);
        const torch::Tensor masked = logits.masked_fill(masks_t.to(torch::kBool).logical_not(), -1e8f);
        torch::Tensor chosen;
        if (stochastic) {
            const torch::Tensor probs = torch::softmax(masked, -1);
            const torch::Tensor noise = torch::empty_like(probs).exponential_().clamp_min_(1e-12f);
            chosen = (probs / noise).argmax(-1);
        } else {
            chosen = masked.argmax(-1);
        }

        for (int64_t row = 0; row < b; ++row) {
            const size_t idx = policy_indices[static_cast<size_t>(row)];
            const size_t action_idx = static_cast<size_t>(chosen[row].item<int64_t>());
            current_controls[idx] = action_parser.get_action(action_idx);
            current_values[idx] = values[row][0].item<float>();
        }
    }

    void step_one_tick(int tick_in_step) {
        if (goal_pause_ticks > 0) {
            --goal_pause_ticks;
            if (goal_pause_ticks == 0) {
                reset_episode(false);
            }
            return;
        }

        if (tick_in_step == 0) {
            infer_policy_step();
        }

        // External bot (Nexto) observe/infer/tick per 120Hz tick.
        if (opp == "nexto" && nexto_bot) {
            const external::GameInfo ginfo{kickoff_pause};
            std::vector<size_t> dec_idx;
            for (size_t i = 0; i < agents.size(); ++i) {
                if (!controllers[i]) continue;
                controllers[i]->observe(arena_state, ginfo);
                if (controllers[i]->wants_decision()) {
                    dec_idx.push_back(i);
                }
            }
            if (!dec_idx.empty()) {
                const size_t n_cars = arena_state.num_cars;
                const size_t n_obs = nexto_bot->obs_size(n_cars);
                const size_t d_sz = nexto_bot->decision_size();
                std::vector<float> ext_obs(dec_idx.size() * n_obs);
                std::vector<float> ext_dec(dec_idx.size() * d_sz);
                for (size_t k = 0; k < dec_idx.size(); ++k) {
                    controllers[dec_idx[k]]->build_obs(arena_state, ext_obs.data() + k * n_obs);
                }
                nexto_bot->infer(ext_obs.data(), dec_idx.size(), n_cars, ext_dec.data());
                for (size_t k = 0; k < dec_idx.size(); ++k) {
                    controllers[dec_idx[k]]->set_decision(ext_dec.data() + k * d_sz, rng);
                }
            }
            for (size_t i = 0; i < agents.size(); ++i) {
                if (controllers[i]) {
                    current_controls[i] = controllers[i]->tick(arena_state);
                }
            }
        }

        for (size_t i = 0; i < agents.size(); ++i) {
            ffi::set_car_controls(arena, agents[i].car_id, current_controls[i]);
        }
        ffi::step_arena(arena);
        ffi::get_arena_state(arena, arena_state);

        for (uint32_t c = 0; c < arena_state.num_cars; ++c) {
            if (arena_state.events.car_hit_ball[c]) kickoff_pause = false;
        }
        if (arena_state.events.is_ball_scored) {
            if (arena_state.ball.phys.pos[1] > 0.0f) {
                score_blue++;
                last_goal_team = "blue";
            } else {
                score_orange++;
                last_goal_team = "orange";
            }
            goal_pause_ticks = 160; // ~1.3s celebration before next play
        }
    }

    std::string serialize_frame() const {
        std::ostringstream ss;
        ss.setf(std::ios::fixed);
        ss.precision(3);

        const auto& b = arena_state.ball.phys;
        ss << "{\"tick\":" << arena_state.tick_count
           << ",\"sb\":" << score_blue
           << ",\"so\":" << score_orange
           << ",\"goal\":" << (last_goal_team.empty() ? "null" : ("\"" + last_goal_team + "\""))
           << ",\"model\":\"" << json_escape(model_status) << "\""
           << ",\"cfg\":{\"mode\":\"" << mode << "\",\"opp\":\"" << opp << "\",\"setter\":\"" << setter
           << "\",\"stoch\":" << (stochastic ? "true" : "false")
           << ",\"paused\":" << (paused ? "true" : "false") << "}"
           << ",\"b\":{\"p\":[" << b.pos[0] << "," << b.pos[1] << "," << b.pos[2] << "]"
           << ",\"v\":[" << b.vel[0] << "," << b.vel[1] << "," << b.vel[2] << "]"
           << ",\"r\":[" << b.rot_mat[0][0] << "," << b.rot_mat[0][1] << "," << b.rot_mat[0][2] << ","
                         << b.rot_mat[1][0] << "," << b.rot_mat[1][1] << "," << b.rot_mat[1][2] << ","
                         << b.rot_mat[2][0] << "," << b.rot_mat[2][1] << "," << b.rot_mat[2][2] << "]}"
           << ",\"pads\":[";
        for (int i = 0; i < 6; ++i) {
            if (i > 0) ss << ",";
            ss << arena_state.boost_pads.big[i];
        }
        ss << "],\"cars\":[";
        for (size_t i = 0; i < agents.size(); ++i) {
            if (i > 0) ss << ",";
            const auto& car = arena_state.cars[agents[i].car_id];
            const auto& cp = car.phys;
            const bool is_blue = (agents[i].team == ffi::Team::Blue);
            std::string cname = is_blue ? ("Blue " + std::to_string(i + 1))
                                        : (opp == "nexto" ? "Nexto" : (opp == "idle" ? "Idle" : "Orange " + std::to_string(i + 1 - team_size())));
            ss << "{\"t\":" << (is_blue ? 0 : 1)
               << ",\"name\":\"" << cname << "\""
               << ",\"p\":[" << cp.pos[0] << "," << cp.pos[1] << "," << cp.pos[2] << "]"
               << ",\"v\":[" << cp.vel[0] << "," << cp.vel[1] << "," << cp.vel[2] << "]"
               << ",\"r\":[" << cp.rot_mat[0][0] << "," << cp.rot_mat[0][1] << "," << cp.rot_mat[0][2] << ","
                             << cp.rot_mat[1][0] << "," << cp.rot_mat[1][1] << "," << cp.rot_mat[1][2] << ","
                             << cp.rot_mat[2][0] << "," << cp.rot_mat[2][1] << "," << cp.rot_mat[2][2] << "]"
               << ",\"boost\":" << car.boost
               << ",\"gnd\":" << (car.is_on_ground ? "true" : "false")
               << ",\"ss\":" << (car.is_supersonic ? "true" : "false")
               << ",\"demo\":" << (car.is_demoed ? "true" : "false")
               << ",\"bst_on\":" << (current_controls[i].boost && car.boost > 0.5f && !car.is_demoed ? "true" : "false")
               << ",\"val\":" << current_values[i] << "}";
        }
        ss << "]}";
        return ss.str();
    }
};

void open_browser(uint16_t port) {
    const std::string url = "http://localhost:" + std::to_string(port);
#ifdef _WIN32
    const std::string cmd = "start \"\" \"" + url + "\"";
    (void)std::system(cmd.c_str());
#elif defined(__APPLE__)
    const std::string cmd = "open \"" + url + "\"";
    (void)std::system(cmd.c_str());
#else
    const std::string cmd = "xdg-open \"" + url + "\" >/dev/null 2>&1 &";
    (void)std::system(cmd.c_str());
#endif
}

} // namespace

int main(int argc, char* argv[]) {
    platform::install_stop_handler(g_stop_vis);

    std::string model_arg = "checkpoints";
    std::string meshes_dir = "assets/collision_meshes";
    std::string mode = "1v1";
    std::string opp = "self";
    std::string setter = "mix";
    uint16_t port = 8765;
    bool stochastic = false;
    bool auto_open = true;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "--model" || arg == "--checkpoint" || arg == "--checkpoint-dir") && i + 1 < argc) {
            model_arg = argv[++i];
        } else if (arg == "--meshes" && i + 1 < argc) {
            meshes_dir = argv[++i];
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--opponent" && i + 1 < argc) {
            opp = argv[++i];
        } else if (arg == "--setter" && i + 1 < argc) {
            setter = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            port = static_cast<uint16_t>(std::stoi(argv[++i]));
        } else if (arg == "--stochastic") {
            stochastic = true;
        } else if (arg == "--no-open") {
            auto_open = false;
        } else {
            std::cerr << "Usage: buta_vis [--model <model.pt|ckpt_dir>] [--mode 1v1|2v2|3v3] "
                      << "[--opponent self|nexto|idle] [--setter mix|kickoff|random_ground|random_air] "
                      << "[--port 8765] [--stochastic] [--no-open]\n";
            return 1;
        }
    }

    if (!ffi::init(meshes_dir.c_str(), true) || !ffi::init_ball_sim(meshes_dir.c_str(), true)) {
        std::cerr << "[ERROR] Failed to initialize RocketSim collision meshes from '" << meshes_dir << "'.\n";
        return 1;
    }

    VisSession vis;
    vis.mode = mode;
    vis.opp = opp;
    vis.setter = setter;
    vis.stochastic = stochastic;
    vis.setter_kickoff = state::create_default_kickoff_setter();
    vis.setter_ground = state::create_random_state_setter(true, true, false);
    vis.setter_air = state::create_random_state_setter(true, true, true);
    vis.load_checkpoint(model_arg);
    vis.rebuild_arena();

    const std::string html = load_visualizer_html(argv[0]);
    vis::WsServer server(port, html);
    if (!server.start()) {
        std::cerr << "[ERROR] Failed to bind visualizer server on port " << port << ".\n";
        return 1;
    }

    std::cout << "[Vis] 3D Visualizer live at http://localhost:" << port << "\n"
              << "[Vis] " << vis.model_status << "\n"
              << "[Vis] Press Ctrl+C to quit.\n";
    if (auto_open) {
        open_browser(port);
    }

    using Clock = std::chrono::steady_clock;
    auto next_tick_at = Clock::now();
    int tick_in_step = 0;
    uint64_t frame_div = 0;

    while (!g_stop_vis) {
        for (const std::string& raw : server.drain_incoming()) {
            const auto cmd = extract_json_string(raw, "cmd");
            if (!cmd) continue;
            if (*cmd == "pause") vis.paused = true;
            else if (*cmd == "play") vis.paused = false;
            else if (*cmd == "reset") { vis.reset_episode(false); tick_in_step = 0; }
            else if (*cmd == "replay") { vis.reset_episode(true); tick_in_step = 0; }
            else if (*cmd == "speed") {
                if (const auto s = extract_json_number(raw, "value")) {
                    vis.speed = std::clamp(*s, 0.1, 8.0);
                }
            } else if (*cmd == "mode") {
                if (const auto v = extract_json_string(raw, "value")) {
                    vis.mode = *v;
                    vis.rebuild_arena();
                    tick_in_step = 0;
                }
            } else if (*cmd == "opponent") {
                if (const auto v = extract_json_string(raw, "value")) {
                    vis.opp = *v;
                    vis.rebuild_arena();
                    tick_in_step = 0;
                }
            } else if (*cmd == "setter") {
                if (const auto v = extract_json_string(raw, "value")) {
                    vis.setter = *v;
                    vis.reset_episode(false);
                    tick_in_step = 0;
                }
            } else if (*cmd == "stochastic") {
                if (const auto v = extract_json_bool(raw, "value")) {
                    vis.stochastic = *v;
                }
            } else if (*cmd == "load_model") {
                if (const auto v = extract_json_string(raw, "value")) {
                    if (vis.load_checkpoint(*v)) {
                        vis.rebuild_arena();
                        tick_in_step = 0;
                    }
                }
            }
        }

        if (!vis.paused) {
            vis.step_one_tick(tick_in_step);
            tick_in_step = (tick_in_step + 1) % vis.model_cfg.ticks_per_step;
        }

        // Stream 60Hz frames (every 2 physics ticks) or immediately when paused.
        if (vis.paused || (frame_div++ % 2 == 0)) {
            if (server.client_count() > 0) {
                server.broadcast_text(vis.serialize_frame());
            }
        }

        const auto tick_us = static_cast<int64_t>(std::llround(1'000'000.0 / (120.0 * (vis.paused ? 0.25 : vis.speed))));
        next_tick_at += std::chrono::microseconds(tick_us);
        const auto now = Clock::now();
        if (now - next_tick_at > std::chrono::milliseconds(150)) {
            next_tick_at = now;
        } else if (next_tick_at > now) {
            platform::precise_sleep(std::chrono::duration_cast<std::chrono::microseconds>(next_tick_at - now));
        }
    }

    server.stop();
    return 0;
}
