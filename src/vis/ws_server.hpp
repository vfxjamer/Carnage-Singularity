// buta-ppo/src/vis/ws_server.hpp
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace buta_ppo::vis {

/**
 * @brief Lightweight single-port HTTP + RFC-6455 WebSocket server for streaming live 3D arena frames.
 */
class WsServer {
public:
    WsServer(uint16_t port, std::string html_content);
    ~WsServer();

    WsServer(const WsServer&) = delete;
    WsServer& operator=(const WsServer&) = delete;

    bool start();
    void stop();

    void broadcast_text(const std::string& msg);
    std::vector<std::string> drain_incoming();

    [[nodiscard]] uint16_t port() const { return port_; }
    [[nodiscard]] size_t client_count() const;

private:
    struct Client;

    uint16_t port_;
    std::string html_content_;
    std::atomic<bool> running_{false};
    intptr_t listen_fd_ = -1;
    std::thread accept_thread_;

    mutable std::mutex clients_mutex_;
    std::vector<std::unique_ptr<Client>> clients_;

    std::mutex inbox_mutex_;
    std::vector<std::string> inbox_;

    void accept_loop();
    void client_loop(Client* client);
    void remove_client(Client* client);
};

} // namespace buta_ppo::vis
