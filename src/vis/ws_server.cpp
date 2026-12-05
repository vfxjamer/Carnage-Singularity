// buta-ppo/src/vis/ws_server.cpp
#include "ws_server.hpp"

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <winsock2.h>
    #include <ws2tcpip.h>
    #pragma comment(lib, "ws2_32.lib")
    using SocketHandle = SOCKET;
    static constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
    static void close_socket(SocketHandle s) { closesocket(s); }
#else
    #include <arpa/inet.h>
    #include <netinet/in.h>
    #include <netinet/tcp.h>
    #include <sys/socket.h>
    #include <unistd.h>
    using SocketHandle = int;
    static constexpr SocketHandle kInvalidSocket = -1;
    static void close_socket(SocketHandle s) { close(s); }
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <iostream>
#include <sstream>

namespace buta_ppo::vis {

namespace {

inline uint32_t rotl32(uint32_t v, int bits) {
    return (v << bits) | (v >> (32 - bits));
}

std::array<uint8_t, 20> sha1(const std::string& input) {
    uint32_t h0 = 0x67452301u;
    uint32_t h1 = 0xEFCDAB89u;
    uint32_t h2 = 0x98BADCFEu;
    uint32_t h3 = 0x10325476u;
    uint32_t h4 = 0xC3D2E1F0u;

    std::vector<uint8_t> data(input.begin(), input.end());
    const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ULL;
    data.push_back(0x80);
    while ((data.size() % 64) != 56) {
        data.push_back(0x00);
    }
    for (int i = 7; i >= 0; --i) {
        data.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFF));
    }

    for (size_t offset = 0; offset < data.size(); offset += 64) {
        uint32_t w[80]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(data[offset + i * 4 + 0]) << 24)
                 | (static_cast<uint32_t>(data[offset + i * 4 + 1]) << 16)
                 | (static_cast<uint32_t>(data[offset + i * 4 + 2]) << 8)
                 | (static_cast<uint32_t>(data[offset + i * 4 + 3]));
        }
        for (int i = 16; i < 80; ++i) {
            w[i] = rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        }

        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            uint32_t f = 0, k = 0;
            if (i < 20) {
                f = (b & c) | ((~b) & d);
                k = 0x5A827999u;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1u;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCu;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6u;
            }
            const uint32_t temp = rotl32(a, 5) + f + e + k + w[i];
            e = d;
            d = c;
            c = rotl32(b, 30);
            b = a;
            a = temp;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }

    std::array<uint8_t, 20> out{};
    const uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((hs[i] >> 24) & 0xFF);
        out[i * 4 + 1] = static_cast<uint8_t>((hs[i] >> 16) & 0xFF);
        out[i * 4 + 2] = static_cast<uint8_t>((hs[i] >> 8) & 0xFF);
        out[i * 4 + 3] = static_cast<uint8_t>(hs[i] & 0xFF);
    }
    return out;
}

std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kTable[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0;
        const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0;
        const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTable[(triple >> 18) & 0x3F]);
        out.push_back(kTable[(triple >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? kTable[(triple >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? kTable[triple & 0x3F] : '=');
    }
    return out;
}

bool send_all(SocketHandle sock, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const int n = send(sock, data + sent, static_cast<int>(len - sent), 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool recv_exact(SocketHandle sock, uint8_t* dst, size_t len) {
    size_t got = 0;
    while (got < len) {
        const int n = recv(sock, reinterpret_cast<char*>(dst + got), static_cast<int>(len - got), 0);
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

std::string build_ws_frame(const std::string& payload, uint8_t opcode = 0x81) {
    std::string frame;
    frame.reserve(payload.size() + 10);
    frame.push_back(static_cast<char>(opcode));
    const size_t len = payload.size();
    if (len < 126) {
        frame.push_back(static_cast<char>(len));
    } else if (len <= 0xFFFF) {
        frame.push_back(static_cast<char>(126));
        frame.push_back(static_cast<char>((len >> 8) & 0xFF));
        frame.push_back(static_cast<char>(len & 0xFF));
    } else {
        frame.push_back(static_cast<char>(127));
        const uint64_t len64 = static_cast<uint64_t>(len);
        for (int i = 7; i >= 0; --i) {
            frame.push_back(static_cast<char>((len64 >> (i * 8)) & 0xFF));
        }
    }
    frame.append(payload);
    return frame;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim_ascii(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

} // namespace

struct WsServer::Client {
    SocketHandle sock = kInvalidSocket;
    std::mutex send_mutex;
    std::atomic<bool> alive{true};
    std::thread reader;
};

WsServer::WsServer(uint16_t port, std::string html_content)
    : port_(port), html_content_(std::move(html_content)) {
#ifdef _WIN32
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
}

WsServer::~WsServer() {
    stop();
#ifdef _WIN32
    WSACleanup();
#endif
}

bool WsServer::start() {
    const SocketHandle sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sock == kInvalidSocket) return false;

    int opt = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(port_);
    if (bind(sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_socket(sock);
        return false;
    }
    if (listen(sock, 16) != 0) {
        close_socket(sock);
        return false;
    }

    listen_fd_ = static_cast<intptr_t>(sock);
    running_ = true;
    accept_thread_ = std::thread(&WsServer::accept_loop, this);
    return true;
}

void WsServer::stop() {
    if (!running_.exchange(false)) return;
    if (listen_fd_ != -1) {
        close_socket(static_cast<SocketHandle>(listen_fd_));
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    std::vector<std::unique_ptr<Client>> remaining;
    {
        std::lock_guard<std::mutex> lock(clients_mutex_);
        remaining = std::move(clients_);
    }
    for (auto& c : remaining) {
        c->alive = false;
        close_socket(c->sock);
        if (c->reader.joinable()) c->reader.join();
    }
}

size_t WsServer::client_count() const {
    std::lock_guard<std::mutex> lock(clients_mutex_);
    return clients_.size();
}

void WsServer::broadcast_text(const std::string& msg) {
    const std::string frame = build_ws_frame(msg, 0x81);
    std::lock_guard<std::mutex> lock(clients_mutex_);
    for (auto& c : clients_) {
        if (!c->alive) continue;
        std::lock_guard<std::mutex> slock(c->send_mutex);
        if (!send_all(c->sock, frame.data(), frame.size())) {
            c->alive = false;
        }
    }
}

std::vector<std::string> WsServer::drain_incoming() {
    std::lock_guard<std::mutex> lock(inbox_mutex_);
    std::vector<std::string> out = std::move(inbox_);
    inbox_.clear();
    return out;
}

void WsServer::remove_client(Client* target) {
    std::unique_ptr<Client> owned;
    {
        std::lock_guard<std::mutex> lock(clients_mutex_);
        for (auto it = clients_.begin(); it != clients_.end(); ++it) {
            if (it->get() == target) {
                owned = std::move(*it);
                clients_.erase(it);
                break;
            }
        }
    }
    if (owned) {
        owned->alive = false;
        close_socket(owned->sock);
        if (owned->reader.joinable() && owned->reader.get_id() != std::this_thread::get_id()) {
            owned->reader.join();
        } else if (owned->reader.joinable()) {
            owned->reader.detach();
        }
    }
}

void WsServer::accept_loop() {
    while (running_) {
        sockaddr_in peer{};
        socklen_t peer_len = sizeof(peer);
        const SocketHandle conn = accept(static_cast<SocketHandle>(listen_fd_), reinterpret_cast<sockaddr*>(&peer), &peer_len);
        if (conn == kInvalidSocket) break;

        int nodelay = 1;
        setsockopt(conn, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));

        // Read HTTP request header.
        std::string req;
        char buf[2048];
        while (req.find("\r\n\r\n") == std::string::npos && req.size() < 16384) {
            const int n = recv(conn, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<size_t>(n));
        }

        if (req.find("\r\n\r\n") == std::string::npos) {
            close_socket(conn);
            continue;
        }

        std::istringstream iss(req);
        std::string method, path, proto;
        iss >> method >> path >> proto;

        std::string ws_key;
        std::string line;
        std::getline(iss, line);
        while (std::getline(iss, line)) {
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            const std::string key = to_lower_ascii(trim_ascii(line.substr(0, colon)));
            const std::string val = trim_ascii(line.substr(colon + 1));
            if (key == "sec-websocket-key") ws_key = val;
        }

        if (path == "/ws" && !ws_key.empty()) {
            const std::string accept_src = ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
            const auto digest = sha1(accept_src);
            const std::string accept_val = base64_encode(digest.data(), digest.size());
            const std::string resp =
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                "Sec-WebSocket-Accept: " + accept_val + "\r\n\r\n";
            if (!send_all(conn, resp.data(), resp.size())) {
                close_socket(conn);
                continue;
            }

            auto client = std::make_unique<Client>();
            client->sock = conn;
            Client* raw = client.get();
            {
                std::lock_guard<std::mutex> lock(clients_mutex_);
                clients_.push_back(std::move(client));
            }
            raw->reader = std::thread(&WsServer::client_loop, this, raw);
        } else if (path == "/" || path == "/index.html") {
            std::ostringstream oss;
            oss << "HTTP/1.1 200 OK\r\n"
                << "Content-Type: text/html; charset=utf-8\r\n"
                << "Cache-Control: no-store\r\n"
                << "Content-Length: " << html_content_.size() << "\r\n"
                << "Connection: close\r\n\r\n";
            const std::string hdr = oss.str();
            (void)send_all(conn, hdr.data(), hdr.size());
            (void)send_all(conn, html_content_.data(), html_content_.size());
            close_socket(conn);
        } else {
            const std::string not_found = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            (void)send_all(conn, not_found.data(), not_found.size());
            close_socket(conn);
        }
    }
}

void WsServer::client_loop(Client* client) {
    while (running_ && client->alive) {
        uint8_t hdr[2]{};
        if (!recv_exact(client->sock, hdr, 2)) break;

        const uint8_t opcode = hdr[0] & 0x0F;
        const bool masked = (hdr[1] & 0x80) != 0;
        uint64_t len = hdr[1] & 0x7F;
        if (len == 126) {
            uint8_t ext[2]{};
            if (!recv_exact(client->sock, ext, 2)) break;
            len = (static_cast<uint64_t>(ext[0]) << 8) | ext[1];
        } else if (len == 127) {
            uint8_t ext[8]{};
            if (!recv_exact(client->sock, ext, 8)) break;
            len = 0;
            for (int i = 0; i < 8; ++i) len = (len << 8) | ext[i];
        }
        if (len > (1ULL << 20)) break;

        uint8_t mask[4]{};
        if (masked && !recv_exact(client->sock, mask, 4)) break;

        std::string payload(static_cast<size_t>(len), '\0');
        if (len > 0 && !recv_exact(client->sock, reinterpret_cast<uint8_t*>(payload.data()), static_cast<size_t>(len))) {
            break;
        }
        if (masked) {
            for (size_t i = 0; i < payload.size(); ++i) {
                payload[i] = static_cast<char>(static_cast<uint8_t>(payload[i]) ^ mask[i % 4]);
            }
        }

        if (opcode == 0x8) { // Close
            break;
        } else if (opcode == 0x9) { // Ping -> Pong
            const std::string pong = build_ws_frame(payload, 0x8A);
            std::lock_guard<std::mutex> slock(client->send_mutex);
            if (!send_all(client->sock, pong.data(), pong.size())) break;
        } else if (opcode == 0x1 && !payload.empty()) { // Text frame
            std::lock_guard<std::mutex> lock(inbox_mutex_);
            inbox_.push_back(std::move(payload));
        }
    }
    remove_client(client);
}

} // namespace buta_ppo::vis
