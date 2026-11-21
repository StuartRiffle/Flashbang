#include "../rt/core.h"
#include "../rt/net.h"
#include <filesystem>
#include <fstream>

int main(int argc, char** argv) {
    string name, model, directory;
    bool stress = false;
    for (int i = 1; i < argc; i++) {
        string key = argv[i];
        if (key == "--stress")
            stress = true;
        else if (i + 1 < argc) {
            string value = argv[++i];
            if (key == "--ipc")
                name = value;
            if (key == "--model")
                model = value;
            if (key == "--test-dir")
                directory = value;
        }
    }

    if (stress) {
        ipc::Shared shared;
        if (!shared.open(name))
            return 2;

        shared.word(ipc::ready).store(1, std::memory_order_release);
        vector<uint64_t> body(4096);
        for (uint64_t i = 1; i <= 100000; i++) {
            std::fill(body.begin(), body.end(), i);
            shared.snapshot(1, F_STATS, body.data(), body.size() * 8);
            shared.append(F_EVENTS, body.data(), 1024);
        }

        shared.word(56).store(1, std::memory_order_release);
        uint16_t type;
        string message;
        while (!shared.word(ipc::fault).load(std::memory_order_acquire)) {
            while (shared.receive(type, message)) {
                if (type == 99) {
                    for (uint32_t i = 0; i < 300; i++) {
                        if (i % 3 == 1)
                            shared.append(F_STEP, &i, 4);
                        else if (!shared.reply(F_SEQ, &i, 4))
                            return 3;
                    }

                    uint32_t last = 300;
                    shared.append(F_STEP, &last, 4);
                    shared.word(56).store(2, std::memory_order_release);
                } else if (!shared.reply(type, message.data(), message.size()))
                    return 3;
            }

            shared.wait();
        }

        return 0;
    }

    Net net;
    string hello = "{\"model\":\"" + std::filesystem::path(model).generic_string() +
                   "\",\"ctx\":65536,\"vision\":1024,\"rows\":[{\"name\":\"conductor\",\"group\":\"host\"}],\"kinds\":[\"plan\"],"
                   "\"slots\":8,\"kv_pages\":256,\"kv_page_tokens\":128,\"gpus\":1}";
    net.hello = [&] {
        return frame(F_HELLO, hello.data(), hello.size()) + frame(F_STATS, "{\"active\":0}", 12) + frame(F_CONFIG, "{\"items\":[]}", 12);
    };

    net.on_msg = [&](uint16_t type, string body) {
        uint32_t id = 0;
        if (body.size() >= 4)
            memcpy(&id, body.data(), 4);
        std::filesystem::path path = std::filesystem::path(directory) / (to_string(id) + (type == F_CANCEL ? ".cancel" : ".submit"));
        {
            std::ofstream file(path, std::ios::binary);
            file.write(body.data(), body.size());
        }

        if (type != F_SUBMIT)
            return;

        std::ifstream file(std::filesystem::path(directory) / "reply.bin", std::ios::binary);
        uint32_t reason = 1, count = 0;
        file.read((char*)&reason, 4);
        file.read((char*)&count, 4);
        vector<uint32_t> tokens(count);
        if (count)
            file.read((char*)tokens.data(), count * 4);
        if (!reason)
            return;

        for (uint32_t token : tokens) {
            uint32_t reply[] = { id, 0, 0, 1, token };
            net.send(F_TOKENS, reply, sizeof(reply));
        }

        if (reason == 5) {
            net.shared->word(ipc::fault).store(5, std::memory_order_release);
            return;
        }

        uint32_t done[] = { id, 1, reason, 0 };
        net.send(F_TOKENS, done, sizeof(done));
    };

    if (!net.start(name))
        return 2;

    for (;;)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
}
