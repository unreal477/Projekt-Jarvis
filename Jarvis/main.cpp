#include "../Neuronale-Netz/netz.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

int main() {
    // ===|1. Trainingsdaten: Satz -> Intent-Index|===
    // (mehr Varianten pro Intent = besser generalisiert!)
    struct Example { std::string text; int intent; };

    const std::vector<std::string> intents = {
        "LIGHT_ON", "LIGHT_OFF", "GET_TIME", "TELL_JOKE"
    };

    std::vector<Example> data = {
        {"licht an", 0}, {"mach das licht an", 0}, {"es ist dunkel", 0},
        {"schalte das licht ein", 0}, {"licht bitte", 0}, {"hell", 0},

        {"licht aus", 1}, {"mach das licht aus", 1}, {"schalte das licht aus", 1},
        {"dunkel bitte", 1}, {"licht ausmachen", 1},

        {"wie spaet ist es", 2}, {"uhrzeit", 2}, {"wie viel uhr", 2},
        {"sag mir die zeit", 2}, {"zeit bitte", 2},

        {"erzaehl einen witz", 3}, {"witz", 3}, {"erzaehl mir was lustiges", 3},
        {"ich will lachen", 3}, {"mach einen witz", 3},
    };

    // ===|2. Tokenizer aus allen Saetzen bauen|===
    Tokenizer tok;
    std::vector<std::string> all_texts;
    for (auto& e : data) all_texts.push_back(e.text);
    tok.build(all_texts);
    const int V = tok.vocab_size;
    const int N = (int)intents.size();
    std::cout << "Vokabular: " << V << " Woerter, " << N << " Intents\n";

    // ===|3. Netz: V -> 32 -> 16 -> 8 -> N (Softmax-Output)|===
    std::mt19937 rng(42);
    Layer h1(V, 32, rng, false);
    Layer h2(32, 16, rng, false);
    Layer h3(16, 8, rng, false);
    Layer out_layer(8, N, rng, false, true);   // linear=false, softmax=true

    // ===|4. Training|===
    std::uniform_real_distribution<double> udist(0.0, 1.0);
    const int   EPOCHS = 3000;
    const double LR    = 0.05;

    for (int epoch = 0; epoch < EPOCHS; ++epoch) {
        // Reihenfolge mischen
        std::vector<int> order(data.size());
        for (int i = 0; i < (int)data.size(); ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), rng);

        double epoch_loss = 0.0;
        for (int idx : order) {
            auto input  = tok.encode(data[idx].text);
            std::vector<double> target(N, 0.0);
            target[data[idx].intent] = 1.0;

            // Forward fuer Loss (nur zum Loggen, train_step macht das selbst)
            train_step(h1, h2, h3, out_layer, input, target, LR);

            // Loss nach Update grob schaetzen
            auto a1 = h1.forward(input);
            auto a2 = h2.forward(a1);
            auto a3 = h3.forward(a2);
            auto o  = out_layer.forward(a3);
            epoch_loss += -std::log(std::max(o[data[idx].intent], 1e-9));
        }
        if (epoch % 500 == 0)
            std::cout << "Epoch " << epoch
                      << "  Loss=" << epoch_loss / data.size() << "\n";
    }

    // ===|5. Interaktiv|===
    std::cout << "\nJarvis bereit. Tippe etwas (oder 'q'):\n";
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "q" || line == "Q" || line == "exit") break;
        if (line.empty()) continue;

        auto input = tok.encode(line);
        auto a1 = h1.forward(input);
        auto a2 = h2.forward(a1);
        auto a3 = h3.forward(a2);
        auto o  = out_layer.forward(a3);

        // Beste Klasse + Confidence
        int    best = 0;
        double conf = o[0];
        for (int i = 1; i < N; ++i) if (o[i] > conf) { conf = o[i]; best = i; }

        std::cout << "  -> " << intents[best]
                  << "  (conf=" << conf << ")\n";
        if (conf < 0.5)
            std::cout << "     [unsicher — evtl. unbekannter Befehl]\n";
    }
    return 0;
}