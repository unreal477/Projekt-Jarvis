#include "../Neuronale-Netz/netz.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

int main() {
    // ===|1.Trainingsdaten: Satz -> Intent-Index|===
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

    // ===|2.Tokenizer aus allen Saetzen bauen|===
    Tokenizer tok;
    std::vector<std::string> all_texts;
    for (auto& e : data) all_texts.push_back(e.text);
    tok.build(all_texts);
    const int V = tok.vocab_size;
    const int N = (int)intents.size();
    std::cout << "Vocabular: " << V << " Woerter, " << N << " Intents\n";

    // ===|3.Netz: V -> 32 -> 16 -> 8 -> N|===
    std::mt19937 rng(42);
    Layer h1(V, 32,rng, false);
    Layer h2(32, 16, rng, false);
    Layer h3(16, 8, rng, false);
    Layer out_layer(8, N, rng, false, true);

    // ===|4.Training|===
    
}